#!/usr/bin/env python3
"""Force-field-agnostic model-compound and custom-ligand CpHMD calibration CLI.

Supports:
- ``--forcefield charmm36m`` (default: ``charmm36.xml`` + ``charmm36/water.xml``,
  cutoff ``1.2`` nm, switch ``1.0`` nm, cap ``CT3``, ``coulomb14_scale = 1.0``)
- ``--forcefield amber14sb`` (``amber14/protein.ff14SB.xml`` + ``amber14/tip3p.xml``,
  cutoff ``1.0`` nm, no switch, cap ``NME``, ``coulomb14_scale = 1/1.2``)
- ``--forcefield custom`` (user-supplied ``--ff-xml``, ``--input-lib``, and
  optionally ``--solute-pdb`` for non-standard amino acids or small-molecule ligands)

Runs fixed-lambda Thermodynamic Integration (TI) followed by free-lambda
Inverse-Boltzmann Refinement (IBR), then validates pKa recovery with
double-well barrier titration simulations (charge-neutral midpoint lambda reset
and velocity redraw between pH windows) and persists the calibrated
``ParameterLibrary`` JSON via ``save_parameter_library()``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import openmm
import openmm.unit as unit

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from omm_cph import (
    ConstantPHBuilder,
    ConstantPHSimulation,
    ParameterLibrary,
    TitratableResidueType,
    build_buffer_calibration_box,
    build_capped_amino_acid,
    build_solvated_solute_box,
    compute_multisite_populations,
    compute_protonation_fraction,
    default_amber14sb_library,
    default_charmm36m_library,
    evaluate_1d_potential,
    fit_1d_calibration_polynomial,
    fit_titration_curve,
    generate_simplex_grid,
    inverse_boltzmann_refinement_1d,
    inverse_boltzmann_refinement_multisite,
    load_parameter_library,
    run_ti_calibration_1d,
    run_ti_calibration_multisite,
    save_parameter_library,
)


def _select_platform(name: str) -> openmm.Platform:
    if name.lower() != "auto":
        return openmm.Platform.getPlatformByName(name)
    available = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    for pref in ("CUDA", "Metal", "OpenCL", "CPU", "Reference"):
        if pref in available:
            return openmm.Platform.getPlatformByName(pref)
    return openmm.Platform.getPlatform(0)


def _make_integrator(temperature: float, dt_ps: float, friction_inv_ps: float = 1.0) -> openmm.LangevinMiddleIntegrator:
    return openmm.LangevinMiddleIntegrator(
        float(temperature) * unit.kelvin,
        float(friction_inv_ps) / unit.picosecond,
        float(dt_ps) * unit.picosecond,
    )


def _add_barostat_if_requested(system: openmm.System, temperature: float, use_barostat: bool) -> None:
    if use_barostat:
        system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, float(temperature) * unit.kelvin, 25))


def _unwrap_seq(vals: Any) -> np.ndarray:
    if hasattr(vals, "value_in_unit"):
        vals = vals.value_in_unit(vals.unit)
    return np.asarray([float(v._value if hasattr(v, "value_in_unit") else v) for v in vals], dtype=np.float64)


def _parse_switch_nm(raw: str, forcefield: str) -> Optional[float]:
    val = raw.strip().lower()
    if val == "auto":
        return 1.0 if forcefield == "charmm36m" else None
    if val in ("none", "off", "null"):
        return None
    return float(raw)


def _resolve_ff_settings(args: argparse.Namespace) -> Tuple[Tuple[str, ...], Tuple[str, ...], float, Optional[float], str]:
    ff = args.forcefield
    if ff == "charmm36m":
        ff_files = tuple(args.ff_xml) if args.ff_xml else ("charmm36.xml", "charmm36/water.xml")
        buf_ff_files = ff_files
        cutoff_nm = 1.2 if args.cutoff_nm is None else float(args.cutoff_nm)
        cap = "CT3" if args.cap is None else args.cap.strip().upper()
    elif ff == "amber14sb":
        ff_files = tuple(args.ff_xml) if args.ff_xml else ("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")
        buf_ff_files = tuple(args.ff_xml) if args.ff_xml else ("amber14/tip3p.xml",)
        cutoff_nm = 1.0 if args.cutoff_nm is None else float(args.cutoff_nm)
        cap = "NME" if args.cap is None else args.cap.strip().upper()
    else:
        if not args.ff_xml:
            raise ValueError("--ff-xml is required when --forcefield custom is selected.")
        ff_files = tuple(args.ff_xml)
        buf_ff_files = ff_files
        cutoff_nm = 1.0 if args.cutoff_nm is None else float(args.cutoff_nm)
        cap = "NME" if args.cap is None else args.cap.strip().upper()

    switch_nm = _parse_switch_nm(args.switch_nm, ff)
    return ff_files, buf_ff_files, cutoff_nm, switch_nm, cap


def _find_target_residue(
    topology: Any,
    res_type: TitratableResidueType,
    residue_index: Optional[int] = None,
) -> Any:
    """Find the target titratable residue in a single-residue, capped 3-residue, or custom solute topology."""
    residues = list(topology.residues())
    if residue_index is not None:
        for res in residues:
            if int(res.index) == int(residue_index):
                return res
        raise ValueError(
            f"Target residue index {residue_index} not found in topology ({len(residues)} residues)."
        )

    aliases = {r.strip().upper() for r in res_type.residue_names}
    aliases.add(res_type.name.strip().upper())
    matches = [r for r in residues if r.name.strip().upper() in aliases]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        ids = [f"{r.name}#{r.index}" for r in matches]
        raise ValueError(
            f"Multiple residues match '{res_type.name}' ({ids}); pass --target-residue-index to disambiguate."
        )

    # Fallback: skip standard caps (ACE, NME, NHE) and pick the sole non-water residue if unique
    cap_and_water = {"ACE", "NME", "NHE", "HOH", "SOL", "WAT", "TIP3", "TIP3P", "SPC", "SPCE"}
    non_cap = [r for r in residues if r.name.strip().upper() not in cap_and_water]
    if len(non_cap) == 1:
        return non_cap[0]
    raise ValueError(
        f"Could not uniquely locate residue for type '{res_type.name}' among "
        f"{[f'{r.name}#{r.index}' for r in residues[:10]]}; pass --target-residue-index."
    )


def _build_model_box(
    res_name: str,
    forcefield: str,
    ff_files: Sequence[str],
    cap: str,
    box_nm: float,
    cutoff_nm: float,
    switch_nm: Optional[float],
    water_model: str,
    solute_pdb: Optional[Path],
) -> Tuple[Any, Any, Any]:
    if solute_pdb is not None:
        return build_solvated_solute_box(
            forcefield_files=ff_files,
            solute_path=solute_pdb,
            box_nm=box_nm,
            nonbonded_cutoff_nm=cutoff_nm,
            switch_distance_nm=switch_nm,
            water_model=water_model,
        )
    if forcefield == "custom":
        raise ValueError("--solute-pdb is required for residue calibration with --forcefield custom.")
    return build_capped_amino_acid(
        res_name,
        cap=cap,
        box_nm=box_nm,
        nonbonded_cutoff_nm=cutoff_nm,
        switch_distance_nm=switch_nm,
        water_model=water_model,
        forcefield_files=ff_files,
        forcefield=forcefield,
    )


def _save_outputs(lib: ParameterLibrary, output_lib: Path, report: Dict[str, Any], report_json: Path) -> None:
    save_parameter_library(lib, output_lib)
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _collect_free_lambda_samples(
    cph_sim: ConstantPHSimulation,
    equil_steps: int,
    prod_steps: int,
    sample_interval: int,
) -> np.ndarray:
    if equil_steps > 0:
        cph_sim.run_production(equil_steps)
    n_frames = max(1, prod_steps // sample_interval)
    frames: List[np.ndarray] = []
    for _ in range(n_frames):
        cph_sim.run_production(sample_interval)
        frames.append(cph_sim.get_lambdas())
    return np.vstack(frames)


def calibrate_buffer(
    lib: ParameterLibrary,
    platform: openmm.Platform,
    forcefield: str,
    buf_ff_files: Sequence[str],
    water_model: str,
    box_nm: float,
    cutoff_nm: float,
    switch_nm: Optional[float],
    temperature: float,
    dt_ps: float,
    ti_equil_steps: int,
    ti_prod_steps: int,
    sample_interval: int,
    degree: int,
    use_barostat: bool,
    npt_equil_steps: int,
) -> Dict[str, Any]:
    """Calibrate single-particle BUF dvdl_coefficients in a strictly neutral 2-BUF water box."""
    t0 = time.perf_counter()
    print(f"\n=== Calibrating BUF (2-BUF neutral {water_model.upper()} box, L={box_nm} nm) ===", flush=True)

    box_ff = "charmm36m" if forcefield == "charmm36m" else "amber14sb"
    mod, system, nb = build_buffer_calibration_box(
        box_nm=box_nm,
        nonbonded_cutoff_nm=cutoff_nm,
        switch_distance_nm=switch_nm,
        water_model=water_model,
        forcefield_files=buf_ff_files,
        forcefield=box_ff,
    )
    _add_barostat_if_requested(system, temperature, use_barostat)

    tmp_builder = ConstantPHBuilder(
        library=lib,
        pH=7.0,
        temperature=temperature,
        use_charge_constraints=False,
        calibration_mode=True,
    )
    buf_indices, _ = tmp_builder.add_buffer_particles(
        mod, mod.positions, system, nb, n_buffers=2, min_solute_distance_nm=0.0, use_buslaev_water_lj=True
    )
    buf = lib.buffer
    cph = openmm.ConstantPHForce()
    cph.setPH(7.0)
    cph.setTemperature(temperature)
    cph.setLambdaMass(5.0)
    cph.setThermostatTau(2.0)
    cph.setCalibrationMode(True)
    cph.setUseMultiStateConstraints(False)
    cph.setUseChargeConstraints(False)
    g_buf = cph.addGroupType(buf.name, 1, [buf.q_min])
    cph.setGroupTypeStateParameters(g_buf, 0, [buf.q_max], 7.0, [0.0])
    cph.addSite(g_buf, [buf_indices[0]], [0.5], 0.0, -1, True, 1)
    cph.addSite(g_buf, [buf_indices[1]], [0.5], 0.0, -1, True, 1)

    nb_exclusions = set()
    for e_idx in range(nb.getNumExceptions()):
        ep1, ep2, _, _, _ = nb.getExceptionParameters(e_idx)
        a, b = int(ep1), int(ep2)
        nb_exclusions.add((a, b) if a < b else (b, a))
    for f_idx in range(system.getNumForces()):
        force = system.getForce(f_idx)
        if isinstance(force, openmm.CustomNonbondedForce):
            existing = set()
            for ex_i in range(force.getNumExclusions()):
                p1, p2 = force.getExclusionParticles(ex_i)
                a, b = int(p1), int(p2)
                existing.add((a, b) if a < b else (b, a))
            for a, b in sorted(nb_exclusions - existing):
                force.addExclusion(a, b)
    system.addForce(cph)

    integrator = _make_integrator(temperature, dt_ps)
    cph_sim = ConstantPHSimulation(
        mod.topology,
        system,
        integrator,
        cph,
        platform=platform,
        positions=mod.positions,
    )
    cph_sim.minimize(maxIterations=500)
    cph_sim.equilibrate(steps=npt_equil_steps, freeze_lambda=True, temperature=temperature)

    lam_grid = np.linspace(0.0, 1.0, 11)
    n_samples = max(1, ti_prod_steps // sample_interval)
    raw_s0 = np.zeros(len(lam_grid), dtype=np.float64)
    raw_s1 = np.zeros(len(lam_grid), dtype=np.float64)
    err_s0 = np.zeros(len(lam_grid), dtype=np.float64)

    for idx, lam in enumerate(lam_grid):
        cph.setLambdas(cph_sim.context, [float(lam), float(1.0 - lam)])
        cph.updateParametersInContext(cph_sim.context)
        if ti_equil_steps > 0:
            cph_sim.simulation.step(ti_equil_steps)
        s0 = np.empty(n_samples, dtype=np.float64)
        s1 = np.empty(n_samples, dtype=np.float64)
        for s_i in range(n_samples):
            cph_sim.simulation.step(sample_interval)
            cph_sim.context.getState(getForces=True)
            dvdl_e = _unwrap_seq(cph.getDvdlComponents(cph_sim.context)[0])
            s0[s_i] = dvdl_e[0]
            s1[s_i] = dvdl_e[1]
        raw_s0[idx] = float(np.mean(s0))
        raw_s1[idx] = float(np.mean(s1))
        n_blocks = min(5, n_samples)
        if n_blocks >= 2:
            blocks = np.array_split(s0, n_blocks)
            err_s0[idx] = float(np.std([np.mean(b) for b in blocks], ddof=1) / math.sqrt(n_blocks))
        print(
            f"  [BUF] window {idx + 1:2d}/{len(lam_grid)} (lam={lam:.2f}): "
            f"<dV/dl_0>={raw_s0[idx]:+8.2f} +/- {err_s0[idx]:.2f}, "
            f"<dV/dl_1(1-lam)>={raw_s1[idx]:+8.2f} kJ/mol",
            flush=True,
        )

    combined_mean = 0.5 * (raw_s0 + raw_s1[::-1])
    coeffs, fit_rmsd, _ = fit_1d_calibration_polynomial(lam_grid, combined_mean, degree=degree)
    dg_total = float(
        evaluate_1d_potential(np.array([0.0]), coeffs)[0]
        - evaluate_1d_potential(np.array([1.0]), coeffs)[0]
    )

    lib.buffer.dvdl_coefficients = coeffs
    lib.buffer.calibrated = True
    elapsed = time.perf_counter() - t0
    print(
        f"  BUF TI done in {elapsed:.1f}s | fit_rmsd={fit_rmsd:.3f} kJ/mol | "
        f"DeltaG(-0.5->+0.5)={dg_total:.2f} kJ/mol | coeffs={[round(c, 3) for c in coeffs]}",
        flush=True,
    )
    return {
        "lambda_grid": lam_grid.tolist(),
        "mean_dvdl": combined_mean.tolist(),
        "stderr_dvdl": err_s0.tolist(),
        "fit_rmsd_kj": fit_rmsd,
        "delta_g_total_kj": dg_total,
        "coefficients": coeffs,
        "elapsed_s": elapsed,
    }


def calibrate_2state_residue(
    res_name: str,
    lib: ParameterLibrary,
    platform: openmm.Platform,
    forcefield: str,
    ff_files: Sequence[str],
    water_model: str,
    box_nm: float,
    cutoff_nm: float,
    switch_nm: Optional[float],
    temperature: float,
    dt_ps: float,
    n_buffers: int,
    ti_equil_steps: int,
    ti_prod_steps: int,
    ibr_rounds: int,
    ibr_equil_steps: int,
    ibr_prod_steps: int,
    sample_interval: int,
    degree: int,
    ibr_degree: int,
    use_barostat: bool,
    npt_equil_steps: int,
    carboxyl_barrier_kj: float,
    lower_carboxyl: bool,
    cap: str,
    solute_pdb: Optional[Path],
    target_residue_index: Optional[int],
) -> Dict[str, Any]:
    """Calibrate a 2-state titratable compound via constrained TI + IBR."""
    t0 = time.perf_counter()
    res_type = lib.resolve_residue_type(res_name)
    ref_pka = float(res_type.states[0].reference_pka)
    delta_q_site = float(res_type.delta_charges()[0])
    buf = lib.buffer
    print(
        f"\n=== Calibrating {res_type.name} ({forcefield}, cap={cap}, ref_pKa={ref_pka:.2f}, "
        f"dQ={delta_q_site:+.1f} e, coulomb14_scale={lib.coulomb14_scale:.6f}, M={n_buffers} BUF) ===",
        flush=True,
    )

    mod, system, nb = _build_model_box(
        res_type.name, forcefield, ff_files, cap, box_nm, cutoff_nm, switch_nm, water_model, solute_pdb
    )
    _add_barostat_if_requested(system, temperature, use_barostat)

    res_type.states[0].dvdl_coefficients = [0.0] * (degree + 1)

    builder = ConstantPHBuilder(
        library=lib,
        pH=ref_pka,
        temperature=temperature,
        lambda_mass=5.0,
        thermostat_tau=2.0,
        use_charge_constraints=True,
        calibration_mode=True,
    )
    solute_res = _find_target_residue(mod.topology, res_type, residue_index=target_residue_index)
    builder.register_site_from_residue(mod.topology, solute_res, type_name=res_type.name, barrier=0.0)
    n_lowered = 0
    if lower_carboxyl:
        n_lowered = builder.lower_carboxyl_dihedral_barriers(
            system, mod.topology, target_barrier_kj=carboxyl_barrier_kj
        )
    builder.add_buffer_particles(
        mod, mod.positions, system, nb, n_buffers=n_buffers, use_buslaev_water_lj=True
    )
    # Pass coulomb14_scale=None so lib.coulomb14_scale is always respected
    cph, sites = builder.build_constant_ph_force(system, mod.topology, nb, coulomb14_scale=None)

    lam_buf_at_zero = float(sites[1].initial_lambdas[0])
    buf_slope = -delta_q_site / (float(n_buffers) * buf.delta_q)

    integrator = _make_integrator(temperature, dt_ps)
    cph_sim = ConstantPHSimulation(
        mod.topology,
        system,
        integrator,
        cph,
        platform=platform,
        positions=mod.positions,
        multisite_ph_tracking_states=builder.ph_tracking_states,
    )
    cph_sim.minimize(maxIterations=500)
    cph_sim.equilibrate(steps=npt_equil_steps, freeze_lambda=True, temperature=temperature)

    lam_grid = np.linspace(0.0, 1.0, 11)
    ti_res = run_ti_calibration_1d(
        create_context_fn=lambda _: cph_sim.simulation,
        cph_force=cph,
        lambda_grid=lam_grid,
        equilibration_steps=ti_equil_steps,
        production_steps=ti_prod_steps,
        sample_interval=sample_interval,
        degree=degree,
        n_blocks=5,
        site_index=0,
        buffer_coord_index=1,
        buffer_coupling_slope=buf_slope,
        buffer_lambda_at_zero=lam_buf_at_zero,
        include_buffer_residual=True,
    )
    coeffs = list(ti_res.coefficients)
    print(
        f"  [{res_type.name}] TI fit_rmsd={ti_res.fit_rmsd:.3f} kJ/mol | "
        f"dG_total={ti_res.delta_g_total:.2f} kJ/mol | lowered_torsions={n_lowered}",
        flush=True,
    )

    ibr_history: List[Dict[str, Any]] = []
    charges_state1, _, _ = cph.getGroupTypeStateParameters(0, 0)
    cph.setGroupTypeStateParameters(0, 0, charges_state1, ref_pka, coeffs)
    cph.setCalibrationMode(False)
    cph.setLambdas(cph_sim.context, [0.5, lam_buf_at_zero + 0.5 * buf_slope])
    cph.setLambdaVelocities(cph_sim.context, [0.0, 0.0])
    cph.updateParametersInContext(cph_sim.context)

    for r_idx in range(ibr_rounds):
        # Reset lambda to midpoint and redraw velocities each round to prevent conformational trapping
        cph.setLambdas(cph_sim.context, [0.5, lam_buf_at_zero + 0.5 * buf_slope])
        cph.setLambdaVelocities(cph_sim.context, [0.0, 0.0])
        cph_sim.context.setVelocitiesToTemperature(float(temperature) * unit.kelvin)
        traj = _collect_free_lambda_samples(
            cph_sim,
            equil_steps=ibr_equil_steps,
            prod_steps=ibr_prod_steps,
            sample_interval=sample_interval,
        )
        lam_samples = traj[:, 0]
        prot_res = compute_protonation_fraction(lam_samples, low_cutoff=0.2, high_cutoff=0.8)
        damping = (0.5, 0.35, 0.25)[r_idx] if r_idx < 3 else 0.20
        try:
            new_coeffs, flat_err = inverse_boltzmann_refinement_1d(
                lambda_samples=lam_samples,
                temperature=temperature,
                current_coeffs=coeffs,
                degree=ibr_degree,
                n_bins=25,
                damping=damping,
                lambda_range=(-0.02, 1.02),
                min_counts=15,
                subtract_dwp_walls=True,
            )
        except ValueError:
            if math.isfinite(prot_res.deprot_fraction):
                eps = 1e-3
                s_clipped = min(1.0 - eps, max(eps, prot_res.deprot_fraction))
                kT = 8.314462618e-3 * temperature
                tilt_kj = -kT * math.log(s_clipped / (1.0 - s_clipped))
                new_coeffs = list(coeffs)
                new_coeffs[-1] += 0.7 * tilt_kj
                flat_err = abs(tilt_kj)
            else:
                new_coeffs = list(coeffs)
                flat_err = float("nan")

        print(
            f"  [{res_type.name}] IBR round {r_idx + 1}/{ibr_rounds}: "
            f"S_deprot={prot_res.deprot_fraction:.3f} +/- {prot_res.deprot_stderr:.3f}, "
            f"n_trans={prot_res.n_transitions}, flatness={flat_err:.2f} kJ/mol, "
            f"lam_range=[{lam_samples.min():.2f}, {lam_samples.max():.2f}]",
            flush=True,
        )
        ibr_history.append({
            "round": r_idx + 1,
            "deprot_fraction": prot_res.deprot_fraction,
            "deprot_stderr": prot_res.deprot_stderr,
            "n_transitions": prot_res.n_transitions,
            "flatness_error_kj": flat_err,
        })
        coeffs = new_coeffs
        cph.setGroupTypeStateParameters(0, 0, charges_state1, ref_pka, coeffs)
        cph.updateParametersInContext(cph_sim.context)

    res_type.states[0].dvdl_coefficients = coeffs
    res_type.calibrated = True
    elapsed = time.perf_counter() - t0
    print(f"  [{res_type.name}] Calibration complete in {elapsed:.1f}s", flush=True)
    return {
        "ti_fit_rmsd_kj": ti_res.fit_rmsd,
        "ti_delta_g_total_kj": ti_res.delta_g_total,
        "ti_mean_dvdl": ti_res.mean_dvdl.tolist(),
        "ti_stderr_dvdl": ti_res.stderr_dvdl.tolist(),
        "ibr_history": ibr_history,
        "coefficients": coeffs,
        "elapsed_s": elapsed,
    }


def calibrate_multisite_residue(
    res_name: str,
    lib: ParameterLibrary,
    platform: openmm.Platform,
    forcefield: str,
    ff_files: Sequence[str],
    water_model: str,
    box_nm: float,
    cutoff_nm: float,
    switch_nm: Optional[float],
    temperature: float,
    dt_ps: float,
    n_buffers: int,
    ti_equil_steps: int,
    ti_prod_steps: int,
    ibr_rounds: int,
    ibr_equil_steps: int,
    ibr_prod_steps: int,
    sample_interval: int,
    max_degree: int,
    ibr_degree: int,
    simplex_step: float,
    use_barostat: bool,
    npt_equil_steps: int,
    cap: str,
    solute_pdb: Optional[Path],
    target_residue_index: Optional[int],
) -> Dict[str, Any]:
    """Calibrate any K-state multisite residue via simplex TI + IBR."""
    t0 = time.perf_counter()
    res_type = lib.resolve_residue_type(res_name)
    n_states = res_type.num_states
    buf = lib.buffer
    print(
        f"\n=== Calibrating {res_type.name} {n_states}-state ({forcefield}, cap={cap}, "
        f"max_degree={max_degree}, ibr_degree={ibr_degree}, simplex_step={simplex_step}, "
        f"coulomb14_scale={lib.coulomb14_scale:.6f}, M={n_buffers} BUF) ===",
        flush=True,
    )

    mod, system, nb = _build_model_box(
        res_type.name, forcefield, ff_files, cap, box_nm, cutoff_nm, switch_nm, water_model, solute_pdb
    )
    _add_barostat_if_requested(system, temperature, use_barostat)

    for st in res_type.states:
        st.dvdl_coefficients = [0.0]

    cal_ph = 7.0
    builder = ConstantPHBuilder(
        library=lib,
        pH=cal_ph,
        temperature=temperature,
        lambda_mass=5.0,
        thermostat_tau=2.0,
        use_charge_constraints=True,
        use_multisite_constraints=True,
        calibration_mode=True,
    )
    solute_res = _find_target_residue(mod.topology, res_type, residue_index=target_residue_index)
    init_state_vec = [1.0] + [0.0] * (n_states - 1)
    builder.register_site_from_residue(
        mod.topology, solute_res, type_name=res_type.name, initial_lambdas=init_state_vec, barrier=0.0
    )
    builder.add_buffer_particles(
        mod, mod.positions, system, nb, n_buffers=n_buffers, use_buslaev_water_lj=True
    )
    cph, sites = builder.build_constant_ph_force(system, mod.topology, nb, coulomb14_scale=None)

    dq_states = res_type.delta_charges()
    slopes = [-dq / (float(n_buffers) * buf.delta_q) for dq in dq_states]
    lam_buf_at_init = float(sites[1].initial_lambdas[0])
    lam_buf_at_zero = lam_buf_at_init - slopes[0]

    integrator = _make_integrator(temperature, dt_ps)
    cph_sim = ConstantPHSimulation(
        mod.topology,
        system,
        integrator,
        cph,
        platform=platform,
        positions=mod.positions,
        multisite_ph_tracking_states=builder.ph_tracking_states,
    )
    cph_sim.minimize(maxIterations=500)
    cph_sim.equilibrate(steps=npt_equil_steps, freeze_lambda=True, temperature=temperature)

    simplex_grid = generate_simplex_grid(num_states=n_states, step=simplex_step)
    print(f"  [{res_type.name}] Running {len(simplex_grid)} simplex TI windows...", flush=True)
    ms_res = run_ti_calibration_multisite(
        create_context_fn=lambda _: cph_sim.simulation,
        cph_force=cph,
        lambda_grid=simplex_grid,
        equilibration_steps=ti_equil_steps,
        production_steps=ti_prod_steps,
        sample_interval=sample_interval,
        max_degree=max_degree,
        n_blocks=5,
        coord_offset=0,
        buffer_coord_index=n_states,
        buffer_coupling_slopes=slopes,
        buffer_lambda_at_zero=lam_buf_at_zero,
        include_buffer_residual=True,
    )
    coeffs_per_state = [list(c) for c in ms_res.coefficients_per_state]
    print(f"  [{res_type.name}] Simplex TI fit_rmsd={ms_res.fit_rmsd:.3f} kJ/mol", flush=True)

    ibr_history: List[Dict[str, Any]] = []
    charges_by_state = [cph.getGroupTypeStateParameters(0, k)[0] for k in range(n_states)]
    for k in range(n_states):
        cph.setGroupTypeStateParameters(0, k, charges_by_state[k], cal_ph, coeffs_per_state[k])
    cph.setCalibrationMode(False)
    init_l = [1.0 / float(n_states)] * n_states
    init_buf = lam_buf_at_zero + float(np.dot(slopes, init_l))
    cph.setLambdas(cph_sim.context, init_l + [init_buf])
    cph.setLambdaVelocities(cph_sim.context, [0.0] * (n_states + 1))
    cph.updateParametersInContext(cph_sim.context)

    for r_idx in range(ibr_rounds):
        # Reset lambda to simplex center and redraw velocities each round to prevent conformational trapping
        cph.setLambdas(cph_sim.context, init_l + [init_buf])
        cph.setLambdaVelocities(cph_sim.context, [0.0] * (n_states + 1))
        cph_sim.context.setVelocitiesToTemperature(float(temperature) * unit.kelvin)
        traj = _collect_free_lambda_samples(
            cph_sim,
            equil_steps=ibr_equil_steps,
            prod_steps=ibr_prod_steps,
            sample_interval=sample_interval,
        )
        site_lams = traj[:, :n_states]
        pops = compute_multisite_populations(site_lams, low_cutoff=0.2, high_cutoff=0.8)
        damping = (0.5, 0.35, 0.25)[r_idx] if r_idx < 3 else 0.20
        try:
            new_coeffs, flat_err = inverse_boltzmann_refinement_multisite(
                lambda_samples=site_lams,
                temperature=temperature,
                current_coeffs_per_state=coeffs_per_state,
                max_degree=ibr_degree,
                n_bins_per_axis=10,
                damping=damping,
                min_counts=10,
                subtract_dwp_walls=True,
                lambda_bounds=(-0.02, 1.02),
            )
        except ValueError as exc:
            if np.all(np.isfinite(pops.populations)):
                print(
                    f"  [{res_type.name}] Simplex histogram sparse ({exc}); applying linear basin-offset correction",
                    flush=True,
                )
                kT = 8.314462618e-3 * temperature
                fracs = np.maximum(pops.populations, 1e-3)
                fracs /= np.sum(fracs)
                new_coeffs = [list(c) for c in coeffs_per_state]
                ref_frac = fracs[n_states - 1]
                for k in range(n_states - 1):
                    new_coeffs[k][-1] += 0.6 * (-kT * math.log(fracs[k] / ref_frac))
                flat_err = float(-kT * math.log(np.min(fracs) / np.max(fracs)))
            else:
                print(
                    f"  [{res_type.name}] Simplex histogram sparse ({exc}) and insufficient end-state frames; keeping TI coefficients",
                    flush=True,
                )
                new_coeffs = [list(c) for c in coeffs_per_state]
                flat_err = float("nan")

        state_names = ",".join(st.name for st in res_type.states)
        print(
            f"  [{res_type.name}] IBR round {r_idx + 1}/{ibr_rounds}: "
            f"fracs({state_names})={[round(float(x), 3) for x in pops.populations]}, "
            f"flatness={flat_err:.2f} kJ/mol",
            flush=True,
        )
        ibr_history.append({
            "round": r_idx + 1,
            "state_fractions": [float(x) for x in pops.populations],
            "flatness_error_kj": flat_err,
        })
        coeffs_per_state = new_coeffs
        for k in range(n_states):
            cph.setGroupTypeStateParameters(0, k, charges_by_state[k], cal_ph, coeffs_per_state[k])
        cph.updateParametersInContext(cph_sim.context)

    for k in range(n_states):
        res_type.states[k].dvdl_coefficients = coeffs_per_state[k]
    res_type.calibrated = True
    elapsed = time.perf_counter() - t0
    print(f"  [{res_type.name}] Calibration complete in {elapsed:.1f}s", flush=True)
    return {
        "ti_fit_rmsd_kj": ms_res.fit_rmsd,
        "simplex_grid": simplex_grid.tolist(),
        "ti_mean_dvdl": ms_res.mean_dvdl.tolist(),
        "ibr_history": ibr_history,
        "coefficients_per_state": coeffs_per_state,
        "elapsed_s": elapsed,
    }


def apply_validation_pka_offset(
    res_type: TitratableResidueType,
    pka_error: float,
    temperature: float = 300.0,
    damping: float = 1.0,
) -> float:
    """Apply an exact linear-offset correction to ``dvdl_coefficients`` from validation ``pka_error``.

    In ``ConstantPHForce``:
    - 1D (2-state): ``V^MM(lambda) = -int_0^lambda poly(l) dl`` so adding ``delta_c``
      to ``c[-1]`` shifts ``G(deprot) - G(prot)`` by ``-delta_c``. When validation finds
      ``pka_error = fitted_pka - ref_pka < 0`` (too deprotonated), ``delta_c =
      damping * kT ln(10) * pka_error < 0`` raises ``V^MM(1)`` and shifts ``pKa`` up.
    - Multisite (e.g. 3-state HIS where state 0 is protonated reference):
      ``V^MM(1, 0, ..., 0) = -c_0[-1] + ...`` so adding ``delta_0 =
      -damping * kT ln(10) * pka_error`` to ``states[0].dvdl_coefficients[-1]``
      shifts ``V^MM(prot)`` relative to all deprotonated states without altering
      tautomer ratios.

    Returns:
        The applied shift ``delta_c`` (kJ/mol) added to ``states[0].dvdl_coefficients[-1]``.
    """
    if not math.isfinite(pka_error):
        raise ValueError(f"pka_error must be finite, got {pka_error}")
    kT_ln10 = 8.31446261815324e-3 * float(temperature) * math.log(10.0)
    if res_type.is_multisite:
        delta_c = -float(damping) * kT_ln10 * float(pka_error)
    else:
        delta_c = float(damping) * kT_ln10 * float(pka_error)
    coeffs = list(res_type.states[0].dvdl_coefficients)
    if not coeffs:
        coeffs = [0.0]
    coeffs[-1] = float(coeffs[-1]) + delta_c
    res_type.states[0].dvdl_coefficients = coeffs
    return delta_c


def compute_bracketed_polish_step(
    res_type: TitratableResidueType,
    history: Sequence[Tuple[float, float]],
    temperature: float = 300.0,
    round_index: int = 1,
) -> Tuple[float, str]:
    """Compute a sign-flip-safe linear-offset step ``delta_c`` (kJ/mol) from validation history.

    Args:
        res_type: Titratable residue type being polished.
        history: Sequence of ``(c0_last, pka_error)`` observations, newest last.
        temperature: Temperature in Kelvin.
        round_index: 1-based polish round index.

    Returns:
        Tuple ``(delta_c_kj, strategy_label)`` where ``delta_c_kj`` is to be added to
        ``res_type.states[0].dvdl_coefficients[-1]``.
    """
    if not history:
        raise ValueError("history must contain at least one (c0, pka_error) observation")
    curr_c0, curr_err = float(history[-1][0]), float(history[-1][1])
    if not math.isfinite(curr_err):
        raise ValueError(f"pka_error must be finite, got {curr_err}")

    neg_pts = [(float(c), float(e)) for c, e in history if math.isfinite(e) and e < 0.0]
    pos_pts = [(float(c), float(e)) for c, e in history if math.isfinite(e) and e > 0.0]

    # Once both error signs have been observed, use a clamped secant interpolation
    # strictly inside the tightest opposite-sign bracket so noise cannot cause oscillation.
    if neg_pts and pos_pts:
        c_neg, e_neg = min(neg_pts, key=lambda pair: abs(pair[1]))
        c_pos, e_pos = min(pos_pts, key=lambda pair: abs(pair[1]))
        if abs(c_pos - c_neg) > 1e-12:
            alpha = abs(e_neg) / (abs(e_neg) + abs(e_pos))
            alpha = min(0.75, max(0.25, alpha))
            target_c0 = c_neg + alpha * (c_pos - c_neg)
            return float(target_c0 - curr_c0), f"bracketed-secant(alpha={alpha:.2f})"

    schedule = (0.65, 0.50, 0.40) if res_type.is_multisite else (0.75, 0.60, 0.45)
    damping = schedule[min(max(1, int(round_index)) - 1, len(schedule) - 1)]
    kT_ln10 = 8.31446261815324e-3 * float(temperature) * math.log(10.0)
    sign = -1.0 if res_type.is_multisite else 1.0
    delta_c = sign * damping * kT_ln10 * curr_err
    return float(delta_c), f"damping={damping:.2f}"


def validate_model_compound(
    res_name: str,
    lib: ParameterLibrary,
    platform: openmm.Platform,
    forcefield: str,
    ff_files: Sequence[str],
    water_model: str,
    box_nm: float,
    cutoff_nm: float,
    switch_nm: Optional[float],
    temperature: float,
    dt_ps: float,
    n_buffers: int,
    val_equil_steps: int,
    val_prod_steps: int,
    sample_interval: int,
    use_barostat: bool,
    npt_equil_steps: int,
    carboxyl_barrier_kj: float,
    lower_carboxyl: bool,
    cap: str,
    solute_pdb: Optional[Path],
    target_residue_index: Optional[int],
    barrier_kj: float = 5.0,
) -> Dict[str, Any]:
    """Validate calibrated compound pKa recovery with double-well barrier titration."""
    t0 = time.perf_counter()
    res_type = lib.resolve_residue_type(res_name)
    is_ms = res_type.is_multisite
    n_states = res_type.num_states

    if is_ms:
        deprot_pkas = [float(st.reference_pka) for st in res_type.states if st.reference_pka is not None]
        if not deprot_pkas:
            raise ValueError(f"Multisite residue '{res_type.name}' has no non-None reference_pka values.")
        ref_pka_macro = -math.log10(sum(10.0 ** (-p) for p in deprot_pkas))
        ph_values = [round(ref_pka_macro + d, 2) for d in (-1.0, 0.0, 1.0)]
        eff_barrier = barrier_kj / 2.0
    else:
        ref_pka_macro = float(res_type.states[0].reference_pka)
        ph_values = [round(ref_pka_macro + d, 2) for d in (-1.0, 0.0, 1.0)]
        eff_barrier = barrier_kj

    print(
        f"\n=== Validating {res_type.name} ({forcefield}, ref_pKa={ref_pka_macro:.2f}, "
        f"pH={ph_values}, barrier={eff_barrier} kJ/mol, coulomb14_scale={lib.coulomb14_scale:.6f}) ===",
        flush=True,
    )

    mod, system, nb = _build_model_box(
        res_type.name, forcefield, ff_files, cap, box_nm, cutoff_nm, switch_nm, water_model, solute_pdb
    )
    _add_barostat_if_requested(system, temperature, use_barostat)

    builder = ConstantPHBuilder(
        library=lib,
        pH=ph_values[1],
        temperature=temperature,
        lambda_mass=5.0,
        thermostat_tau=2.0,
        use_charge_constraints=True,
        use_multisite_constraints=True,
        calibration_mode=False,
    )
    solute_res = _find_target_residue(mod.topology, res_type, residue_index=target_residue_index)
    builder.register_site_from_residue(mod.topology, solute_res, type_name=res_type.name, barrier=eff_barrier)
    if lower_carboxyl:
        builder.lower_carboxyl_dihedral_barriers(system, mod.topology, target_barrier_kj=carboxyl_barrier_kj)
    builder.add_buffer_particles(
        mod, mod.positions, system, nb, n_buffers=n_buffers, use_buslaev_water_lj=True
    )
    cph, sites = builder.build_constant_ph_force(system, mod.topology, nb, coulomb14_scale=None)
    buf = lib.buffer

    if is_ms:
        dq_states = res_type.delta_charges()
        slopes = [-dq / (float(n_buffers) * buf.delta_q) for dq in dq_states]
        lam_buf_at_init = float(sites[1].initial_lambdas[0])
        lam_buf_at_zero = lam_buf_at_init - slopes[0]
        mid_site = [1.0 / float(n_states)] * n_states
        mid_lams = mid_site + [lam_buf_at_zero + float(np.dot(slopes, mid_site))]
    else:
        lam_buf_at_zero = float(sites[1].initial_lambdas[0])
        delta_q_site = float(res_type.delta_charges()[0])
        buf_slope = -delta_q_site / (float(n_buffers) * buf.delta_q)
        mid_lams = [0.5, lam_buf_at_zero + 0.5 * buf_slope]

    integrator = _make_integrator(temperature, dt_ps)
    cph_sim = ConstantPHSimulation(
        mod.topology,
        system,
        integrator,
        cph,
        platform=platform,
        positions=mod.positions,
        multisite_ph_tracking_states=builder.ph_tracking_states,
    )
    cph_sim.minimize(maxIterations=500)
    cph_sim.equilibrate(steps=npt_equil_steps, freeze_lambda=True, temperature=temperature)

    deprot_fracs: List[float] = []
    per_ph: Dict[str, Any] = {}

    for ph in ph_values:
        cph_sim.set_pH(ph)
        # Charge-neutral midpoint reset & velocity redraw prevent slow basin memory between pH windows
        cph.setLambdas(cph_sim.context, mid_lams)
        cph.setLambdaVelocities(cph_sim.context, [0.0] * len(mid_lams))
        cph_sim.context.setVelocitiesToTemperature(float(temperature) * unit.kelvin)
        traj = _collect_free_lambda_samples(
            cph_sim,
            equil_steps=val_equil_steps,
            prod_steps=val_prod_steps,
            sample_interval=sample_interval,
        )
        if is_ms:
            pops = compute_multisite_populations(traj[:, :n_states], low_cutoff=0.2, high_cutoff=0.8)
            s_deprot = float(1.0 - pops.populations[0])
            deprot_fracs.append(s_deprot)
            per_ph[f"{ph:.2f}"] = {
                "state_fractions": [float(x) for x in pops.populations],
                "state_stderrs": [float(x) for x in pops.stderrs],
                "deprot_fraction": s_deprot,
            }
            pop_str = ", ".join(
                f"{st.name}={pops.populations[k]:.3f}" for k, st in enumerate(res_type.states)
            )
            print(f"  [{res_type.name}] pH={ph:.2f}: {pop_str} (S_deprot={s_deprot:.3f})", flush=True)
        else:
            pres = compute_protonation_fraction(traj[:, 0], low_cutoff=0.2, high_cutoff=0.8)
            deprot_fracs.append(float(pres.deprot_fraction))
            per_ph[f"{ph:.2f}"] = {
                "deprot_fraction": float(pres.deprot_fraction),
                "deprot_stderr": float(pres.deprot_stderr),
                "n_transitions": int(pres.n_transitions),
            }
            print(
                f"  [{res_type.name}] pH={ph:.2f}: S_deprot={pres.deprot_fraction:.3f} +/- "
                f"{pres.deprot_stderr:.3f} (n_trans={pres.n_transitions})",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    if all(math.isfinite(x) for x in deprot_fracs):
        fit = fit_titration_curve(ph_values, deprot_fracs, stderrs=None, fix_hill_n=True)
        fitted_pka: Optional[float] = float(fit.pka)
        fitted_pka_stderr: Optional[float] = float(fit.pka_stderr)
        pka_err: Optional[float] = float(fit.pka - ref_pka_macro)
        r_sq: Optional[float] = float(fit.r_squared)
        print(
            f"  [{res_type.name}] Fitted pKa = {fit.pka:.3f} +/- {fit.pka_stderr:.3f} "
            f"(ref={ref_pka_macro:.3f}, err={pka_err:+.3f} pH units) in {elapsed:.1f}s",
            flush=True,
        )
    else:
        fitted_pka = None
        fitted_pka_stderr = None
        pka_err = None
        r_sq = None
        print(
            f"  [{res_type.name}] Insufficient end-state samples for pKa fit "
            f"(S_deprot={deprot_fracs}) in {elapsed:.1f}s",
            flush=True,
        )
    return {
        "ref_pka": ref_pka_macro,
        "fitted_pka": fitted_pka,
        "fitted_pka_stderr": fitted_pka_stderr,
        "pka_error": pka_err,
        "r_squared": r_sq,
        "per_ph": per_ph,
        "elapsed_s": elapsed,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Force-field-agnostic CpHMD TI/IBR calibration and validation CLI."
    )
    parser.add_argument(
        "--forcefield",
        type=str,
        default="charmm36m",
        choices=["charmm36m", "amber14sb", "custom"],
        help="Force-field preset or 'custom' (default: charmm36m).",
    )
    parser.add_argument(
        "--ff-xml",
        nargs="+",
        default=None,
        help="OpenMM ForceField XML files (required for --forcefield custom; optional override for presets).",
    )
    parser.add_argument(
        "--solute-pdb",
        type=Path,
        default=None,
        help="Custom protonated solute PDB/PDBx file (uses build_solvated_solute_box).",
    )
    parser.add_argument(
        "--target-residue-index",
        type=int,
        default=None,
        help="Explicit 0-based topology residue index inside --solute-pdb.",
    )
    parser.add_argument(
        "--water-model",
        type=str,
        default="tip3p",
        help="OpenMM Modeller.addSolvent water model (default: tip3p).",
    )
    parser.add_argument("--platform", type=str, default="auto", help="OpenMM platform (auto, CUDA, Metal, OpenCL, CPU).")
    parser.add_argument(
        "--residues",
        nargs="+",
        default=["BUF", "ASP", "GLU", "LYS", "TYR", "CYS", "HIS"],
        help="Residues/species to calibrate (e.g. BUF ASP GLU LYS TYR CYS HIS, or custom ligand name).",
    )
    parser.add_argument("--cap", type=str, default=None, help="C-terminal cap (default: CT3 for charmm36m, NME for amber14sb).")
    parser.add_argument("--box-nm", type=float, default=3.2, help="Cubic water box edge length in nm (default: 3.2).")
    parser.add_argument("--cutoff-nm", type=float, default=None, help="PME/LJ cutoff in nm (default: 1.2 charmm36m, 1.0 amber14sb/custom).")
    parser.add_argument("--switch-nm", type=str, default="auto", help="LJ switching distance in nm, 'none', or 'auto' (default: auto).")
    parser.add_argument("--temperature", type=float, default=300.0, help="Temperature in K (default: 300).")
    parser.add_argument("--dt-ps", type=float, default=0.002, help="Timestep in ps (default: 0.002).")
    parser.add_argument("--n-buffers", type=int, default=4, help="Collective BUF count (default: 4).")
    parser.add_argument("--no-barostat", action="store_true", help="Disable MonteCarloBarostat (run NVT).")
    parser.add_argument("--no-lower-carboxyl", action="store_true", help="Skip lowering ASP/GLU carboxyl C-O-H torsion barriers.")
    parser.add_argument("--npt-equil-steps", type=int, default=10000, help="Initial equilibration steps (default: 10000).")
    parser.add_argument("--ti-equil-steps", type=int, default=3000, help="TI equilibration steps per window (default: 3000).")
    parser.add_argument("--ti-prod-steps", type=int, default=15000, help="TI production steps per window (default: 15000).")
    parser.add_argument("--ibr-rounds", type=int, default=3, help="Number of IBR refinement rounds (default: 3).")
    parser.add_argument(
        "--ibr-rounds-multisite",
        type=int,
        default=None,
        help="Optional override for multisite IBR rounds (defaults to --ibr-rounds).",
    )
    parser.add_argument("--ibr-equil-steps", type=int, default=5000, help="IBR equilibration steps per round (default: 5000).")
    parser.add_argument("--ibr-prod-steps", type=int, default=120000, help="IBR production steps per round (default: 120000).")
    parser.add_argument(
        "--ibr-prod-steps-multisite",
        type=int,
        default=None,
        help="Optional override for multisite IBR production steps per round (defaults to --ibr-prod-steps).",
    )
    parser.add_argument("--val-equil-steps", type=int, default=5000, help="Validation equilibration steps per pH (default: 5000).")
    parser.add_argument("--val-prod-steps", type=int, default=150000, help="Validation production steps per pH (default: 150000).")
    parser.add_argument(
        "--val-prod-steps-multisite",
        type=int,
        default=None,
        help="Optional override for multisite validation production steps per pH (defaults to --val-prod-steps).",
    )
    parser.add_argument("--sample-interval", type=int, default=100, help="Steps between lambda/dvdl samples (default: 100).")
    parser.add_argument("--degree-buf", type=int, default=4, help="1D polynomial degree for BUF (default: 4).")
    parser.add_argument("--degree-1d", type=int, default=5, help="1D TI polynomial degree for 2-state species (default: 5).")
    parser.add_argument("--ibr-degree", type=int, default=3, help="1D IBR residual polynomial degree (default: 3).")
    parser.add_argument("--degree-multisite", type=int, default=3, help="Multisite TI polynomial max_degree (default: 3).")
    parser.add_argument("--ibr-degree-multisite", type=int, default=2, help="Multisite IBR residual polynomial max_degree (default: 2).")
    parser.add_argument("--simplex-step", type=float, default=0.2, help="Simplex grid step for multisite TI (default: 0.2).")
    parser.add_argument("--carboxyl-barrier-kj", type=float, default=2.0, help="Per-torsion lowered carboxyl C-O-H barrier (default: 2.0 kJ/mol).")
    parser.add_argument("--barrier-kj", type=float, default=5.0, help="Effective double-well barrier for validation (default: 5.0 kJ/mol; halved for multisite).")
    parser.add_argument("--skip-validation", action="store_true", help="Skip pKa validation runs.")
    parser.add_argument("--validate-only", action="store_true", help="Skip calibration and only validate --input-lib.")
    parser.add_argument(
        "--val-polish-rounds",
        type=int,
        default=2,
        help="Max post-validation linear-offset polish + re-validation rounds if |pKa error| > --val-pka-tol (default: 2; disabled in --validate-only).",
    )
    parser.add_argument(
        "--val-pka-tol",
        type=float,
        default=0.20,
        help="Model-compound validation |pKa error| tolerance in pH units (default: 0.20).",
    )
    parser.add_argument(
        "--fail-on-val-error",
        action="store_true",
        help="Exit non-zero if any validated compound still exceeds --val-pka-tol after polish.",
    )
    parser.add_argument("--resume", action="store_true", help="Skip species already recorded in --report-json.")
    parser.add_argument("--input-lib", type=Path, default=None, help="Existing ParameterLibrary JSON to load/resume (required for --forcefield custom).")
    parser.add_argument("--output-lib", type=Path, default=None, help="Output calibrated ParameterLibrary JSON path.")
    parser.add_argument("--report-json", type=Path, default=None, help="Output JSON diagnostics & validation report.")
    args = parser.parse_args(argv)

    ff_files, buf_ff_files, cutoff_nm, switch_nm, cap = _resolve_ff_settings(args)
    platform = _select_platform(args.platform)
    print(f"Using OpenMM platform: {platform.getName()} | forcefield: {args.forcefield}", flush=True)

    if args.output_lib is None:
        default_out = {
            "charmm36m": Path("omm_cph/data/charmm36m_tip3p_calibrated.json"),
            "amber14sb": Path("omm_cph/data/amber14sb_tip3p_calibrated.json"),
            "custom": Path("custom_tip3p_calibrated.json"),
        }[args.forcefield]
        output_lib = default_out
    else:
        output_lib = args.output_lib

    if args.report_json is None:
        default_rep = {
            "charmm36m": Path("benchmarks/calibration_charmm36m_report.json"),
            "amber14sb": Path("benchmarks/calibration_amber14sb_report.json"),
            "custom": Path("calibration_custom_report.json"),
        }[args.forcefield]
        report_json = default_rep
    else:
        report_json = args.report_json

    if args.input_lib is not None and args.input_lib.exists():
        lib = load_parameter_library(args.input_lib)
    elif args.forcefield == "charmm36m":
        lib = default_charmm36m_library()
    elif args.forcefield == "amber14sb":
        lib = default_amber14sb_library()
    else:
        raise ValueError("--input-lib pointing to an existing ParameterLibrary JSON is required for --forcefield custom.")

    lib.metadata.update({
        "forcefield_preset": args.forcefield,
        "forcefield": list(ff_files),
        "buffer_forcefield": list(buf_ff_files),
        "water_model": args.water_model,
        "coulomb14_scale": float(lib.coulomb14_scale),
        "cap": cap if args.solute_pdb is None else None,
        "solute_pdb": str(args.solute_pdb) if args.solute_pdb is not None else None,
        "box_nm": args.box_nm,
        "nonbonded_cutoff_nm": cutoff_nm,
        "switch_distance_nm": switch_nm,
        "ewald_error_tolerance": 5e-4,
        "temperature_k": args.temperature,
        "dt_ps": args.dt_ps,
        "n_buffers": args.n_buffers,
        "carboxyl_barrier_kj": args.carboxyl_barrier_kj,
        "lower_carboxyl": not args.no_lower_carboxyl,
        "platform": platform.getName(),
    })

    report: Dict[str, Any] = {}
    if report_json.exists():
        try:
            report = json.loads(report_json.read_text(encoding="utf-8"))
        except Exception:
            report = {}
    report.setdefault("calibration", {})
    report.setdefault("validation", {})
    report["settings"] = dict(lib.metadata)

    targets = [r.strip().upper() for r in args.residues]
    use_barostat = not args.no_barostat
    lower_carboxyl = not args.no_lower_carboxyl

    if not args.validate_only:
        if "BUF" in targets:
            if args.resume and "BUF" in report["calibration"]:
                print("Skipping BUF calibration (--resume: already in report).", flush=True)
            else:
                report["calibration"]["BUF"] = calibrate_buffer(
                    lib=lib,
                    platform=platform,
                    forcefield=args.forcefield,
                    buf_ff_files=buf_ff_files,
                    water_model=args.water_model,
                    box_nm=args.box_nm,
                    cutoff_nm=cutoff_nm,
                    switch_nm=switch_nm,
                    temperature=args.temperature,
                    dt_ps=args.dt_ps,
                    ti_equil_steps=args.ti_equil_steps,
                    ti_prod_steps=args.ti_prod_steps,
                    sample_interval=args.sample_interval,
                    degree=args.degree_buf,
                    use_barostat=use_barostat,
                    npt_equil_steps=args.npt_equil_steps,
                )
                _save_outputs(lib, output_lib, report, report_json)

        for rname in targets:
            if rname == "BUF":
                continue
            res_type = lib.resolve_residue_type(rname)
            key = res_type.name
            if args.resume and key in report["calibration"]:
                print(f"Skipping {key} calibration (--resume: already in report).", flush=True)
                continue
            if res_type.is_multisite:
                report["calibration"][key] = calibrate_multisite_residue(
                    res_name=key,
                    lib=lib,
                    platform=platform,
                    forcefield=args.forcefield,
                    ff_files=ff_files,
                    water_model=args.water_model,
                    box_nm=args.box_nm,
                    cutoff_nm=cutoff_nm,
                    switch_nm=switch_nm,
                    temperature=args.temperature,
                    dt_ps=args.dt_ps,
                    n_buffers=args.n_buffers,
                    ti_equil_steps=args.ti_equil_steps,
                    ti_prod_steps=args.ti_prod_steps,
                    ibr_rounds=(
                        args.ibr_rounds_multisite
                        if args.ibr_rounds_multisite is not None
                        else args.ibr_rounds
                    ),
                    ibr_equil_steps=args.ibr_equil_steps,
                    ibr_prod_steps=(
                        args.ibr_prod_steps_multisite
                        if args.ibr_prod_steps_multisite is not None
                        else args.ibr_prod_steps
                    ),
                    sample_interval=args.sample_interval,
                    max_degree=args.degree_multisite,
                    ibr_degree=args.ibr_degree_multisite,
                    simplex_step=args.simplex_step,
                    use_barostat=use_barostat,
                    npt_equil_steps=args.npt_equil_steps,
                    cap=cap,
                    solute_pdb=args.solute_pdb,
                    target_residue_index=args.target_residue_index,
                )
            else:
                report["calibration"][key] = calibrate_2state_residue(
                    res_name=key,
                    lib=lib,
                    platform=platform,
                    forcefield=args.forcefield,
                    ff_files=ff_files,
                    water_model=args.water_model,
                    box_nm=args.box_nm,
                    cutoff_nm=cutoff_nm,
                    switch_nm=switch_nm,
                    temperature=args.temperature,
                    dt_ps=args.dt_ps,
                    n_buffers=args.n_buffers,
                    ti_equil_steps=args.ti_equil_steps,
                    ti_prod_steps=args.ti_prod_steps,
                    ibr_rounds=args.ibr_rounds,
                    ibr_equil_steps=args.ibr_equil_steps,
                    ibr_prod_steps=(
                        args.ibr_prod_steps_multisite
                        if args.ibr_prod_steps_multisite is not None
                        else args.ibr_prod_steps
                    ),
                    sample_interval=args.sample_interval,
                    degree=args.degree_1d,
                    ibr_degree=args.ibr_degree,
                    use_barostat=use_barostat,
                    npt_equil_steps=args.npt_equil_steps,
                    carboxyl_barrier_kj=args.carboxyl_barrier_kj,
                    lower_carboxyl=lower_carboxyl,
                    cap=cap,
                    solute_pdb=args.solute_pdb,
                    target_residue_index=args.target_residue_index,
                )
            _save_outputs(lib, output_lib, report, report_json)

    if not args.skip_validation:
        max_polish = 0 if args.validate_only else max(0, int(args.val_polish_rounds))
        val_tol = float(args.val_pka_tol)
        for rname in targets:
            if rname == "BUF":
                continue
            res_type = lib.resolve_residue_type(rname)
            key = res_type.name
            if args.resume and key in report["validation"]:
                prev_err = report["validation"][key].get("pka_error")
                if prev_err is not None and abs(float(prev_err)) <= val_tol:
                    print(
                        f"Skipping {key} validation (--resume: already in report with err={float(prev_err):+.3f}).",
                        flush=True,
                    )
                    continue
                print(
                    f"Re-validating {key} despite --resume (previous pka_error={prev_err} exceeds tol={val_tol:.2f}).",
                    flush=True,
                )
            val_prod_steps_eff = (
                args.val_prod_steps_multisite
                if (res_type.is_multisite and args.val_prod_steps_multisite is not None)
                else args.val_prod_steps
            )
            val_res = validate_model_compound(
                res_name=key,
                lib=lib,
                platform=platform,
                forcefield=args.forcefield,
                ff_files=ff_files,
                water_model=args.water_model,
                box_nm=args.box_nm,
                cutoff_nm=cutoff_nm,
                switch_nm=switch_nm,
                temperature=args.temperature,
                dt_ps=args.dt_ps,
                n_buffers=args.n_buffers,
                val_equil_steps=args.val_equil_steps,
                val_prod_steps=val_prod_steps_eff,
                sample_interval=args.sample_interval,
                use_barostat=use_barostat,
                npt_equil_steps=args.npt_equil_steps,
                carboxyl_barrier_kj=args.carboxyl_barrier_kj,
                lower_carboxyl=lower_carboxyl,
                cap=cap,
                solute_pdb=args.solute_pdb,
                target_residue_index=args.target_residue_index,
                barrier_kj=args.barrier_kj,
            )
            polish_history: List[Dict[str, Any]] = []
            c0_obs: List[Tuple[float, float]] = []
            best_coeffs: List[List[float]] = [list(st.dvdl_coefficients) for st in res_type.states]
            best_val_res: Dict[str, Any] = val_res
            best_abs_err = (
                abs(float(val_res["pka_error"]))
                if val_res.get("pka_error") is not None and math.isfinite(float(val_res["pka_error"]))
                else float("inf")
            )
            for p_round in range(1, max_polish + 1):
                pka_err = val_res.get("pka_error")
                if pka_err is None or not math.isfinite(float(pka_err)):
                    break
                if abs(float(pka_err)) <= val_tol:
                    break
                coeffs0 = list(res_type.states[0].dvdl_coefficients)
                if not coeffs0:
                    coeffs0 = [0.0]
                c0_obs.append((float(coeffs0[-1]), float(pka_err)))
                delta_c, strategy = compute_bracketed_polish_step(
                    res_type, c0_obs, temperature=args.temperature, round_index=p_round
                )
                coeffs0[-1] = float(coeffs0[-1]) + delta_c
                res_type.states[0].dvdl_coefficients = coeffs0
                print(
                    f"  [{key}] Validation |err|={abs(float(pka_err)):.3f} > {val_tol:.2f}; "
                    f"polish round {p_round}/{max_polish}: applied delta_c={delta_c:+.3f} kJ/mol "
                    f"({strategy}) and re-validating on a fresh box...",
                    flush=True,
                )
                polish_history.append({
                    "round": p_round,
                    "pre_pka_error": float(pka_err),
                    "strategy": strategy,
                    "delta_c_kj": float(delta_c),
                })
                val_res = validate_model_compound(
                    res_name=key,
                    lib=lib,
                    platform=platform,
                    forcefield=args.forcefield,
                    ff_files=ff_files,
                    water_model=args.water_model,
                    box_nm=args.box_nm,
                    cutoff_nm=cutoff_nm,
                    switch_nm=switch_nm,
                    temperature=args.temperature,
                    dt_ps=args.dt_ps,
                    n_buffers=args.n_buffers,
                    val_equil_steps=args.val_equil_steps,
                    val_prod_steps=val_prod_steps_eff,
                    sample_interval=args.sample_interval,
                    use_barostat=use_barostat,
                    npt_equil_steps=args.npt_equil_steps,
                    carboxyl_barrier_kj=args.carboxyl_barrier_kj,
                    lower_carboxyl=lower_carboxyl,
                    cap=cap,
                    solute_pdb=args.solute_pdb,
                    target_residue_index=args.target_residue_index,
                    barrier_kj=args.barrier_kj,
                )
                new_err = val_res.get("pka_error")
                if new_err is not None and math.isfinite(float(new_err)):
                    if abs(float(new_err)) < best_abs_err:
                        best_abs_err = abs(float(new_err))
                        best_coeffs = [list(st.dvdl_coefficients) for st in res_type.states]
                        best_val_res = val_res
            if polish_history:
                final_err = val_res.get("pka_error")
                final_abs = (
                    abs(float(final_err))
                    if final_err is not None and math.isfinite(float(final_err))
                    else float("inf")
                )
                if best_abs_err < final_abs:
                    for st, bc in zip(res_type.states, best_coeffs):
                        st.dvdl_coefficients = list(bc)
                    val_res = dict(best_val_res)
                    val_res["restored_best_polish"] = True
                    print(
                        f"  [{key}] Restored best validation parameters across polish rounds "
                        f"(|err|={best_abs_err:.3f} vs final {final_abs:.3f} pH units).",
                        flush=True,
                    )
                val_res["polish_history"] = polish_history
                if key in report["calibration"]:
                    if res_type.is_multisite:
                        report["calibration"][key]["coefficients_per_state"] = [
                            list(st.dvdl_coefficients) for st in res_type.states
                        ]
                    else:
                        report["calibration"][key]["coefficients"] = list(
                            res_type.states[0].dvdl_coefficients
                        )
            report["validation"][key] = val_res
            _save_outputs(lib, output_lib, report, report_json)

        if args.fail_on_val_error:
            failed = []
            for rname in targets:
                if rname == "BUF":
                    continue
                key = lib.resolve_residue_type(rname).name
                err = report["validation"].get(key, {}).get("pka_error")
                if err is None or not math.isfinite(float(err)) or abs(float(err)) > val_tol:
                    failed.append((key, err))
            if failed:
                _save_outputs(lib, output_lib, report, report_json)
                msg = ", ".join(f"{k}={v}" for k, v in failed)
                print(
                    f"\nERROR: Model-compound validation failed tolerance ({val_tol:.2f} pH units): {msg}",
                    file=sys.stderr,
                    flush=True,
                )
                return 1

    _save_outputs(lib, output_lib, report, report_json)
    print(f"\nSaved calibrated library to {output_lib} and report to {report_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
