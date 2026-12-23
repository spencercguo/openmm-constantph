#!/usr/bin/env python3
"""Production CHARMM36m + TIP3P model-compound calibration & validation pipeline.

Calibrates ``dvdl_coefficients`` for:
- ``BUF`` (Buslaev et al. 2022 charge-neutralizing proton buffer)
- 2-state capped amino acids ``ACE-X-CT3``: ``ASP``, ``GLU``, ``LYS``, ``TYR``, ``CYS``
- 3-state multisite capped histidine ``ACE-HSP-CT3``: ``HIS`` (``HSP``, ``HSD``, ``HSE``)

using fixed-lambda Thermodynamic Integration (TI) followed by free-lambda
Inverse-Boltzmann Refinement (IBR), then validates model-compound pKa recovery
with barrier=5.0 kJ/mol titration simulations and saves the calibrated library
JSON via ``save_parameter_library()``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import openmm
import openmm.unit as unit

from omm_cph import (
    ConstantPHBuilder,
    ConstantPHSimulation,
    ParameterLibrary,
    build_buffer_calibration_box,
    build_capped_amino_acid,
    compute_multisite_populations,
    compute_protonation_fraction,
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


def calibrate_buffer(
    lib: ParameterLibrary,
    platform: openmm.Platform,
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
    """Calibrate single-particle BUF dvdl_coefficients in a strictly neutral 2-BUF TIP3P box."""
    t0 = time.perf_counter()
    print(f"\n=== Calibrating BUF (2-BUF neutral TIP3P box, L={box_nm} nm) ===", flush=True)

    mod, system, nb = build_buffer_calibration_box(
        box_nm=box_nm,
        nonbonded_cutoff_nm=cutoff_nm,
        switch_distance_nm=switch_nm,
    )
    _add_barostat_if_requested(system, temperature, use_barostat)

    # Place 2 BUF particles far apart by repurposing 2 waters via ConstantPHBuilder,
    # then create a 2-site ConstantPHForce (each with bufferMultiplier=1) so we can
    # set lambda_0 = lam and lambda_1 = 1 - lam (Q_tot = 0 identically at every window).
    tmp_builder = ConstantPHBuilder(
        library=lib,
        pH=7.0,
        temperature=temperature,
        use_charge_constraints=False,
        calibration_mode=True,
    )
    buf_indices, pos_nm = tmp_builder.add_buffer_particles(
        mod, mod.positions, system, nb, n_buffers=2, min_solute_distance_nm=0.0, use_buslaev_water_lj=True
    )
    # Build two separate 1-copy BUF sites so we get independent dvdl_elec[0] & dvdl_elec[1]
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

    # Sync CustomNonbondedForce exclusions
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
        blocks = np.array_split(s0, 5)
        err_s0[idx] = float(np.std([np.mean(b) for b in blocks], ddof=1) / math.sqrt(5))
        print(
            f"  [BUF] window {idx + 1:2d}/{len(lam_grid)} (lam={lam:.2f}): "
            f"<dV/dl_0>={raw_s0[idx]:+8.2f} +/- {err_s0[idx]:.2f}, "
            f"<dV/dl_1(1-lam)>={raw_s1[idx]:+8.2f} kJ/mol",
            flush=True,
        )

    # Combine site 0 at lam with site 1 from the symmetric window (1 - lam)
    combined_mean = 0.5 * (raw_s0 + raw_s1[::-1])
    coeffs, fit_rmsd, dg_prof = fit_1d_calibration_polynomial(lam_grid, combined_mean, degree=degree)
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


def calibrate_2state_residue(
    res_name: str,
    lib: ParameterLibrary,
    platform: openmm.Platform,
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
    cap: str,
) -> Dict[str, Any]:
    """Calibrate a 2-state ACE-X-CT3 model compound via constrained TI + IBR."""
    t0 = time.perf_counter()
    res_type = lib.resolve_residue_type(res_name)
    ref_pka = float(res_type.states[0].reference_pka)
    delta_q_site = float(res_type.delta_charges()[0])
    q_state0 = float(res_type.net_charge(None))
    buf = lib.buffer
    print(
        f"\n=== Calibrating {res_type.name} (ACE-{res_type.name}-{cap}, ref_pKa={ref_pka:.2f}, "
        f"dQ={delta_q_site:+.1f} e, M={n_buffers} BUF) ===",
        flush=True,
    )

    mod, system, nb = build_capped_amino_acid(
        res_type.name,
        cap=cap,
        box_nm=box_nm,
        nonbonded_cutoff_nm=cutoff_nm,
        switch_distance_nm=switch_nm,
    )
    _add_barostat_if_requested(system, temperature, use_barostat)

    # Start with zero site coefficients for clean TI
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
    solute_res = next(mod.topology.residues())
    builder.register_site_from_residue(mod.topology, solute_res, type_name=res_type.name, barrier=0.0)
    n_lowered = builder.lower_carboxyl_dihedral_barriers(
        system, mod.topology, target_barrier_kj=carboxyl_barrier_kj
    )
    builder.add_buffer_particles(
        mod, mod.positions, system, nb, n_buffers=n_buffers, use_buslaev_water_lj=True
    )
    cph, sites = builder.build_constant_ph_force(system, mod.topology, nb, coulomb14_scale=1.0)

    # Compute exact charge-neutral buffer mapping:
    # Q_fixed (= 0 for ACE-X-CT3 backbone+waters) + q_state0 + delta_q_site * lam + M * (q_min + delta_q * lam_buf) = 0
    # Compute exact Q_nonbuf_at_lam0 from the initial buffer lambda set by builder (which was built at lam=0.0)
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

    # Phase A: Fixed-lambda constrained TI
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

    # Phase B: Free-lambda Inverse-Boltzmann Refinement (barrier = 0, pH = ref_pKa)
    ibr_history: List[Dict[str, Any]] = []
    charges_state1, state_pka, _ = cph.getGroupTypeStateParameters(0, 0)
    cph.setGroupTypeStateParameters(0, 0, charges_state1, ref_pka, coeffs)
    cph.setCalibrationMode(False)
    cph.setLambdas(cph_sim.context, [0.5, lam_buf_at_zero + 0.5 * buf_slope])
    cph.setLambdaVelocities(cph_sim.context, [0.0, 0.0])
    cph.updateParametersInContext(cph_sim.context)

    for r_idx in range(ibr_rounds):
        traj = _collect_free_lambda_samples(
            cph_sim,
            equil_steps=ibr_equil_steps,
            prod_steps=ibr_prod_steps,
            sample_interval=sample_interval,
        )
        lam_samples = traj[:, 0]
        prot_res = compute_protonation_fraction(lam_samples, low_cutoff=0.2, high_cutoff=0.8)
        damping = 0.5 if r_idx == 0 else (0.35 if r_idx == 1 else 0.25)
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
            # Fallback if distribution was strongly tilted toward one basin: apply a linear tilt correction
            eps = 1e-3
            s_clipped = min(1.0 - eps, max(eps, prot_res.deprot_fraction))
            kT = 8.314462618e-3 * temperature
            tilt_kj = -kT * math.log(s_clipped / (1.0 - s_clipped))
            new_coeffs = list(coeffs)
            new_coeffs[-1] += 0.7 * tilt_kj
            flat_err = abs(tilt_kj)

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


def calibrate_his_multisite(
    lib: ParameterLibrary,
    platform: openmm.Platform,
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
) -> Dict[str, Any]:
    """Calibrate 3-state multisite ACE-HSP-CT3 (HSP/HSD/HSE) via 2D simplex TI + IBR."""
    t0 = time.perf_counter()
    res_type = lib.resolve_residue_type("HIS")
    buf = lib.buffer
    print(
        f"\n=== Calibrating HIS 3-state (ACE-HSP-{cap}, max_degree={max_degree}, "
        f"ibr_degree={ibr_degree}, simplex_step={simplex_step}, M={n_buffers} BUF) ===",
        flush=True,
    )

    mod, system, nb = build_capped_amino_acid(
        "HIS",
        cap=cap,
        box_nm=box_nm,
        nonbonded_cutoff_nm=cutoff_nm,
        switch_distance_nm=switch_nm,
    )
    _add_barostat_if_requested(system, temperature, use_barostat)

    # Zero coefficients before TI
    for st in res_type.states:
        st.dvdl_coefficients = [0.0]

    # Set simulation pH = 7.0; during IBR flatness refinement we temporarily set all 3
    # states' ref_pka = 7.0 so V^pH == 0 identically across the simplex.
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
    solute_res = next(mod.topology.residues())
    builder.register_site_from_residue(
        mod.topology, solute_res, type_name="HIS", initial_lambdas=[1.0, 0.0, 0.0], barrier=0.0
    )
    builder.add_buffer_particles(
        mod, mod.positions, system, nb, n_buffers=n_buffers, use_buslaev_water_lj=True
    )
    cph, sites = builder.build_constant_ph_force(system, mod.topology, nb, coulomb14_scale=1.0)

    # Charge mapping: Q_HIS = 1.0 * lam_0 + 0.0 * lam_1 + 0.0 * lam_2
    # At [1, 0, 0], builder set lam_buf = lam_buf_at_hsp.
    # For general [l0, l1, l2]: lam_buf = lam_buf_at_zero + dot(slopes, [l0, l1, l2])
    dq_states = res_type.delta_charges()  # [+1.0, 0.0, 0.0]
    slopes = [-dq / (float(n_buffers) * buf.delta_q) for dq in dq_states]
    lam_buf_at_hsp = float(sites[1].initial_lambdas[0])
    lam_buf_at_zero = lam_buf_at_hsp - slopes[0] * 1.0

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

    # Phase A: 2D Simplex Fixed-lambda TI
    simplex_grid = generate_simplex_grid(num_states=3, step=simplex_step)
    print(f"  [HIS] Running {len(simplex_grid)} simplex TI windows...", flush=True)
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
        buffer_coord_index=3,
        buffer_coupling_slopes=slopes,
        buffer_lambda_at_zero=lam_buf_at_zero,
        include_buffer_residual=True,
    )
    coeffs_per_state = [list(c) for c in ms_res.coefficients_per_state]
    print(f"  [HIS] Simplex TI fit_rmsd={ms_res.fit_rmsd:.3f} kJ/mol", flush=True)

    # Phase B: 2D Simplex Free-lambda IBR (barrier=0, all ref_pka == cal_ph so V^pH == 0)
    ibr_history: List[Dict[str, Any]] = []
    charges_by_state = [cph.getGroupTypeStateParameters(0, k)[0] for k in range(3)]
    for k in range(3):
        cph.setGroupTypeStateParameters(0, k, charges_by_state[k], cal_ph, coeffs_per_state[k])
    cph.setCalibrationMode(False)
    init_l = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    init_buf = lam_buf_at_zero + float(np.dot(slopes, init_l))
    cph.setLambdas(cph_sim.context, init_l + [init_buf])
    cph.setLambdaVelocities(cph_sim.context, [0.0, 0.0, 0.0, 0.0])
    cph.updateParametersInContext(cph_sim.context)

    for r_idx in range(ibr_rounds):
        traj = _collect_free_lambda_samples(
            cph_sim,
            equil_steps=ibr_equil_steps,
            prod_steps=ibr_prod_steps,
            sample_interval=sample_interval,
        )
        his_lams = traj[:, :3]
        pops = compute_multisite_populations(his_lams, low_cutoff=0.2, high_cutoff=0.8)
        damping = 0.5 if r_idx == 0 else (0.35 if r_idx == 1 else 0.25)
        try:
            new_coeffs, flat_err = inverse_boltzmann_refinement_multisite(
                lambda_samples=his_lams,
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
            # Fallback: adjust linear constant terms (offset relative to HSE) from state populations
            print(f"  [HIS] 2D histogram sparse ({exc}); applying linear basin-offset correction", flush=True)
            kT = 8.314462618e-3 * temperature
            fracs = np.maximum(pops.populations, 1e-3)
            fracs /= np.sum(fracs)
            new_coeffs = [list(c) for c in coeffs_per_state]
            # Constant term is the last entry of all_monomial_exponents(2, max_degree)
            new_coeffs[0][-1] += 0.6 * (-kT * math.log(fracs[0] / fracs[2]))
            new_coeffs[1][-1] += 0.6 * (-kT * math.log(fracs[1] / fracs[2]))
            flat_err = float(-kT * math.log(np.min(fracs) / np.max(fracs)))

        print(
            f"  [HIS] IBR round {r_idx + 1}/{ibr_rounds}: "
            f"fracs(HSP,HSD,HSE)={[round(float(x), 3) for x in pops.populations]}, "
            f"flatness={flat_err:.2f} kJ/mol",
            flush=True,
        )
        ibr_history.append({
            "round": r_idx + 1,
            "state_fractions": [float(x) for x in pops.populations],
            "flatness_error_kj": flat_err,
        })
        coeffs_per_state = new_coeffs
        for k in range(3):
            cph.setGroupTypeStateParameters(0, k, charges_by_state[k], cal_ph, coeffs_per_state[k])
        cph.updateParametersInContext(cph_sim.context)

    for k in range(3):
        res_type.states[k].dvdl_coefficients = coeffs_per_state[k]
    res_type.calibrated = True
    elapsed = time.perf_counter() - t0
    print(f"  [HIS] Calibration complete in {elapsed:.1f}s", flush=True)
    return {
        "ti_fit_rmsd_kj": ms_res.fit_rmsd,
        "simplex_grid": simplex_grid.tolist(),
        "ti_mean_dvdl": ms_res.mean_dvdl.tolist(),
        "ibr_history": ibr_history,
        "coefficients_per_state": coeffs_per_state,
        "elapsed_s": elapsed,
    }


def validate_model_compound(
    res_name: str,
    lib: ParameterLibrary,
    platform: openmm.Platform,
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
    cap: str,
    barrier_kj: float = 5.0,
) -> Dict[str, Any]:
    """Validate calibrated model compound pKa recovery with barrier=5.0 kJ/mol titration."""
    t0 = time.perf_counter()
    res_type = lib.resolve_residue_type(res_name)
    is_his = res_type.is_multisite

    if is_his:
        pka_hsd = float(res_type.states[1].reference_pka)
        pka_hse = float(res_type.states[2].reference_pka)
        ref_pka_macro = -math.log10(10.0 ** (-pka_hsd) + 10.0 ** (-pka_hse))
        ph_values = [round(ref_pka_macro + d, 2) for d in (-1.0, 0.0, 1.0)]
    else:
        ref_pka_macro = float(res_type.states[0].reference_pka)
        ph_values = [round(ref_pka_macro + d, 2) for d in (-1.0, 0.0, 1.0)]

    eff_barrier = barrier_kj / 2.0 if is_his else barrier_kj
    print(
        f"\n=== Validating {res_type.name} (ref_pKa={ref_pka_macro:.2f}, pH={ph_values}, barrier={eff_barrier} kJ/mol) ===",
        flush=True,
    )

    mod, system, nb = build_capped_amino_acid(
        res_type.name,
        cap=cap,
        box_nm=box_nm,
        nonbonded_cutoff_nm=cutoff_nm,
        switch_distance_nm=switch_nm,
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
    solute_res = next(mod.topology.residues())
    builder.register_site_from_residue(mod.topology, solute_res, type_name=res_type.name, barrier=eff_barrier)
    builder.lower_carboxyl_dihedral_barriers(system, mod.topology, target_barrier_kj=carboxyl_barrier_kj)
    builder.add_buffer_particles(
        mod, mod.positions, system, nb, n_buffers=n_buffers, use_buslaev_water_lj=True
    )
    cph, sites = builder.build_constant_ph_force(system, mod.topology, nb, coulomb14_scale=1.0)
    lam_buf_at_zero = float(sites[1].initial_lambdas[0])
    buf = lib.buffer
    if is_his:
        # HIS: HSP (+1) -> HSD/HSE (0); neutral midpoint (1/3, 1/3, 1/3) has net charge +1/3
        his_mid_q_delta = (1.0 / 3.0) - 1.0  # -2/3 relative to state0 (HSP=+1)
        mid_lams = [
            1.0 / 3.0,
            1.0 / 3.0,
            1.0 / 3.0,
            lam_buf_at_zero - his_mid_q_delta / (float(n_buffers) * buf.delta_q),
        ]
    else:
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
    deprot_errs: List[float] = []
    per_ph: Dict[str, Any] = {}

    for ph in ph_values:
        cph_sim.set_pH(ph)
        # Reset lambda to charge-neutral midpoint & redraw velocities so slow basin memory
        # from the previous pH window does not bias the next pH point.
        cph.setLambdas(cph_sim.context, mid_lams)
        cph.setLambdaVelocities(cph_sim.context, [0.0] * len(mid_lams))
        cph_sim.context.setVelocitiesToTemperature(float(temperature) * unit.kelvin)
        traj = _collect_free_lambda_samples(
            cph_sim,
            equil_steps=val_equil_steps,
            prod_steps=val_prod_steps,
            sample_interval=sample_interval,
        )
        if is_his:
            pops = compute_multisite_populations(traj[:, :3], low_cutoff=0.2, high_cutoff=0.8)
            s_deprot = float(1.0 - pops.populations[0])
            s_err = float(pops.stderrs[0])
            deprot_fracs.append(s_deprot)
            deprot_errs.append(max(s_err, 0.01))
            per_ph[f"{ph:.2f}"] = {
                "state_fractions": [float(x) for x in pops.populations],
                "state_stderrs": [float(x) for x in pops.stderrs],
                "deprot_fraction": s_deprot,
            }
            print(
                f"  [{res_type.name}] pH={ph:.2f}: HSP={pops.populations[0]:.3f}, "
                f"HSD={pops.populations[1]:.3f}, HSE={pops.populations[2]:.3f} "
                f"(S_deprot={s_deprot:.3f})",
                flush=True,
            )
        else:
            pres = compute_protonation_fraction(traj[:, 0], low_cutoff=0.2, high_cutoff=0.8)
            deprot_fracs.append(float(pres.deprot_fraction))
            deprot_errs.append(max(float(pres.deprot_stderr), 0.01))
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

    fit = fit_titration_curve(ph_values, deprot_fracs, stderrs=None, fix_hill_n=True)
    pka_err = float(fit.pka - ref_pka_macro)
    elapsed = time.perf_counter() - t0
    print(
        f"  [{res_type.name}] Fitted pKa = {fit.pka:.3f} +/- {fit.pka_stderr:.3f} "
        f"(ref={ref_pka_macro:.3f}, err={pka_err:+.3f} pH units) in {elapsed:.1f}s",
        flush=True,
    )
    return {
        "ref_pka": ref_pka_macro,
        "fitted_pka": float(fit.pka),
        "fitted_pka_stderr": float(fit.pka_stderr),
        "pka_error": pka_err,
        "r_squared": float(fit.r_squared),
        "per_ph": per_ph,
        "elapsed_s": elapsed,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate CHARMM36m + TIP3P CpHMD model compounds.")
    parser.add_argument("--platform", type=str, default="auto", help="OpenMM platform (auto, Metal, CUDA, CPU).")
    parser.add_argument(
        "--residues",
        nargs="+",
        default=["BUF", "ASP", "GLU", "LYS", "TYR", "CYS", "HIS"],
        help="Residues to calibrate (subset of BUF ASP GLU LYS TYR CYS HIS).",
    )
    parser.add_argument("--cap", type=str, default="CT3", choices=["CT3", "CT2"], help="C-terminal cap (default CT3).")
    parser.add_argument("--box-nm", type=float, default=3.0, help="Cubic water box size in nm (default 3.0).")
    parser.add_argument("--cutoff-nm", type=float, default=1.2, help="PME/LJ cutoff in nm (default 1.2).")
    parser.add_argument("--switch-nm", type=float, default=1.0, help="LJ switching distance in nm (default 1.0).")
    parser.add_argument("--temperature", type=float, default=300.0, help="Temperature in K (default 300).")
    parser.add_argument("--dt-ps", type=float, default=0.002, help="Timestep in ps (default 0.002).")
    parser.add_argument("--n-buffers", type=int, default=4, help="Collective BUF count (default 4).")
    parser.add_argument("--no-barostat", action="store_true", help="Disable MonteCarloBarostat (run NVT).")
    parser.add_argument("--npt-equil-steps", type=int, default=10000, help="Initial NPT equilibration steps (default 10000 = 20 ps).")
    parser.add_argument("--ti-equil-steps", type=int, default=3000, help="TI equilibration steps per window (default 3000 = 6 ps).")
    parser.add_argument("--ti-prod-steps", type=int, default=15000, help="TI production steps per window (default 15000 = 30 ps).")
    parser.add_argument("--ibr-rounds", type=int, default=3, help="Number of IBR refinement rounds (default 3).")
    parser.add_argument("--ibr-equil-steps", type=int, default=5000, help="IBR equilibration steps per round (default 5000 = 10 ps).")
    parser.add_argument("--ibr-prod-steps", type=int, default=120000, help="IBR production steps per round (default 120000 = 240 ps).")
    parser.add_argument("--val-equil-steps", type=int, default=5000, help="Validation equilibration steps per pH (default 5000 = 10 ps).")
    parser.add_argument("--val-prod-steps", type=int, default=150000, help="Validation production steps per pH (default 150000 = 300 ps).")
    parser.add_argument("--sample-interval", type=int, default=100, help="Steps between lambda/dvdl samples (default 100 = 0.2 ps).")
    parser.add_argument("--degree-buf", type=int, default=4, help="1D polynomial degree for BUF (default 4).")
    parser.add_argument("--degree-1d", type=int, default=5, help="1D TI polynomial degree for 2-state residues (default 5).")
    parser.add_argument("--ibr-degree", type=int, default=3, help="1D IBR residual polynomial degree (default 3 to prevent overfitting).")
    parser.add_argument("--degree-his", type=int, default=3, help="2D TI polynomial max_degree for HIS (default 3).")
    parser.add_argument("--ibr-degree-his", type=int, default=2, help="2D IBR residual polynomial degree for HIS (default 2 to prevent corner overfitting).")
    parser.add_argument("--his-simplex-step", type=float, default=0.2, help="Simplex step for HIS TI (default 0.2 -> 21 windows).")
    parser.add_argument("--carboxyl-barrier-kj", type=float, default=2.0, help="Per-torsion lowered carboxyl C-O-H barrier (default 2.0 kJ/mol -> 8 kJ/mol total across 2 in-phase torsions).")
    parser.add_argument("--skip-validation", action="store_true", help="Skip pKa validation runs.")
    parser.add_argument("--validate-only", action="store_true", help="Skip calibration and only validate --input-lib.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip residues already recorded in --report-json (calibration and/or validation).",
    )
    parser.add_argument("--input-lib", type=Path, default=None, help="Existing parameter library JSON to resume/update.")
    parser.add_argument(
        "--output-lib",
        type=Path,
        default=Path("omm_cph/data/charmm36m_tip3p_calibrated.json"),
        help="Output calibrated ParameterLibrary JSON path.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=Path("benchmarks/calibration_charmm36m_report.json"),
        help="Output JSON diagnostics & validation report.",
    )
    args = parser.parse_args(argv)

    platform = _select_platform(args.platform)
    print(f"Using OpenMM platform: {platform.getName()}", flush=True)

    if args.input_lib is not None and args.input_lib.exists():
        lib = load_parameter_library(args.input_lib)
    else:
        lib = default_charmm36m_library()

    lib.metadata.update({
        "forcefield": ["charmm36.xml", "charmm36/water.xml"],
        "water_model": "tip3p",
        "cap": args.cap,
        "box_nm": args.box_nm,
        "nonbonded_cutoff_nm": args.cutoff_nm,
        "switch_distance_nm": args.switch_nm,
        "ewald_error_tolerance": 5e-4,
        "temperature_k": args.temperature,
        "dt_ps": args.dt_ps,
        "n_buffers": args.n_buffers,
        "carboxyl_barrier_kj": args.carboxyl_barrier_kj,
        "platform": platform.getName(),
    })

    report: Dict[str, Any] = {}
    if args.report_json.exists():
        try:
            report = json.loads(args.report_json.read_text(encoding="utf-8"))
        except Exception:
            report = {}
    report.setdefault("calibration", {})
    report.setdefault("validation", {})
    report["settings"] = dict(lib.metadata)

    targets = [r.strip().upper() for r in args.residues]
    use_barostat = not args.no_barostat

    if not args.validate_only:
        if "BUF" in targets:
            if args.resume and "BUF" in report["calibration"]:
                print("Skipping BUF calibration (--resume: already in report).", flush=True)
            else:
                report["calibration"]["BUF"] = calibrate_buffer(
                    lib=lib,
                    platform=platform,
                    box_nm=args.box_nm,
                    cutoff_nm=args.cutoff_nm,
                    switch_nm=args.switch_nm,
                    temperature=args.temperature,
                    dt_ps=args.dt_ps,
                    ti_equil_steps=args.ti_equil_steps,
                    ti_prod_steps=args.ti_prod_steps,
                    sample_interval=args.sample_interval,
                    degree=args.degree_buf,
                    use_barostat=use_barostat,
                    npt_equil_steps=args.npt_equil_steps,
                )
                save_parameter_library(lib, args.output_lib)
                args.report_json.parent.mkdir(parents=True, exist_ok=True)
                args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        for rname in targets:
            if rname == "BUF":
                continue
            if args.resume and rname in report["calibration"]:
                print(f"Skipping {rname} calibration (--resume: already in report).", flush=True)
                continue
            if rname == "HIS":
                report["calibration"]["HIS"] = calibrate_his_multisite(
                    lib=lib,
                    platform=platform,
                    box_nm=args.box_nm,
                    cutoff_nm=args.cutoff_nm,
                    switch_nm=args.switch_nm,
                    temperature=args.temperature,
                    dt_ps=args.dt_ps,
                    n_buffers=args.n_buffers,
                    ti_equil_steps=args.ti_equil_steps,
                    ti_prod_steps=args.ti_prod_steps,
                    ibr_rounds=args.ibr_rounds,
                    ibr_equil_steps=args.ibr_equil_steps,
                    ibr_prod_steps=args.ibr_prod_steps,
                    sample_interval=args.sample_interval,
                    max_degree=args.degree_his,
                    ibr_degree=args.ibr_degree_his,
                    simplex_step=args.his_simplex_step,
                    use_barostat=use_barostat,
                    npt_equil_steps=args.npt_equil_steps,
                    cap=args.cap,
                )
            else:
                report["calibration"][rname] = calibrate_2state_residue(
                    res_name=rname,
                    lib=lib,
                    platform=platform,
                    box_nm=args.box_nm,
                    cutoff_nm=args.cutoff_nm,
                    switch_nm=args.switch_nm,
                    temperature=args.temperature,
                    dt_ps=args.dt_ps,
                    n_buffers=args.n_buffers,
                    ti_equil_steps=args.ti_equil_steps,
                    ti_prod_steps=args.ti_prod_steps,
                    ibr_rounds=args.ibr_rounds,
                    ibr_equil_steps=args.ibr_equil_steps,
                    ibr_prod_steps=args.ibr_prod_steps,
                    sample_interval=args.sample_interval,
                    degree=args.degree_1d,
                    ibr_degree=args.ibr_degree,
                    use_barostat=use_barostat,
                    npt_equil_steps=args.npt_equil_steps,
                    carboxyl_barrier_kj=args.carboxyl_barrier_kj,
                    cap=args.cap,
                )
            save_parameter_library(lib, args.output_lib)
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not args.skip_validation:
        for rname in targets:
            if rname == "BUF":
                continue
            if args.resume and rname in report["validation"]:
                print(f"Skipping {rname} validation (--resume: already in report).", flush=True)
                continue
            report["validation"][rname] = validate_model_compound(
                res_name=rname,
                lib=lib,
                platform=platform,
                box_nm=args.box_nm,
                cutoff_nm=args.cutoff_nm,
                switch_nm=args.switch_nm,
                temperature=args.temperature,
                dt_ps=args.dt_ps,
                n_buffers=args.n_buffers,
                val_equil_steps=args.val_equil_steps,
                val_prod_steps=args.val_prod_steps,
                sample_interval=args.sample_interval,
                use_barostat=use_barostat,
                npt_equil_steps=args.npt_equil_steps,
                carboxyl_barrier_kj=args.carboxyl_barrier_kj,
                cap=args.cap,
            )
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    save_parameter_library(lib, args.output_lib)
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved calibrated library to {args.output_lib} and report to {args.report_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
