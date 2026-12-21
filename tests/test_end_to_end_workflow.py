"""End-to-end integration tests for the ``omm_cph`` workflow and OpenMM ``ConstantPHForce``.

Parameterized over ``OMM_CPH_PLATFORMS`` (default: ``"Reference"``), e.g.:

    OMM_CPH_PLATFORMS=Reference,CPU,CUDA pytest -v tests/test_end_to_end_workflow.py
"""

from __future__ import annotations

import csv
import math
import os
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
import pytest

from omm_cph import (
    BufferSpec,
    ConstantPHBuilder,
    ConstantPHSimulation,
    LambdaReporter,
    PHReplicaExchange,
    ParameterLibrary,
    TitratableResidueType,
    TitratableStateSpec,
    compute_protonation_fraction,
    default_charmm36m_library,
    evaluate_1d_dvdl,
    fit_titration_curve,
    inverse_boltzmann_refinement_1d,
    run_ti_calibration_1d,
)


def get_test_platforms() -> List[str]:
    """Return list of OpenMM platform names configured via OMM_CPH_PLATFORMS."""
    raw = os.environ.get("OMM_CPH_PLATFORMS", "Reference")
    return [p.strip() for p in raw.split(",") if p.strip()]


PLATFORMS = get_test_platforms()


def _is_single_precision(platform_name: str) -> bool:
    return platform_name in ("CPU", "OpenCL", "Metal", "CUDA", "HIP")


def _make_platform(platform_name: str) -> openmm.Platform:
    return openmm.Platform.getPlatformByName(platform_name)


def _unwrap_float_list(val) -> np.ndarray:
    """Convert an OpenMM Quantity sequence or plain sequence to float64 array."""
    if unit.is_quantity(val):
        val = val.value_in_unit(val.unit)
    return np.asarray([float(x.value_in_unit(x.unit) if unit.is_quantity(x) else x) for x in val], dtype=np.float64)


def _compute_total_charge_from_lambdas(
    cph: openmm.ConstantPHForce,
    nonbonded: openmm.NonbondedForce,
    lambdas: np.ndarray,
) -> float:
    """Compute exact total system charge Q_tot(lambda) across fixed + titratable + buffer atoms."""
    tit_particles = set()
    q_tit_total = 0.0
    coord_offset = 0
    for site_idx in range(cph.getNumSites()):
        gtype, atoms, _, _, _, is_buf, buf_mult = cph.getSiteParameters(site_idx)
        _, n_states, q0_raw = cph.getGroupTypeParameters(gtype)
        q0 = _unwrap_float_list(q0_raw)
        site_lams = lambdas[coord_offset : coord_offset + n_states]
        coord_offset += n_states

        if is_buf:
            qs_raw, _, _ = cph.getGroupTypeStateParameters(gtype, 0)
            q_s = float(_unwrap_float_list(qs_raw)[0])
            q_0 = float(q0[0])
            q_particle = (1.0 - site_lams[0]) * q_0 + site_lams[0] * q_s
            q_tit_total += len(atoms) * q_particle
        elif n_states == 1:
            qs_raw, _, _ = cph.getGroupTypeStateParameters(gtype, 0)
            qs = _unwrap_float_list(qs_raw)
            q_site = (1.0 - site_lams[0]) * q0 + site_lams[0] * qs
            q_tit_total += float(np.sum(q_site))
        else:
            q_site = np.zeros_like(q0)
            for k in range(n_states):
                qs_raw, _, _ = cph.getGroupTypeStateParameters(gtype, k)
                qs = _unwrap_float_list(qs_raw)
                q_site += (1.0 - site_lams[k]) * q0 + site_lams[k] * qs
            q_tit_total += float(np.sum(q_site))

        for a in atoms:
            tit_particles.add(int(a))

    q_fixed = 0.0
    for pidx in range(nonbonded.getNumParticles()):
        if pidx not in tit_particles:
            q_raw, _, _ = nonbonded.getParticleParameters(pidx)
            q_fixed += float(q_raw.value_in_unit(unit.elementary_charge))

    return q_fixed + q_tit_total


def _build_capped_asp_glu_his_solvated(
    box_nm: float = 2.3,
) -> Tuple[app.Modeller, openmm.System, openmm.NonbondedForce]:
    """Build a solvated CHARMM36m capped ASP(ASPP)-GLU(GLUP)-HSP tripeptide in TIP3P water."""
    ff = app.ForceField("charmm36.xml", "charmm36/water.xml")
    top = app.Topology()
    chain = top.addChain("A")

    def elem(name: str) -> app.Element:
        return app.Element.getBySymbol(name[0])

    # Residue 1: ACE-patched + ASPP-protonated ASP (contains HD2 dummy hydrogen)
    r1 = top.addResidue("ASP", chain)
    r1_atoms = {
        n: top.addAtom(n, elem(n), r1)
        for n in [
            "CAY", "HY1", "HY2", "HY3", "CY", "OY",
            "N", "HN", "CA", "HA", "CB", "HB1", "HB2",
            "CG", "OD1", "OD2", "HD2", "C", "O",
        ]
    }
    for a, b in [
        ("CAY", "HY1"), ("CAY", "HY2"), ("CAY", "HY3"), ("CAY", "CY"),
        ("CY", "OY"), ("CY", "N"), ("N", "HN"), ("N", "CA"), ("CA", "HA"),
        ("CA", "CB"), ("CB", "HB1"), ("CB", "HB2"), ("CB", "CG"),
        ("CG", "OD1"), ("CG", "OD2"), ("OD2", "HD2"), ("CA", "C"), ("C", "O"),
    ]:
        top.addBond(r1_atoms[a], r1_atoms[b])

    # Residue 2: GLUP-protonated GLU (contains HE2 dummy hydrogen)
    r2 = top.addResidue("GLU", chain)
    r2_atoms = {
        n: top.addAtom(n, elem(n), r2)
        for n in [
            "N", "HN", "CA", "HA", "CB", "HB1", "HB2",
            "CG", "HG1", "HG2", "CD", "OE1", "OE2", "HE2", "C", "O",
        ]
    }
    top.addBond(r1_atoms["C"], r2_atoms["N"])
    for a, b in [
        ("N", "HN"), ("N", "CA"), ("CA", "HA"), ("CA", "CB"),
        ("CB", "HB1"), ("CB", "HB2"), ("CB", "CG"), ("CG", "HG1"), ("CG", "HG2"),
        ("CG", "CD"), ("CD", "OE1"), ("CD", "OE2"), ("OE2", "HE2"),
        ("CA", "C"), ("C", "O"),
    ]:
        top.addBond(r2_atoms[a], r2_atoms[b])

    # Residue 3: HSP (doubly protonated HIS, 3-state multisite) + CT3 cap
    r3 = top.addResidue("HSP", chain)
    r3_atoms = {
        n: top.addAtom(n, elem(n), r3)
        for n in [
            "N", "HN", "CA", "HA", "CB", "HB1", "HB2",
            "CG", "ND1", "HD1", "CE1", "HE1", "NE2", "HE2", "CD2", "HD2",
            "C", "O", "NT", "HNT", "CAT", "HT1", "HT2", "HT3",
        ]
    }
    top.addBond(r2_atoms["C"], r3_atoms["N"])
    for a, b in [
        ("N", "HN"), ("N", "CA"), ("CA", "HA"), ("CA", "CB"),
        ("CB", "HB1"), ("CB", "HB2"), ("CB", "CG"),
        ("CG", "ND1"), ("ND1", "HD1"), ("ND1", "CE1"), ("CE1", "HE1"),
        ("CE1", "NE2"), ("NE2", "HE2"), ("NE2", "CD2"), ("CD2", "HD2"),
        ("CD2", "CG"), ("CA", "C"), ("C", "O"), ("C", "NT"),
        ("NT", "HNT"), ("NT", "CAT"), ("CAT", "HT1"), ("CAT", "HT2"), ("CAT", "HT3"),
    ]:
        top.addBond(r3_atoms[a], r3_atoms[b])

    # Build deterministic bonded 3D coordinates and relax peptide geometry in vacuum
    adj: Dict[int, List[int]] = {}
    for bond in top.bonds():
        adj.setdefault(bond[0].index, []).append(bond[1].index)
        adj.setdefault(bond[1].index, []).append(bond[0].index)

    coords = np.zeros((top.getNumAtoms(), 3), dtype=np.float64)
    coords[0] = np.array([0.5 * box_nm, 0.5 * box_nm, 0.5 * box_nm])
    placed = {0}
    queue = deque([0])
    rng = np.random.default_rng(1234)
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if v not in placed:
                placed.add(v)
                vec = rng.normal(size=3)
                vec /= np.linalg.norm(vec)
                coords[v] = coords[u] + 0.14 * vec
                queue.append(v)

    vac_pos = [openmm.Vec3(float(c[0]), float(c[1]), float(c[2])) for c in coords] * unit.nanometer
    sys_vac = ff.createSystem(top, nonbondedMethod=app.NoCutoff)
    sim_vac = app.Simulation(
        top,
        sys_vac,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    sim_vac.context.setPositions(vac_pos)
    sim_vac.minimizeEnergy(maxIterations=200)
    relaxed_pos = sim_vac.context.getState(getPositions=True).getPositions()

    modeller = app.Modeller(top, relaxed_pos)
    modeller.addSolvent(
        ff,
        model="tip3p",
        boxSize=openmm.Vec3(box_nm, box_nm, box_nm) * unit.nanometer,
        neutralize=False,
    )
    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=0.8 * unit.nanometer,
        constraints=app.HBonds,
    )
    nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    return modeller, system, nb


def _build_solvated_model_compound(
    box_nm: float = 2.0,
) -> Tuple[app.Modeller, openmm.System, openmm.NonbondedForce, ParameterLibrary]:
    """Build a small 3-atom titratable model compound (Delta Q: +0.5 -> -0.5 e) in TIP3P water."""
    ff = app.ForceField("amber14/tip3p.xml")
    top = app.Topology()
    chain = top.addChain("A")
    res = top.addResidue("MOD", chain)
    a0 = top.addAtom("C1", app.Element.getBySymbol("C"), res)
    a1 = top.addAtom("O1", app.Element.getBySymbol("O"), res)
    a2 = top.addAtom("H1", app.Element.getBySymbol("H"), res)
    top.addBond(a0, a1)
    top.addBond(a1, a2)

    center = 0.5 * box_nm
    ang = math.radians(110.0)
    pos = [
        openmm.Vec3(center - 0.125, center, center),
        openmm.Vec3(center, center, center),
        openmm.Vec3(center + 0.10 * math.cos(math.pi - ang), center + 0.10 * math.sin(math.pi - ang), center),
    ] * unit.nanometer

    modeller = app.Modeller(top, pos)
    water_modeller = app.Modeller(app.Topology(), [] * unit.nanometer)
    water_modeller.addSolvent(
        ff,
        model="tip3p",
        boxSize=openmm.Vec3(box_nm, box_nm, box_nm) * unit.nanometer,
        neutralize=False,
    )
    solute_xyz = np.array([[p[0], p[1], p[2]] for p in pos.value_in_unit(unit.nanometer)])
    w_pos_nm = np.asarray([[p[0], p[1], p[2]] for p in water_modeller.positions.value_in_unit(unit.nanometer)])
    to_delete = []
    for r in water_modeller.topology.residues():
        o_idx = next(a.index for a in r.atoms() if a.element.symbol == "O")
        diff = w_pos_nm[o_idx][None, :] - solute_xyz
        diff -= np.round(diff / box_nm) * box_nm
        if float(np.min(np.linalg.norm(diff, axis=1))) < 0.32:
            to_delete.append(r)
    if to_delete:
        water_modeller.delete(to_delete)
    modeller.add(water_modeller.topology, water_modeller.positions)
    modeller.topology.setPeriodicBoxVectors(water_modeller.topology.getPeriodicBoxVectors())

    # Create system for water via ForceField, then combine with MOD
    water_sys = ff.createSystem(
        water_modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=0.8 * unit.nanometer,
        constraints=app.HBonds,
    )
    water_nb = next(f for f in water_sys.getForces() if isinstance(f, openmm.NonbondedForce))

    # Assemble combined System with MOD (particles 0, 1, 2) + TIP3P waters (particles 3..)
    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(*modeller.topology.getPeriodicBoxVectors())
    system.addParticle(12.011)
    system.addParticle(15.999)
    system.addParticle(1.008)
    for i in range(water_sys.getNumParticles()):
        system.addParticle(water_sys.getParticleMass(i))

    # Constraints for water + MOD O1-H1
    system.addConstraint(1, 2, 0.10)
    for c_idx in range(water_sys.getNumConstraints()):
        p1, p2, dist = water_sys.getConstraintParameters(c_idx)
        system.addConstraint(p1 + 3, p2 + 3, dist)

    bonds = openmm.HarmonicBondForce()
    bonds.addBond(0, 1, 0.125, 250000.0)
    system.addForce(bonds)

    angles = openmm.HarmonicAngleForce()
    angles.addAngle(0, 1, 2, 1.92, 400.0)
    system.addForce(angles)

    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb.setCutoffDistance(0.8 * unit.nanometer)
    nb.addParticle(0.25, 0.34, 0.35)
    nb.addParticle(0.25, 0.30, 0.50)
    nb.addParticle(0.00, 0.15, 0.05)
    nb.addException(0, 1, 0.0, 0.1, 0.0)
    nb.addException(1, 2, 0.0, 0.1, 0.0)
    nb.addException(0, 2, 0.0, 0.1, 0.0)

    for i in range(water_nb.getNumParticles()):
        q, sig, eps = water_nb.getParticleParameters(i)
        nb.addParticle(q, sig, eps)
    for e_idx in range(water_nb.getNumExceptions()):
        p1, p2, qp, sig, eps = water_nb.getExceptionParameters(e_idx)
        nb.addException(p1 + 3, p2 + 3, qp, sig, eps)
    system.addForce(nb)

    # Custom model-compound library: Delta Q = +0.5 -> -0.5 e (neutralized across [0,1] by 1 BUF)
    mod_type = TitratableResidueType(
        name="MOD",
        atom_names=["C1", "O1", "H1"],
        state0_charges={"C1": 0.25, "O1": 0.25, "H1": 0.00},
        states=[
            TitratableStateSpec(
                name="MOD_deprot",
                charges={"C1": -0.25, "O1": -0.25, "H1": 0.00},
                reference_pka=4.5,
                dvdl_coefficients=[0.0],
            )
        ],
        residue_names=["MOD"],
        default_barrier=5.0,
        calibrated=False,
    )
    lib = ParameterLibrary(residues={"MOD": mod_type}, buffer=BufferSpec(), forcefield_name="MOD_TIP3P")
    return modeller, system, nb, lib


# ---------------------------------------------------------------------------
# (a) Explicit-solvent ASP + GLU + 3-state HIS + BUF + 1-4 exceptions + Reporter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("platform_name", PLATFORMS)
def test_builder_explicit_solvent_titratable_and_buffer(platform_name: str, tmp_path: Path):
    """Build explicit-water ASP+GLU+HIS(3-state)+BUF PME system and verify Q_tot==0 + CSV reporter."""
    modeller, system, nb = _build_capped_asp_glu_his_solvated(box_nm=2.3)

    builder = ConstantPHBuilder(
        library=default_charmm36m_library(),
        pH=5.0,
        temperature=300.0,
        lambda_mass=5.0,
        thermostat_tau=1.0,
        use_charge_constraints=True,
        use_multisite_constraints=True,
        random_seed=2025,
    )

    for res in modeller.topology.residues():
        if res.name in ("ASP", "GLU", "HSP"):
            builder.register_site_from_residue(modeller.topology, res)

    assert len(builder.sites) == 3
    assert builder.recommended_buffer_count(nonbonded_force=nb) >= 5

    buf_indices, _ = builder.add_buffer_particles(
        modeller,
        modeller.positions,
        system,
        nb,
        n_buffers=6,
        min_solute_distance_nm=0.45,
    )
    assert len(buf_indices) == 6

    n_modified = builder.lower_carboxyl_dihedral_barriers(system, modeller.topology)
    assert n_modified > 0

    cph, site_metas = builder.build_constant_ph_force(
        system, modeller.topology, nb, coulomb14_scale=1.0
    )
    assert cph.getNumSites() == 4  # ASP, GLU, HIS, BUF
    assert cph.getNumLambdaCoordinates() == 6  # 1 + 1 + 3 + 1
    assert cph.getNumScaled14Exceptions() > 0
    assert len(site_metas) == 4

    # Verify initial Q_tot == 0 in NonbondedForce and ConstantPHForce
    q_nb_init = sum(
        nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
        for i in range(nb.getNumParticles())
    )
    assert q_nb_init == pytest.approx(0.0, abs=1e-6)

    integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
    integrator.setRandomNumberSeed(2025)
    cph_sim = ConstantPHSimulation(
        modeller.topology,
        system,
        integrator,
        cph,
        platform=_make_platform(platform_name),
        positions=modeller.positions,
        multisite_ph_tracking_states=builder.ph_tracking_states,
    )
    cph_sim.minimize(maxIterations=20)
    cph_sim.context.setVelocitiesToTemperature(300.0, 2025)

    csv_path = tmp_path / "lambda_traj.csv"
    reporter = LambdaReporter(
        csv_path,
        reportInterval=10,
        cph_force=cph,
        report_dvdl=True,
        report_energies=True,
    )
    cph_sim.reporters.append(reporter)

    tol_q = 1e-9 if not _is_single_precision(platform_name) else 1e-4
    tol_simplex = 1e-10 if not _is_single_precision(platform_name) else 1e-5

    # Step 50 MD steps while verifying Q_tot == 0 and HIS simplex == 1 at every step
    for step_idx in range(50):
        cph_sim.run_production(1)
        lams = cph_sim.get_lambdas()
        assert lams.shape == (6,)
        assert np.all(np.isfinite(lams))
        assert np.all((lams > -0.15) & (lams < 1.15)), f"Out-of-bounds lambda at step {step_idx}: {lams}"

        # HIS multisite coordinates are indices 2, 3, 4
        assert abs(float(np.sum(lams[2:5])) - 1.0) < tol_simplex

        q_tot = _compute_total_charge_from_lambdas(cph, nb, lams)
        assert abs(q_tot) < tol_q, f"Q_tot={q_tot} != 0 at step {step_idx}"

    reporter.close()
    assert csv_path.exists()

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 5
    expected_cols = (
        ["step", "time_ps"]
        + [f"lambda_{i}" for i in range(6)]
        + [f"dvdl_{i}" for i in range(6)]
        + ["energy_mm", "energy_ph", "energy_dwp"]
    )
    assert list(rows[0].keys()) == expected_cols
    assert [int(r["step"]) for r in rows] == [10, 20, 30, 40, 50]
    for r in rows:
        for col in expected_cols[1:]:
            assert np.isfinite(float(r[col]))


# ---------------------------------------------------------------------------
# (b) End-to-End TI Calibration, Flatness Verification, and IB Refinement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("platform_name", PLATFORMS)
def test_end_to_end_ti_calibration_and_flatness(platform_name: str):
    """Run 1D TI calibration in PME water + 1 BUF, verify calibrated dvdl flatness, and run IB refinement."""
    modeller, system, nb, lib = _build_solvated_model_compound(box_nm=2.0)

    builder = ConstantPHBuilder(
        library=lib,
        pH=4.5,
        temperature=300.0,
        lambda_mass=5.0,
        thermostat_tau=0.2,
        use_charge_constraints=True,
        use_multisite_constraints=False,
        calibration_mode=True,
        random_seed=42,
    )
    mod_res = next(r for r in modeller.topology.residues() if r.name == "MOD")
    builder.register_site_from_residue(modeller.topology, mod_res, barrier=0.0)

    buf_indices, _ = builder.add_buffer_particles(
        modeller,
        modeller.positions,
        system,
        nb,
        n_buffers=1,
        min_solute_distance_nm=0.4,
    )
    assert len(buf_indices) == 1

    cph, _ = builder.build_constant_ph_force(system, modeller.topology, nb, coulomb14_scale=1.0)

    integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
    integrator.setRandomNumberSeed(42)
    cph_sim = ConstantPHSimulation(
        modeller.topology,
        system,
        integrator,
        cph,
        platform=_make_platform(platform_name),
        positions=modeller.positions,
    )
    cph_sim.minimize(maxIterations=100)
    cph_sim.context.setVelocitiesToTemperature(300.0, 42)

    # Reuse the pre-equilibrated Context across TI windows, keeping Q_tot == 0 via BUF lambda
    def create_ctx_fn(lam: float):
        cph.setLambdas(cph_sim.context, [float(lam), float(lam)])
        return cph_sim.simulation

    lam_grid = np.linspace(-0.1, 1.1, 7)
    cal_res = run_ti_calibration_1d(
        create_context_fn=create_ctx_fn,
        cph_force=cph,
        lambda_grid=lam_grid,
        equilibration_steps=10,
        production_steps=40,
        sample_interval=10,
        degree=4,
        n_blocks=2,
        site_index=0,
    )

    assert len(cal_res.coefficients) == 5
    assert np.all(np.isfinite(cal_res.coefficients))
    dvdl_span = float(np.ptp(cal_res.mean_dvdl))
    assert dvdl_span > 100.0
    assert cal_res.fit_rmsd < 35.0
    assert cal_res.fit_rmsd / dvdl_span < 0.06

    # Residual <dV_elec/dlam> + dV_MM/dlam on the fitted grid should be small relative to span
    residual_dvdl = cal_res.mean_dvdl + evaluate_1d_dvdl(lam_grid, cal_res.coefficients)
    assert float(np.sqrt(np.mean(residual_dvdl ** 2))) == pytest.approx(cal_res.fit_rmsd, abs=1e-6)
    assert float(np.max(np.abs(residual_dvdl))) < 50.0

    # Install calibrated coefficients, set pH == pKa_ref (4.5), barrier=0, verify Context dvdl_total
    cph.setGroupTypeStateParameters(
        0, 0, lib.residues["MOD"].ordered_state_charges(0), 4.5, cal_res.coefficients
    )
    cph.setSiteBarrier(0, 0.0)
    cph.setPH(4.5)
    cph.setCalibrationMode(False)
    cph.updateParametersInContext(cph_sim.context)

    # Check mean dvdl_total at lambda=0.5 over short frozen-position samples is centered near zero
    cph_sim.set_lambdas([0.5, 0.5])
    cph_sim.context.getState(getForces=True)
    _, dvdl_mm, dvdl_ph, dvdl_dwp = cph_sim.get_dvdl_components()
    assert abs(float(dvdl_ph[0])) < 1e-5
    assert abs(float(dvdl_dwp[0])) < 1e-4
    assert float(dvdl_mm[0]) == pytest.approx(float(evaluate_1d_dvdl(np.array([0.5]), cal_res.coefficients)[0]), rel=1e-5, abs=1e-4)

    # Short free-lambda run + Inverse-Boltzmann refinement check
    cph_sim.set_lambdas([0.5, 0.5])
    cph_sim.set_lambda_velocities([0.0, 0.0])
    lam_samples = []
    for _ in range(250):
        cph_sim.run_production(1)
        lam_samples.append(float(cph_sim.get_lambdas()[0]))

    lo = float(min(lam_samples)) - 1e-4
    hi = float(max(lam_samples)) + 1e-4
    updated_coeffs, flatness_err = inverse_boltzmann_refinement_1d(
        lambda_samples=lam_samples,
        temperature=300.0,
        current_coeffs=cal_res.coefficients,
        degree=3,
        n_bins=8,
        damping=0.5,
        lambda_range=(lo, hi),
        min_counts=1,
    )
    assert len(updated_coeffs) == 5
    assert np.all(np.isfinite(updated_coeffs))
    assert np.isfinite(flatness_err) and flatness_err >= 0.0


# ---------------------------------------------------------------------------
# (c) Checkpoint Save and Restore Exact Lambda State
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("platform_name", PLATFORMS)
def test_checkpoint_save_and_restore_preserves_lambda_state(platform_name: str, tmp_path: Path):
    """Verify save_checkpoint / load_checkpoint exactly restores positions, lambdas, and v_lambda."""
    modeller, system, nb, lib = _build_solvated_model_compound(box_nm=2.0)

    builder = ConstantPHBuilder(
        library=lib,
        pH=4.5,
        temperature=300.0,
        lambda_mass=5.0,
        thermostat_tau=0.5,
        use_charge_constraints=True,
        random_seed=99,
    )
    mod_res = next(r for r in modeller.topology.residues() if r.name == "MOD")
    builder.register_site_from_residue(modeller.topology, mod_res, initial_lambdas=[0.25], barrier=2.0)
    builder.add_buffer_particles(modeller, modeller.positions, system, nb, n_buffers=2, min_solute_distance_nm=0.4)
    cph, _ = builder.build_constant_ph_force(system, modeller.topology, nb)

    integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
    integrator.setRandomNumberSeed(99)
    cph_sim = ConstantPHSimulation(
        modeller.topology,
        system,
        integrator,
        cph,
        platform=_make_platform(platform_name),
        positions=modeller.positions,
    )
    cph_sim.minimize(maxIterations=100)
    cph_sim.context.setVelocitiesToTemperature(300.0, 99)
    cph_sim.run_production(25)

    pos_saved = cph_sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    lam_saved = cph_sim.get_lambdas()
    vlam_saved = cph_sim.get_lambda_velocities()
    step_saved = cph_sim.simulation.currentStep
    pH_saved = cph_sim.pH
    assert np.any(np.abs(vlam_saved) > 0.0)

    chk_path = tmp_path / "checkpoint.zip"
    cph_sim.save_checkpoint(chk_path)
    assert chk_path.exists()

    # Evolve further at a different pH so state diverges significantly
    cph_sim.set_pH(8.5)
    cph_sim.run_production(25)
    pos_diverged = cph_sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    lam_diverged = cph_sim.get_lambdas()
    assert not np.allclose(pos_diverged, pos_saved, atol=1e-4)
    assert not np.allclose(lam_diverged, lam_saved, atol=1e-4)

    # Restore and verify exact equality
    cph_sim.load_checkpoint(chk_path)
    pos_restored = cph_sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    lam_restored = cph_sim.get_lambdas()
    vlam_restored = cph_sim.get_lambda_velocities()

    tol = 1e-12 if not _is_single_precision(platform_name) else 1e-6
    np.testing.assert_allclose(pos_restored, pos_saved, rtol=0.0, atol=tol)
    np.testing.assert_allclose(lam_restored, lam_saved, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(vlam_restored, vlam_saved, rtol=0.0, atol=1e-12)
    assert cph_sim.simulation.currentStep == step_saved
    assert cph_sim.pH == pytest.approx(pH_saved)

    # Verify dynamics continue cleanly after restore
    cph_sim.run_production(10)
    assert np.all(np.isfinite(cph_sim.get_lambdas()))


# ---------------------------------------------------------------------------
# (d) pH Titration Series and Henderson-Hasselbalch pKa Recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("platform_name", PLATFORMS)
def test_ph_titration_series_and_pka_fit(platform_name: str, tmp_path: Path):
    """Run ConstantPHSimulation.run_ph_series([2.5, 4.5, 6.5]) on idealized site and recover pKa ~ 4.5."""
    system = openmm.System()
    system.addParticle(12.011)
    system.addParticle(12.011)

    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    nb.addParticle(0.0, 0.3, 0.0)
    nb.addParticle(0.0, 0.3, 0.0)
    system.addForce(nb)

    top = app.Topology()
    chain = top.addChain("A")
    res = top.addResidue("IDE", chain)
    top.addAtom("A1", app.Element.getBySymbol("C"), res)
    res2 = top.addResidue("DUM", chain)
    top.addAtom("D1", app.Element.getBySymbol("C"), res2)

    cph = openmm.ConstantPHForce()
    cph.setPH(2.5)
    cph.setTemperature(300.0)
    cph.setLambdaMass(2.0)
    cph.setThermostatTau(0.2)
    cph.setUseChargeConstraints(False)
    cph.setUseMultiStateConstraints(False)
    cph.setRandomNumberSeed(2026)

    gtype = cph.addGroupType("IDE", 1, [0.0])
    cph.setGroupTypeStateParameters(gtype, 0, [0.0], 4.5, [0.0])
    cph.addSite(gtype, [0], [0.5], barrier=1.0, chargeConstraintGroup=0)
    system.addForce(cph)

    integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
    integrator.setRandomNumberSeed(2026)
    positions = [openmm.Vec3(0.0, 0.0, 0.0), openmm.Vec3(1.0, 0.0, 0.0)] * unit.nanometer

    cph_sim = ConstantPHSimulation(
        top,
        system,
        integrator,
        cph,
        platform=_make_platform(platform_name),
        positions=positions,
    )
    cph_sim.context.setVelocitiesToTemperature(300.0, 2026)

    ph_values = [2.5, 4.5, 6.5]
    series = cph_sim.run_ph_series(
        ph_values,
        steps_per_ph=40000,
        equilibration_steps_per_ph=4000,
        report_interval=10,
        output_dir=tmp_path,
    )

    deprot_fracs = []
    stderrs = []
    for ph in ph_values:
        traj = series[ph][:, 0]
        res_prot = compute_protonation_fraction(traj, low_cutoff=0.2, high_cutoff=0.8, n_blocks=6)
        deprot_fracs.append(res_prot.deprot_fraction)
        stderrs.append(res_prot.deprot_stderr)

    s_low, s_mid, s_high = deprot_fracs
    assert s_low < 0.2, f"Expected S(pH=2.5) < 0.2, got {s_low:.4f}"
    assert 0.35 < s_mid < 0.65, f"Expected S(pH=4.5) ~ 0.5, got {s_mid:.4f}"
    assert s_high > 0.8, f"Expected S(pH=6.5) > 0.8, got {s_high:.4f}"
    assert s_low < s_mid < s_high

    fit = fit_titration_curve(ph_values, deprot_fracs, stderrs=stderrs, fix_hill_n=True)
    assert fit.pka == pytest.approx(4.5, abs=0.3)
    assert fit.r_squared > 0.95


@pytest.mark.parametrize("platform_name", PLATFORMS)
def test_ph_replica_exchange_end_to_end(platform_name: str, tmp_path: Path):
    """Run PHReplicaExchange across [3.5, 4.5, 5.5] on real OpenMM contexts and recover pKa ~ 4.5."""
    ph_values = [3.5, 4.5, 5.5]
    replicas: List[ConstantPHSimulation] = []

    for idx, ph in enumerate(ph_values):
        system = openmm.System()
        system.addParticle(12.011)
        system.addParticle(12.011)

        nb = openmm.NonbondedForce()
        nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
        nb.addParticle(0.0, 0.3, 0.0)
        nb.addParticle(0.0, 0.3, 0.0)
        system.addForce(nb)

        top = app.Topology()
        chain = top.addChain("A")
        res = top.addResidue("IDE", chain)
        top.addAtom("A1", app.Element.getBySymbol("C"), res)
        res2 = top.addResidue("DUM", chain)
        top.addAtom("D1", app.Element.getBySymbol("C"), res2)

        cph = openmm.ConstantPHForce()
        cph.setPH(ph)
        cph.setTemperature(300.0)
        cph.setLambdaMass(2.0)
        cph.setThermostatTau(0.2)
        cph.setUseChargeConstraints(False)
        cph.setUseMultiStateConstraints(False)
        cph.setRandomNumberSeed(3000 + idx)

        gtype = cph.addGroupType("IDE", 1, [0.0])
        cph.setGroupTypeStateParameters(gtype, 0, [0.0], 4.5, [0.0])
        cph.addSite(gtype, [0], [0.5], barrier=1.0, chargeConstraintGroup=0)
        system.addForce(cph)

        integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
        integrator.setRandomNumberSeed(3000 + idx)
        positions = [openmm.Vec3(0.0, 0.0, 0.0), openmm.Vec3(1.0, 0.0, 0.0)] * unit.nanometer

        sim = ConstantPHSimulation(
            top,
            system,
            integrator,
            cph,
            platform=_make_platform(platform_name),
            positions=positions,
        )
        sim.context.setVelocitiesToTemperature(300.0, 3000 + idx)
        replicas.append(sim)

    remd = PHReplicaExchange(replicas=replicas, pH_values=ph_values, temperature=300.0, seed=99)
    res = remd.run(n_cycles=400, steps_per_cycle=50, equilibration_cycles=40, output_dir=tmp_path)

    assert np.all(res.acceptance_rates > 0.1)
    deprot_fracs = []
    stderrs = []
    for ph in ph_values:
        pr = compute_protonation_fraction(res.trajectories_by_ph[ph][:, 0], n_blocks=5)
        deprot_fracs.append(pr.deprot_fraction)
        stderrs.append(max(pr.deprot_stderr, 0.01))

    assert deprot_fracs[0] < deprot_fracs[1] < deprot_fracs[2]
    fit = fit_titration_curve(ph_values, deprot_fracs, stderrs=stderrs, fix_hill_n=True)
    assert fit.pka == pytest.approx(4.5, abs=0.35)


@pytest.mark.parametrize("platform_name", PLATFORMS)
def test_amber14sb_capped_asp_and_his_dynamics(platform_name: str):
    """Build Amber ff14SB ACE-ASH-NME and ACE-HIP-NME with coulomb14_scale=1/1.2 and run short CpHMD."""
    from omm_cph import build_capped_amino_acid, default_amber14sb_library

    lib = default_amber14sb_library()
    for rname, expected_mid in [("ASP", "ASH"), ("HIS", "HIP")]:
        mod, system, nb = build_capped_amino_acid(
            rname,
            cap="NME",
            box_nm=2.2,
            nonbonded_cutoff_nm=0.8,
            forcefield="amber14sb",
        )
        builder = ConstantPHBuilder(
            library=lib,
            pH=4.0 if rname == "ASP" else 6.5,
            temperature=300.0,
            lambda_mass=5.0,
            thermostat_tau=2.0,
            use_charge_constraints=True,
            use_multisite_constraints=True,
            check_lambda_bounds=False,
        )
        mid_res = next(r for r in mod.topology.residues() if r.name == expected_mid)
        builder.register_site_from_residue(mod.topology, mid_res, type_name=rname)
        if rname == "ASP":
            assert builder.lower_carboxyl_dihedral_barriers(system, mod.topology, target_barrier_kj=2.0) > 0
        builder.add_buffer_particles(
            mod, mod.positions, system, nb, n_buffers=4, min_solute_distance_nm=0.4
        )
        cph, _ = builder.build_constant_ph_force(system, mod.topology, nb, coulomb14_scale=None)
        assert cph.getNumScaled14Exceptions() > 0
        _, _, scale0 = cph.getScaled14ExceptionParameters(0)
        assert scale0 == pytest.approx(1.0 / 1.2, abs=1e-12)

        # Verify backbone atoms are excluded from titratable atoms and from
        # inter-residue scaled 1-4 exceptions (intra-residue sidechain CG--N,
        # HB*--C/H etc. are expected 1-4 pairs touching fixed backbone atoms).
        bb_indices = {
            int(a.index) for a in mid_res.atoms() if a.name in {"N", "H", "CA", "HA", "C", "O"}
        }
        mid_res_indices = {int(a.index) for a in mid_res.atoms()}
        tit_indices = set(builder.titratable_atom_indices(include_buffer=False))
        assert not (tit_indices & bb_indices)
        for ex_i in range(cph.getNumScaled14Exceptions()):
            p1, p2, _ = cph.getScaled14ExceptionParameters(ex_i)
            assert (p1 in tit_indices) or (p2 in tit_indices)
            if (p1 not in mid_res_indices) or (p2 not in mid_res_indices):
                assert p1 not in bb_indices and p2 not in bb_indices

        q_nb_init = sum(
            nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
            for i in range(nb.getNumParticles())
        )
        assert q_nb_init == pytest.approx(0.0, abs=1e-5)

        integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
        sim = ConstantPHSimulation(
            mod.topology,
            system,
            integrator,
            cph,
            platform=_make_platform(platform_name),
            positions=mod.positions,
            multisite_ph_tracking_states=builder.ph_tracking_states,
        )
        sim.minimize(maxIterations=100)
        sim.run_production(steps=20)
        state = sim.context.getState(getEnergy=True)
        assert math.isfinite(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        lams = sim.get_lambdas()
        assert np.all(np.isfinite(lams))
        assert abs(_compute_total_charge_from_lambdas(cph, nb, lams)) < 1e-5


def test_amber14sb_all_residues_integer_charges_and_tyr_seed_fd():
    """Verify Amber ff14SB sidechain-only charges combine with ff14SB backbones to exact integers,
    and verify seeded TYR neutral finite-difference vs analytical dV/dlambda on Reference."""
    from omm_cph import build_capped_amino_acid, default_amber14sb_library, load_parameter_library

    lib = default_amber14sb_library()
    expected = [
        ("ASP", "ASH", 0.0, -1.0),
        ("GLU", "GLH", 0.0, -1.0),
        ("HIS", "HIP", 1.0, 0.0),
        ("LYS", "LYS", 1.0, 0.0),
        ("TYR", "TYR", 0.0, -1.0),
        ("CYS", "CYS", 0.0, -1.0),
    ]
    for rname, mid_name, q_prot_exp, q_deprot_exp in expected:
        mod, system, nb = build_capped_amino_acid(
            rname,
            cap="NME",
            box_nm=2.2,
            nonbonded_cutoff_nm=0.8,
            forcefield="amber14sb",
        )
        mid_res = next(r for r in mod.topology.residues() if r.name == mid_name)
        rt = lib.resolve_residue_type(rname)
        tit_set = set(rt.atom_names)
        fixed_q = sum(
            nb.getParticleParameters(a.index)[0].value_in_unit(unit.elementary_charge)
            for a in mid_res.atoms()
            if a.name not in tit_set
        )
        if rt.is_multisite:
            assert fixed_q + rt.net_charge(0) == pytest.approx(q_prot_exp, abs=1e-4)
            assert fixed_q + rt.net_charge(1) == pytest.approx(q_deprot_exp, abs=1e-4)
            assert fixed_q + rt.net_charge(2) == pytest.approx(q_deprot_exp, abs=1e-4)
        else:
            assert fixed_q + rt.net_charge(None) == pytest.approx(q_prot_exp, abs=1e-4)
            assert fixed_q + rt.net_charge(0) == pytest.approx(q_deprot_exp, abs=1e-4)

    # Verify seeded TYR library gives finite energy and exact neutral FD dV/dlambda
    seed_path = Path(__file__).resolve().parent.parent / "omm_cph" / "data" / "amber14sb_tip3p_seed.json"
    seed_lib = load_parameter_library(seed_path)
    mod, system, nb = build_capped_amino_acid(
        "TYR", cap="NME", box_nm=2.2, nonbonded_cutoff_nm=0.8, forcefield="amber14sb"
    )
    mid_res = next(r for r in mod.topology.residues() if r.name == "TYR")
    builder = ConstantPHBuilder(
        library=seed_lib, pH=9.8, temperature=300.0, use_charge_constraints=True
    )
    builder.register_site_from_residue(mod.topology, mid_res, type_name="TYR")
    builder.add_buffer_particles(
        mod, mod.positions, system, nb, n_buffers=4, min_solute_distance_nm=0.4
    )
    cph, _ = builder.build_constant_ph_force(system, mod.topology, nb, coulomb14_scale=None)
    integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
    sim = ConstantPHSimulation(
        mod.topology,
        system,
        integrator,
        cph,
        platform=openmm.Platform.getPlatformByName("Reference"),
        positions=mod.positions,
    )
    sim.minimize(maxIterations=100)
    ctx = sim.context
    lams = list(cph.getLambdas(ctx))
    lams[0] = 0.5
    lams[1] = 0.5 + 0.5 / 4.0
    cph.setLambdas(ctx, lams)
    e0 = ctx.getState(getEnergy=True, getForces=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    assert math.isfinite(e0)
    de, dmm, dph, ddwp = cph.getDvdlComponents(ctx)
    an_0 = sum(x[0].value_in_unit(unit.kilojoule_per_mole) for x in (de, dmm, dph, ddwp))
    an_1 = sum(x[1].value_in_unit(unit.kilojoule_per_mole) for x in (de, dmm, dph, ddwp))
    an_dir = an_0 + 0.25 * an_1

    eps = 1e-4
    l_p = [lams[0] + eps, lams[1] + eps / 4.0]
    cph.setLambdas(ctx, l_p)
    e_p = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    l_m = [lams[0] - eps, lams[1] - eps / 4.0]
    cph.setLambdas(ctx, l_m)
    e_m = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    fd_dir = (e_p - e_m) / (2.0 * eps)
    assert fd_dir == pytest.approx(an_dir, abs=1e-4)


def test_calibrate_compound_cli_smoke_and_resume(tmp_path: Path):
    """Smoke-test scripts/calibrate_compound.py --forcefield amber14sb and --resume on CPU."""
    import json
    from scripts.calibrate_compound import main as calibrate_main

    out_lib = tmp_path / "amber_smoke.json"
    rep_json = tmp_path / "amber_smoke_report.json"
    base_args = [
        "--forcefield", "amber14sb",
        "--platform", "CPU",
        "--residues", "BUF", "ASP",
        "--box-nm", "2.2",
        "--cutoff-nm", "0.8",
        "--no-barostat",
        "--npt-equil-steps", "10",
        "--ti-equil-steps", "5",
        "--ti-prod-steps", "10",
        "--ibr-rounds", "1",
        "--ibr-equil-steps", "5",
        "--ibr-prod-steps", "10",
        "--val-equil-steps", "5",
        "--val-prod-steps", "20",
        "--sample-interval", "5",
        "--degree-buf", "2",
        "--degree-1d", "2",
        "--ibr-degree", "2",
        "--output-lib", str(out_lib),
        "--report-json", str(rep_json),
    ]
    assert calibrate_main(base_args) == 0
    assert out_lib.exists() and rep_json.exists()
    rep = json.loads(rep_json.read_text(encoding="utf-8"))
    assert set(rep["calibration"].keys()) == {"BUF", "ASP"}
    assert "ASP" in rep["validation"]
    assert rep["settings"]["coulomb14_scale"] == pytest.approx(1.0 / 1.2, abs=1e-12)

    # Re-running with --resume and --input-lib skips completed species cleanly
    assert calibrate_main(base_args + ["--resume", "--input-lib", str(out_lib)]) == 0

