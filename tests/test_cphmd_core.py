"""Comprehensive verification suite for OpenMM ConstantPHForce (Aho et al., JCTC 2022).

Reuses the same tests across Reference, CPU, and Common GPU platforms by setting
the environment variable ``OMM_CPH_PLATFORMS`` (default: ``"Reference"``), e.g.:

    OMM_CPH_PLATFORMS=Reference,CPU,OpenCL,Metal,CUDA pytest tests/test_cphmd_core.py
"""

import os
import math
import numpy as np
import pytest

import openmm
import openmm.unit as unit


# ---------------------------------------------------------------------------
# Platform & Unit Helpers
# ---------------------------------------------------------------------------

def get_test_platforms():
    """Return list of OpenMM platform names configured via OMM_CPH_PLATFORMS."""
    raw = os.environ.get("OMM_CPH_PLATFORMS", "Reference")
    return [p.strip() for p in raw.split(",") if p.strip()]


PLATFORMS = get_test_platforms()


def is_single_precision_platform(platform_name: str) -> bool:
    """Return True for platforms whose default nonbonded evaluation is single precision."""
    return platform_name in ("CPU", "OpenCL", "Metal", "CUDA", "HIP")


def unwrap(value, target_unit=None):
    """Cleanly unwrap OpenMM Quantity objects (scalars, tuples, lists, or arrays)."""
    if unit.is_quantity(value):
        if target_unit is not None:
            return value.value_in_unit(target_unit)
        return value.value_in_unit(value.unit)
    if isinstance(value, tuple):
        return tuple(unwrap(v, target_unit) for v in value)
    if isinstance(value, list):
        return [unwrap(v, target_unit) for v in value]
    return value


def to_array(value, target_unit=None) -> np.ndarray:
    """Unwrap an OpenMM Quantity or sequence into a 1D float64 NumPy array."""
    return np.asarray(unwrap(value, target_unit), dtype=np.float64)


def make_platform(platform_name: str) -> openmm.Platform:
    """Retrieve an OpenMM Platform by name."""
    return openmm.Platform.getPlatformByName(platform_name)


# ---------------------------------------------------------------------------
# Reference Mathematical Helpers (for analytical cross-checks)
# ---------------------------------------------------------------------------

BOLTZ_KJ_MOL_K = 8.314462618e-3  # R_GAS * 1e-3 in kJ/(mol*K)


def _reference_ph_potential(lam: float, st: float, a: float, pH: float, pKa: float, T: float) -> float:
    exp_arg = -5.0 * st * (lam - 2.0 * a) if pKa > pH else -5.0 * st * (lam - 1.0 + 2.0 * a)
    prefactor = BOLTZ_KJ_MOL_K * T * math.log(10.0) * (pKa - pH)
    if exp_arg > 5.0:
        e = math.exp(-exp_arg)
        return prefactor * e / (1.0 + e)
    return prefactor / (1.0 + math.exp(exp_arg))


def _reference_ph_dvdl(lam: float, st: float, a: float, pH: float, pKa: float, T: float) -> float:
    exp_arg = -5.0 * st * (lam - 2.0 * a) if pKa > pH else -5.0 * st * (lam - 1.0 + 2.0 * a)
    prefactor = BOLTZ_KJ_MOL_K * T * math.log(10.0) * (pKa - pH) * (5.0 * st)
    if exp_arg > 5.0:
        e = math.exp(-exp_arg)
        return prefactor * e / ((1.0 + e) ** 2)
    e = math.exp(exp_arg)
    return prefactor * e / ((1.0 + e) ** 2)


# ---------------------------------------------------------------------------
# 1. Double-Well Potential Parameters vs GROMACS Reference
# ---------------------------------------------------------------------------

def test_dwp_parameters_match_gromacs():
    """Verify ConstantPHForce.computeDwpParameters(0.0) and (5.0) match GROMACS tests/constant_ph.cpp."""
    dwp0 = to_array(openmm.ConstantPHForce.computeDwpParameters(0.0))
    assert len(dwp0) >= 10
    expected0 = {
        0: 0.3,        # s
        1: 1000.0,     # f
        2: 2.185,      # e1
        3: 1.645,      # e10
        4: 13.5,       # st
        5: 0.201852,   # m
        6: 0.0476433,  # a
        7: -0.097055,  # b
        8: 0.0,        # k
        9: 0.0,        # d
    }
    for idx, val in expected0.items():
        assert dwp0[idx] == pytest.approx(val, rel=1e-5, abs=1e-7), f"barrier=0 idx={idx}"

    dwp5 = to_array(openmm.ConstantPHForce.computeDwpParameters(5.0))
    assert len(dwp5) >= 10
    expected5 = {
        0: 0.3,         # s
        1: 1000.0,      # f
        2: 2.185,       # e1
        3: 1.645,       # e10
        4: 13.5,        # st
        5: 0.201852,    # m
        6: 0.0363033,   # a
        7: 0.00443207,  # b
        8: 3.18892,     # k
        9: 2.5,         # d
    }
    for idx, val in expected5.items():
        assert dwp5[idx] == pytest.approx(val, rel=1e-5, abs=1e-7), f"barrier=5 idx={idx}"


# ---------------------------------------------------------------------------
# 2. 1D Lambda Potentials & Derivatives Finite Differences
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("platform_name", PLATFORMS)
def test_lambda_potential_finite_differences_1d(platform_name):
    """Verify 1D dvdlMM, dvdlPH, and dvdlDwp against central finite differences of energy."""
    # GLU parameters from GLU_constant_ph_input.dat
    glu_coeffs = [-18.677, 587.47, -210.99, 225.81]
    ref_pka = 4.25

    system = openmm.System()
    system.addParticle(12.0)

    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    nb.addParticle(0.0, 0.3, 0.0)
    system.addForce(nb)

    cph = openmm.ConstantPHForce()
    cph.setTemperature(300.0)
    cph.setPH(4.25)
    cph.setUseChargeConstraints(False)
    cph.setUseMultiStateConstraints(False)

    gtype = cph.addGroupType("GLU", 1, [0.0])
    cph.setGroupTypeStateParameters(gtype, 0, [0.0], ref_pka, glu_coeffs)
    site_idx = cph.addSite(gtype, [0], [0.5], barrier=5.0, chargeConstraintGroup=0)
    system.addForce(cph)

    integrator = openmm.VerletIntegrator(0.001)
    context = openmm.Context(system, integrator, make_platform(platform_name))
    context.setPositions([openmm.Vec3(0.0, 0.0, 0.0)])

    eps = 1e-6 if not is_single_precision_platform(platform_name) else 1e-5
    tol = 1e-6 if not is_single_precision_platform(platform_name) else 1e-3

    def eval_lambda_terms(lam_val: float):
        cph.setLambdas(context, [lam_val])
        context.getState(getForces=True, getEnergy=True)
        e_mm, e_ph, e_dwp = unwrap(cph.getLambdaPotentialEnergies(context), unit.kilojoules_per_mole)
        d_elec, d_mm, d_ph, d_dwp = [to_array(x) for x in cph.getDvdlComponents(context)]
        return (e_mm, e_ph, e_dwp), (d_elec[0], d_mm[0], d_ph[0], d_dwp[0])

    for barrier in (0.0, 5.0):
        cph.setSiteBarrier(site_idx, barrier)
        for pH in (2.5, 4.25, 7.0):
            cph.setPH(pH)
            cph.updateParametersInContext(context)

            for lam in (-0.08, 0.0, 0.25, 0.5, 0.85, 1.0, 1.08):
                (e0_mm, e0_ph, e0_dwp), (d_elec, d_mm, d_ph, d_dwp) = eval_lambda_terms(lam)
                assert abs(d_elec) < 1e-12

                (ep_mm, ep_ph, ep_dwp), _ = eval_lambda_terms(lam + eps)
                (em_mm, em_ph, em_dwp), _ = eval_lambda_terms(lam - eps)

                fd_mm = (ep_mm - em_mm) / (2.0 * eps)
                fd_ph = (ep_ph - em_ph) / (2.0 * eps)
                fd_dwp = (ep_dwp - em_dwp) / (2.0 * eps)

                assert abs(d_mm - fd_mm) < tol, f"dvdlMM mismatch at barrier={barrier}, pH={pH}, lam={lam}"
                assert abs(d_ph - fd_ph) < tol, f"dvdlPH mismatch at barrier={barrier}, pH={pH}, lam={lam}"
                assert abs(d_dwp - fd_dwp) < tol, f"dvdlDwp mismatch at barrier={barrier}, pH={pH}, lam={lam}"

                if pH == ref_pka:
                    assert abs(e0_ph) < 1e-12
                    assert abs(d_ph) < 1e-12


# ---------------------------------------------------------------------------
# 3. 3-State Multisite 2D Polynomial & Lambda Potentials Finite Differences
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("platform_name", PLATFORMS)
def test_lambda_potential_finite_differences_multisite_3state(platform_name):
    """Verify 3-state multisite dvdlMM, dvdlPH, dvdlDwp vs directional & unconstrained FDs."""
    # Construct a general 4th-order 2D polynomial V_MM(l0, l1) with pure and cross terms:
    # Monomial ordering in calcPowerComponents([l0, l1], pow) for pow=3..0:
    #   [l0^3, l0^2*l1, l0*l1^2, l1^3,  l0^2, l0*l1, l1^2,  l0, l1,  1]
    A = {
        (4, 0): 12.0, (3, 1): -8.0, (2, 2): 15.0, (1, 3): -6.0, (0, 4): 10.0,
        (3, 0): -5.0, (2, 1): 9.0,  (1, 2): -7.0, (0, 3): 4.0,
        (2, 0): 6.0,  (1, 1): -3.0, (0, 2): 5.0,
        (1, 0): -2.0, (0, 1): 3.5,
    }

    def eval_vmm(l0: float, l1: float) -> float:
        return sum(c * (l0 ** a) * (l1 ** b) for (a, b), c in A.items())

    # dvdl_k = -sum_j c_{k, j} * P_j(l0, l1), so c_{k, j} = -(coeff of P_j in dV_MM / dlambda_k)
    monomials = [
        (3, 0), (2, 1), (1, 2), (0, 3),
        (2, 0), (1, 1), (0, 2),
        (1, 0), (0, 1),
        (0, 0),
    ]
    coeffs_0 = [-((a + 1) * A.get((a + 1, b), 0.0)) for (a, b) in monomials]
    coeffs_1 = [-((b + 1) * A.get((a, b + 1), 0.0)) for (a, b) in monomials]
    coeffs_2 = [0.0] * len(monomials)

    pkas = [6.0, 6.5, 7.0]
    pH = 6.2

    system = openmm.System()
    system.addParticle(12.0)
    system.addParticle(12.0)

    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    nb.addParticle(0.0, 0.3, 0.0)
    nb.addParticle(0.0, 0.3, 0.0)
    system.addForce(nb)

    cph = openmm.ConstantPHForce()
    cph.setTemperature(300.0)
    cph.setPH(pH)
    cph.setUseMultiStateConstraints(True)
    cph.setUseChargeConstraints(False)

    gtype = cph.addGroupType("HIS", 3, [0.0, 0.0])
    cph.setGroupTypeStateParameters(gtype, 0, [0.0, 0.0], pkas[0], coeffs_0)
    cph.setGroupTypeStateParameters(gtype, 1, [0.0, 0.0], pkas[1], coeffs_1)
    cph.setGroupTypeStateParameters(gtype, 2, [0.0, 0.0], pkas[2], coeffs_2)
    cph.addSite(gtype, [0, 1], [0.35, 0.25, 0.40], barrier=5.0, chargeConstraintGroup=0)
    system.addForce(cph)

    integrator = openmm.VerletIntegrator(0.001)
    context = openmm.Context(system, integrator, make_platform(platform_name))
    context.setPositions([openmm.Vec3(0.0, 0.0, 0.0), openmm.Vec3(0.3, 0.0, 0.0)])

    eps = 1e-6 if not is_single_precision_platform(platform_name) else 1e-5
    tol = 1e-6 if not is_single_precision_platform(platform_name) else 1e-3

    def eval_at(lams):
        cph.setLambdas(context, lams)
        context.getState(getForces=True, getEnergy=True)
        e_mm, e_ph, e_dwp = unwrap(cph.getLambdaPotentialEnergies(context), unit.kilojoules_per_mole)
        _, d_mm, d_ph, d_dwp = [to_array(x) for x in cph.getDvdlComponents(context)]
        return (e_mm, e_ph, e_dwp), (d_mm, d_ph, d_dwp)

    lam0 = [0.35, 0.25, 0.40]
    (e_mm, _, _), (d_mm, d_ph, d_dwp) = eval_at(lam0)
    assert e_mm == pytest.approx(eval_vmm(lam0[0], lam0[1]), rel=1e-6, abs=1e-6)

    # 1) Directional finite differences along the simplex constraint (sum lambda_k = 1)
    # Direction 0-2: dlambda_0 = +eps, dlambda_2 = -eps
    (ep_mm, ep_ph, ep_dwp), _ = eval_at([lam0[0] + eps, lam0[1], lam0[2] - eps])
    (em_mm, em_ph, em_dwp), _ = eval_at([lam0[0] - eps, lam0[1], lam0[2] + eps])
    assert abs((d_mm[0] - d_mm[2]) - (ep_mm - em_mm) / (2.0 * eps)) < tol
    assert abs((d_ph[0] - d_ph[2]) - (ep_ph - em_ph) / (2.0 * eps)) < tol
    assert abs((d_dwp[0] - d_dwp[2]) - (ep_dwp - em_dwp) / (2.0 * eps)) < tol

    # Direction 1-2: dlambda_1 = +eps, dlambda_2 = -eps
    (ep_mm, ep_ph, ep_dwp), _ = eval_at([lam0[0], lam0[1] + eps, lam0[2] - eps])
    (em_mm, em_ph, em_dwp), _ = eval_at([lam0[0], lam0[1] - eps, lam0[2] + eps])
    assert abs((d_mm[1] - d_mm[2]) - (ep_mm - em_mm) / (2.0 * eps)) < tol
    assert abs((d_ph[1] - d_ph[2]) - (ep_ph - em_ph) / (2.0 * eps)) < tol
    assert abs((d_dwp[1] - d_dwp[2]) - (ep_dwp - em_dwp) / (2.0 * eps)) < tol

    # 2) Unconstrained coordinate derivatives dE / dlambda_k for k = 0, 1, 2
    for k in range(3):
        lp = list(lam0)
        lm = list(lam0)
        lp[k] += eps
        lm[k] -= eps
        (ep_mm, ep_ph, ep_dwp), _ = eval_at(lp)
        (em_mm, em_ph, em_dwp), _ = eval_at(lm)
        assert abs(d_mm[k] - (ep_mm - em_mm) / (2.0 * eps)) < tol, f"unconstrained dvdlMM[{k}]"
        assert abs(d_ph[k] - (ep_ph - em_ph) / (2.0 * eps)) < tol, f"unconstrained dvdlPH[{k}]"
        assert abs(d_dwp[k] - (ep_dwp - em_dwp) / (2.0 * eps)) < tol, f"unconstrained dvdlDwp[{k}]"


# ---------------------------------------------------------------------------
# 4. Electrostatic dvdl Finite Differences Across Methods, Exclusions, 1-4, q=0, Add Order
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("platform_name", PLATFORMS)
@pytest.mark.parametrize("nb_method_name", ["NoCutoff", "CutoffPeriodic", "PME"])
@pytest.mark.parametrize("nb_first", [True, False])
def test_electrostatic_dvdl_finite_differences_methods(platform_name, nb_method_name, nb_first):
    """Verify dvdlElec vs central finite differences across NoCutoff, CutoffPeriodic, and PME."""
    method_map = {
        "NoCutoff": openmm.NonbondedForce.NoCutoff,
        "CutoffPeriodic": openmm.NonbondedForce.CutoffPeriodic,
        "PME": openmm.NonbondedForce.PME,
    }
    nb_method = method_map[nb_method_name]

    system = openmm.System()
    box_len = 3.0
    if nb_method != openmm.NonbondedForce.NoCutoff:
        system.setDefaultPeriodicBoxVectors(
            openmm.Vec3(box_len, 0.0, 0.0),
            openmm.Vec3(0.0, box_len, 0.0),
            openmm.Vec3(0.0, 0.0, box_len),
        )

    # 10 particles:
    #   Site 0: particles [0, 1, 2, 3]
    #     - particle 0 passes through EXACTLY q=0.0 at lambda_0 = 0.5
    #     - particle 3 starts with q=0.0, epsilon=0.0 at lambda_0 = 0.0 (dummy H)
    #   Site 1: particles [4, 5]
    #   Spectator water: particles [6, 7, 8]
    #   Spectator static partner for 1-4: particle [9]
    for _ in range(10):
        system.addParticle(12.0)

    positions = [
        openmm.Vec3(0.40, 0.50, 0.50),  # 0: Site 0, crosses q=0 at lam0=0.5
        openmm.Vec3(0.65, 0.55, 0.50),  # 1: Site 0
        openmm.Vec3(0.90, 0.45, 0.65),  # 2: Site 0
        openmm.Vec3(1.15, 0.70, 0.55),  # 3: Site 0, dummy H (q=0, eps=0 at lam0=0)
        openmm.Vec3(1.45, 0.80, 0.75),  # 4: Site 1
        openmm.Vec3(1.65, 1.05, 0.80),  # 5: Site 1
        openmm.Vec3(2.10, 1.50, 1.40),  # 6: water O
        openmm.Vec3(2.20, 1.50, 1.40),  # 7: water H1
        openmm.Vec3(2.10, 1.60, 1.40),  # 8: water H2
        openmm.Vec3(1.25, 1.25, 1.15),  # 9: static 1-4 partner
    ]

    site0_q0 = [-0.50, 0.40, 0.10, 0.00]
    site0_q1 = [0.50, -0.20, -0.30, 0.45]
    site1_q0 = [0.30, -0.20]
    site1_q1 = [-0.40, 0.10]

    init_lam0 = 0.0
    init_lam1 = 0.3

    def interp_q(q0_list, q1_list, lam):
        return [(1.0 - lam) * a + lam * b for a, b in zip(q0_list, q1_list)]

    q_init_0 = interp_q(site0_q0, site0_q1, init_lam0)
    q_init_1 = interp_q(site1_q0, site1_q1, init_lam1)
    q_spectators = [-0.834, 0.417, 0.417, 0.35]

    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(nb_method)
    if nb_method != openmm.NonbondedForce.NoCutoff:
        nb.setCutoffDistance(1.0)
        nb.setReactionFieldDielectric(78.3)
        nb.setEwaldErrorTolerance(1e-5)

    # Particles 0..9 (note particle 3 has q=0.0 and epsilon=0.0 initially)
    for i in range(4):
        eps_lj = 0.0 if i == 3 else 0.2
        nb.addParticle(q_init_0[i], 0.3, eps_lj)
    for i in range(2):
        nb.addParticle(q_init_1[i], 0.3, 0.2)
    nb.addParticle(q_spectators[0], 0.315, 0.636)
    nb.addParticle(q_spectators[1], 0.1, 0.0)
    nb.addParticle(q_spectators[2], 0.1, 0.0)
    nb.addParticle(q_spectators[3], 0.3, 0.2)

    # 1-2 / 1-3 exclusions (chargeProd=0, epsilon=0)
    nb.addException(0, 1, 0.0, 0.1, 0.0)
    nb.addException(0, 2, 0.0, 0.1, 0.0)
    nb.addException(6, 7, 0.0, 0.1, 0.0)
    nb.addException(6, 8, 0.0, 0.1, 0.0)
    nb.addException(7, 8, 0.0, 0.1, 0.0)

    # Scaled 1-4 exceptions:
    # (a) One atom titrates: (1, 9)
    # (b) Both 1-4 atoms titrate simultaneously: (1, 2) intra-site and (2, 4) inter-site
    # (c) Dummy H starting with q=0, epsilon=0: (3, 5)
    s14_specs = [
        (1, 9, 0.5, 0.3, 0.1),
        (1, 2, 0.8333333333, 0.3, 0.1),
        (2, 4, 0.5, 0.3, 0.1),
        (3, 5, 0.5, 0.1, 0.0),  # chargeProd=0, epsilon=0 at init_lam0=0.0!
    ]
    all_q_init = q_init_0 + q_init_1 + q_spectators
    for p1, p2, s14, sig14, eps14 in s14_specs:
        nb.addException(p1, p2, s14 * all_q_init[p1] * all_q_init[p2], sig14, eps14)

    cph = openmm.ConstantPHForce()
    cph.setPH(7.0)
    cph.setTemperature(300.0)
    cph.setUseChargeConstraints(False)
    cph.setUseMultiStateConstraints(False)
    cph.setCalibrationMode(True)

    t0 = cph.addGroupType("SITE0", 1, site0_q0)
    cph.setGroupTypeStateParameters(t0, 0, site0_q1, 7.0, [0.0])
    cph.addSite(t0, [0, 1, 2, 3], [init_lam0], barrier=0.0)

    t1 = cph.addGroupType("SITE1", 1, site1_q0)
    cph.setGroupTypeStateParameters(t1, 0, site1_q1, 7.0, [0.0])
    cph.addSite(t1, [4, 5], [init_lam1], barrier=0.0)

    for p1, p2, s14, _, _ in s14_specs:
        cph.addScaled14Exception(p1, p2, s14)

    # Place NonbondedForce in group 0 and ConstantPHForce in group 1 so U_phys is isolated cleanly
    nb.setForceGroup(0)
    cph.setForceGroup(1)

    if nb_first:
        system.addForce(nb)
        system.addForce(cph)
    else:
        system.addForce(cph)
        system.addForce(nb)

    integrator = openmm.VerletIntegrator(0.001)
    context = openmm.Context(system, integrator, make_platform(platform_name))
    context.setPositions(positions)

    # Purely quadratic in lambda -> zero truncation error; use larger h on single precision to reduce roundoff
    h = 1e-5 if not is_single_precision_platform(platform_name) else 2e-2
    tol = 1e-6 if not is_single_precision_platform(platform_name) else 1e-3

    def eval_u_elec(lams):
        cph.setLambdas(context, lams)
        return unwrap(context.getState(getEnergy=True, groups=1 << 0).getPotentialEnergy(), unit.kilojoules_per_mole)

    # Test both at initial lambdas (q_3 = 0, eps_3 = 0) and at lam0 = 0.5 (q_0 = 0 exactly!)
    for base_lams in ([0.0, 0.3], [0.5, 0.4]):
        cph.setLambdas(context, base_lams)
        context.getState(getForces=True, getEnergy=True)  # all groups
        dvdl_elec = to_array(cph.getDvdlComponents(context)[0])

        for k in range(2):
            lp = list(base_lams)
            lm = list(base_lams)
            lp[k] += h
            lm[k] -= h
            fd = (eval_u_elec(lp) - eval_u_elec(lm)) / (2.0 * h)
            assert abs(dvdl_elec[k] - fd) < tol, (
                f"dvdlElec[{k}] mismatch ({nb_method_name}, nb_first={nb_first}, lams={base_lams}): "
                f"analytic={dvdl_elec[k]}, fd={fd}"
            )


# ---------------------------------------------------------------------------
# 5. Multisite + Buffer Charge Neutrality & Constrained Dynamics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("platform_name", PLATFORMS)
@pytest.mark.parametrize("integrator_kind", ["LangevinMiddle", "Verlet"])
def test_multisite_and_buffer_charge_neutrality(platform_name, integrator_kind):
    """Verify constrained FD derivatives and 50-step charge neutrality / simplex constraints."""
    system = openmm.System()
    box_len = 3.2
    system.setDefaultPeriodicBoxVectors(
        openmm.Vec3(box_len, 0.0, 0.0),
        openmm.Vec3(0.0, box_len, 0.0),
        openmm.Vec3(0.0, 0.0, box_len),
    )

    # Particles:
    #   Site 0 (GLU-like, 2 atoms): [0, 1], dQ = -1.0, lam0 = 0.2 -> Q(0) = -0.2
    #   Site 1 (ASP-like, 2 atoms): [2, 3], dQ = -1.0, lam1 = 0.8 -> Q(0) = -0.8
    #   Site 2 (HIS-like 3-state, 2 atoms): [4, 5], HSP=+1, HSD=0, HSE=0, lam=[0.4, 0.3, 0.3] -> Q(0) = +0.4
    #   Site 3 (BUF, M=4 copies, 1 atom/copy): [6, 7, 8, 9], q0=-0.5, q1=+0.5, lam_buf=0.65 -> Q(0) = +0.6
    # Total charge Q_tot(0) = -0.2 - 0.8 + 0.4 + 0.6 = 0.0
    n_particles = 10
    for _ in range(n_particles):
        system.addParticle(12.0)

    positions = [
        openmm.Vec3(0.4, 0.4, 0.4),
        openmm.Vec3(0.4, 0.7, 0.4),
        openmm.Vec3(1.1, 0.4, 0.4),
        openmm.Vec3(1.1, 0.7, 0.4),
        openmm.Vec3(1.8, 0.5, 0.5),
        openmm.Vec3(1.8, 0.8, 0.5),
        openmm.Vec3(0.5, 1.8, 1.8),
        openmm.Vec3(1.2, 1.8, 1.8),
        openmm.Vec3(1.9, 1.8, 1.8),
        openmm.Vec3(2.6, 1.8, 1.8),
    ]

    glu_q0, glu_q1 = [0.2, -0.2], [-0.3, -0.7]
    asp_q0, asp_q1 = [0.25, -0.25], [-0.25, -0.75]
    his_q0 = [0.0, 0.0]
    his_q_states = [
        [0.6, 0.4],   # HSP (+1)
        [0.3, -0.3],  # HSD (0)
        [-0.2, 0.2],  # HSE (0)
    ]
    buf_q0, buf_q1 = [-0.5], [0.5]
    M_buf = 4

    lam_init = [0.2, 0.8, 0.4, 0.3, 0.3, 0.65]

    def compute_all_charges(lams):
        q = []
        # Site 0
        for a, b in zip(glu_q0, glu_q1):
            q.append((1.0 - lams[0]) * a + lams[0] * b)
        # Site 1
        for a, b in zip(asp_q0, asp_q1):
            q.append((1.0 - lams[1]) * a + lams[1] * b)
        # Site 2 (multisite)
        for atom_idx in range(2):
            val = sum((1.0 - lams[2 + k]) * his_q0[atom_idx] + lams[2 + k] * his_q_states[k][atom_idx] for k in range(3))
            q.append(val)
        # Site 3 (buffer M=4)
        q_buf = (1.0 - lams[5]) * buf_q0[0] + lams[5] * buf_q1[0]
        q.extend([q_buf] * M_buf)
        return q

    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb.setCutoffDistance(1.0)
    nb.setEwaldErrorTolerance(1e-5)
    for qi in compute_all_charges(lam_init):
        nb.addParticle(qi, 0.3, 0.5)
    nb.setForceGroup(0)
    system.addForce(nb)

    cph = openmm.ConstantPHForce()
    cph.setPH(6.5)
    cph.setTemperature(300.0)
    cph.setLambdaMass(10.0)
    cph.setThermostatTau(0.5)
    cph.setUseMultiStateConstraints(True)
    cph.setUseChargeConstraints(True)
    cph.setRandomNumberSeed(7)

    t_glu = cph.addGroupType("GLU", 1, glu_q0)
    cph.setGroupTypeStateParameters(t_glu, 0, glu_q1, 4.25, [-18.677, 587.47, -210.99, 225.81])
    cph.addSite(t_glu, [0, 1], [lam_init[0]], barrier=5.0, chargeConstraintGroup=0)

    t_asp = cph.addGroupType("ASP", 1, asp_q0)
    cph.setGroupTypeStateParameters(t_asp, 0, asp_q1, 3.65, [-30.711, 557.15, -150.29, 178.81])
    cph.addSite(t_asp, [2, 3], [lam_init[1]], barrier=5.0, chargeConstraintGroup=0)

    t_his = cph.addGroupType("HIS", 3, his_q0)
    cph.setGroupTypeStateParameters(t_his, 0, his_q_states[0], 6.5, [0.0] * 3)
    cph.setGroupTypeStateParameters(t_his, 1, his_q_states[1], 6.5, [0.0] * 3)
    cph.setGroupTypeStateParameters(t_his, 2, his_q_states[2], 7.0, [0.0] * 3)
    cph.addSite(t_his, [4, 5], lam_init[2:5], barrier=5.0, chargeConstraintGroup=0)

    t_buf = cph.addGroupType("BUF", 1, buf_q0)
    cph.setGroupTypeStateParameters(t_buf, 0, buf_q1, 0.0, [0.0])
    cph.addSite(t_buf, [6, 7, 8, 9], [lam_init[5]], barrier=0.0, chargeConstraintGroup=0, isBuffer=True, bufferMultiplier=M_buf)

    cph.setForceGroup(1)
    system.addForce(cph)

    if integrator_kind == "LangevinMiddle":
        integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
        integrator.setRandomNumberSeed(123)
    else:
        integrator = openmm.VerletIntegrator(0.002)

    context = openmm.Context(system, integrator, make_platform(platform_name))
    context.setPositions(positions)

    # Part A: Verify analytical dvdlElec + dvdlMM matches FD on the constrained manifold
    h = 1e-5 if not is_single_precision_platform(platform_name) else 5e-3
    tol_fd = 1e-6 if not is_single_precision_platform(platform_name) else 1e-2

    def eval_elec_plus_mm(lams):
        cph.setLambdas(context, lams)
        context.getState(getForces=True, getEnergy=True)
        e_mm, _, _ = unwrap(cph.getLambdaPotentialEnergies(context), unit.kilojoules_per_mole)
        u_phys = unwrap(context.getState(getEnergy=True, groups=1 << 0).getPotentialEnergy(), unit.kilojoules_per_mole)
        return u_phys + e_mm

    cph.setLambdas(context, lam_init)
    context.getState(getForces=True, getEnergy=True)
    d_elec, d_mm, _, _ = [to_array(x) for x in cph.getDvdlComponents(context)]
    d_em = d_elec + d_mm

    # Constrained manifold tangent vectors: d(sum HIS)=0 and dQ_tot=0
    tangent_dirs = [
        np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.25]),     # GLU + 1/4 BUF
        np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.25]),     # ASP + 1/4 BUF
        np.array([0.0, 0.0, 0.0, 1.0, -1.0, 0.0]),     # HIS HSD - HSE
        np.array([0.0, 0.0, 1.0, 0.0, -1.0, -0.25]),   # HIS HSP - HSE - 1/4 BUF
    ]
    base = np.asarray(lam_init, dtype=np.float64)
    for vec in tangent_dirs:
        lp = (base + h * vec).tolist()
        lm = (base - h * vec).tolist()
        fd = (eval_elec_plus_mm(lp) - eval_elec_plus_mm(lm)) / (2.0 * h)
        analytic = float(np.dot(d_em, vec))
        assert abs(analytic - fd) < tol_fd, f"Constrained FD mismatch: analytic={analytic}, fd={fd}"

    # Part B: Restore initial lambdas and run 50 MD steps, checking invariants at every step
    cph.setLambdas(context, lam_init)
    cph.setLambdaVelocities(context, [0.0] * 6)

    tol_constraint = 1e-10 if platform_name in ("Reference", "CPU") else 1e-5
    for step in range(50):
        integrator.step(1)
        lams = to_array(cph.getLambdas(context))
        assert len(lams) == 6
        # Multisite simplex constraint
        assert abs(float(np.sum(lams[2:5])) - 1.0) < tol_constraint, f"Simplex violated at step {step}"
        # Total charge neutrality
        charges = compute_all_charges(lams)
        assert abs(sum(charges)) < tol_constraint, f"Charge neutrality violated at step {step}: Q={sum(charges)}"
        # Buffer particles share identical charges
        buf_charges = charges[6:10]
        assert all(abs(qc - buf_charges[0]) < 1e-12 for qc in buf_charges)
        # Bounds check
        assert np.all((lams > -0.15) & (lams < 1.15)), f"Lambda out of bounds at step {step}: {lams}"


# ---------------------------------------------------------------------------
# 6. Calibration Mode Freezes Lambda
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("platform_name", PLATFORMS)
def test_calibration_mode_freezes_lambda(platform_name):
    """Verify calibrationMode=True freezes lambdas across MD steps and dvdl == dvdlElec."""
    system = openmm.System()
    system.addParticle(12.0)
    system.addParticle(12.0)

    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    nb.addParticle(-0.5, 0.3, 0.2)
    nb.addParticle(0.5, 0.3, 0.2)
    system.addForce(nb)

    cph = openmm.ConstantPHForce()
    cph.setPH(8.0)  # far from pKa=4.25
    cph.setTemperature(300.0)
    cph.setLambdaMass(5.0)
    cph.setThermostatTau(0.5)
    cph.setUseChargeConstraints(False)
    cph.setCalibrationMode(True)

    gtype = cph.addGroupType("GLU", 1, [0.0])
    cph.setGroupTypeStateParameters(gtype, 0, [-1.0], 4.25, [-18.677, 587.47, -210.99, 225.81])
    cph.addSite(gtype, [0], [0.35], barrier=5.0)
    system.addForce(cph)

    integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
    integrator.setRandomNumberSeed(99)
    context = openmm.Context(system, integrator, make_platform(platform_name))
    context.setPositions([openmm.Vec3(0.0, 0.0, 0.0), openmm.Vec3(0.4, 0.0, 0.0)])

    lam_start = to_array(cph.getLambdas(context))
    integrator.step(20)
    lam_end = to_array(cph.getLambdas(context))

    assert np.array_equal(lam_start, lam_end)

    context.getState(getForces=True, getEnergy=True)
    dvdl = to_array(cph.getDvdl(context))
    d_elec, _, _, _ = [to_array(x) for x in cph.getDvdlComponents(context)]
    assert np.allclose(dvdl, d_elec, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 7. Thermostat & NVE Energy Conservation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("platform_name", PLATFORMS)
def test_thermostat_and_nve_energy_conservation(platform_name):
    """Verify NVE total extended energy conservation (tau=0) and Bussi thermostat heating (tau>0)."""
    def build_system(tau: float):
        system = openmm.System()
        system.addParticle(12.0)
        system.addParticle(12.0)

        nb = openmm.NonbondedForce()
        nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
        nb.addParticle(0.15, 0.3, 0.5)   # q(lam=0.25) = (1-0.25)*0.4 + 0.25*(-0.6) = 0.15
        nb.addParticle(-0.5, 0.3, 0.5)
        nb.setForceGroup(0)
        system.addForce(nb)

        cph = openmm.ConstantPHForce()
        cph.setPH(5.0)
        cph.setTemperature(300.0)
        cph.setLambdaMass(5.0)
        cph.setThermostatTau(tau)
        cph.setUseChargeConstraints(False)
        cph.setUseMultiStateConstraints(False)
        cph.setRandomNumberSeed(42)

        gtype = cph.addGroupType("TEST", 1, [0.4])
        cph.setGroupTypeStateParameters(gtype, 0, [-0.6], 4.25, [10.0, -5.0])
        cph.addSite(gtype, [0], [0.25], barrier=5.0)
        cph.setForceGroup(1)
        system.addForce(cph)
        return system, cph

    # Part 1: NVE extended energy conservation with thermostatTau=0, dt=0.5 fs
    sys_nve, cph_nve = build_system(tau=0.0)
    int_nve = openmm.VerletIntegrator(0.0005)
    ctx_nve = openmm.Context(sys_nve, int_nve, make_platform(platform_name))
    ctx_nve.setPositions([openmm.Vec3(0.0, 0.0, 0.0), openmm.Vec3(0.45, 0.0, 0.0)])
    ctx_nve.setVelocities([openmm.Vec3(0.1, 0.0, 0.0), openmm.Vec3(-0.1, 0.0, 0.0)])
    cph_nve.setLambdaVelocities(ctx_nve, [0.0])

    m_lam = unwrap(cph_nve.getLambdaMass())
    potential_and_cart_kin = []
    v_lam_half_steps = []
    lams_traj = []

    for _ in range(200):
        int_nve.step(1)
        ctx_nve.getState(getForces=True, getEnergy=True)
        e_mm, e_ph, e_dwp = unwrap(cph_nve.getLambdaPotentialEnergies(ctx_nve), unit.kilojoules_per_mole)
        v_lam = to_array(cph_nve.getLambdaVelocities(ctx_nve))
        lams_traj.append(float(to_array(cph_nve.getLambdas(ctx_nve))[0]))
        st_phys = ctx_nve.getState(getEnergy=True, groups=1 << 0)
        e_cart_kin = unwrap(st_phys.getKineticEnergy(), unit.kilojoules_per_mole)
        u_phys = unwrap(st_phys.getPotentialEnergy(), unit.kilojoules_per_mole)
        potential_and_cart_kin.append(e_cart_kin + u_phys + e_mm + e_ph + e_dwp)
        v_lam_half_steps.append(v_lam)

    # Synchronize leap-frog half-step lambda velocities v_{k-1/2} and v_{k+1/2} to full step t_k
    energies = []
    for k in range(len(potential_and_cart_kin) - 1):
        v_full = 0.5 * (v_lam_half_steps[k] + v_lam_half_steps[k + 1])
        e_lam_kin = 0.5 * m_lam * float(np.sum(v_full ** 2))
        energies.append(potential_and_cart_kin[k] + e_lam_kin)

    energies = np.asarray(energies)
    drift = float(np.max(energies) - np.min(energies))
    tol_nve = 1e-2 if not is_single_precision_platform(platform_name) else 5e-2
    assert drift < tol_nve, f"Extended NVE energy drift too large: {drift} kJ/mol"
    assert abs(lams_traj[-1] - lams_traj[0]) > 1e-4, "Lambda did not evolve during NVE dynamics"

    # Part 2: Bussi V-rescale thermostat with thermostatTau=0.5 ps generates E_lam_kin > 0 from v(0)=0
    sys_nvt, cph_nvt = build_system(tau=0.5)
    int_nvt = openmm.VerletIntegrator(0.002)
    ctx_nvt = openmm.Context(sys_nvt, int_nvt, make_platform(platform_name))
    ctx_nvt.setPositions([openmm.Vec3(0.0, 0.0, 0.0), openmm.Vec3(0.45, 0.0, 0.0)])
    cph_nvt.setLambdaVelocities(ctx_nvt, [0.0])

    kin_vals = []
    for _ in range(50):
        int_nvt.step(1)
        v_lam = to_array(cph_nvt.getLambdaVelocities(ctx_nvt))
        lam = to_array(cph_nvt.getLambdas(ctx_nvt))
        assert np.all(np.isfinite(lam)) and np.all((lam > -0.15) & (lam < 1.15))
        kin_vals.append(0.5 * m_lam * float(np.sum(v_lam ** 2)))

    assert max(kin_vals) > 0.0
    assert kin_vals[-1] > 0.0


# ---------------------------------------------------------------------------
# 8. XML Serialization Roundtrip
# ---------------------------------------------------------------------------

def test_xml_serialization_roundtrip():
    """Verify openmm.XmlSerializer.serialize / deserialize preserves all ConstantPHForce state."""
    cph = openmm.ConstantPHForce()
    cph.setPH(5.75)
    cph.setTemperature(310.0)
    cph.setLambdaMass(7.5)
    cph.setThermostatTau(1.25)
    cph.setCalibrationMode(True)
    cph.setUseMultiStateConstraints(False)
    cph.setUseChargeConstraints(False)
    cph.setRandomNumberSeed(12345)
    cph.setCheckLambdaBounds(False)

    t_glu = cph.addGroupType("GLU", 1, [-0.21, 0.75, -0.55])
    cph.setGroupTypeStateParameters(t_glu, 0, [-0.28, 0.62, -0.76], 4.25, [-18.677, 587.47, -210.99, 225.81])

    t_his = cph.addGroupType("HIS", 3, [0.0, 0.0])
    cph.setGroupTypeStateParameters(t_his, 0, [0.6, 0.4], 6.0, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    cph.setGroupTypeStateParameters(t_his, 1, [0.3, -0.3], 6.5, [-1.0, 0.5, 1.5, -2.0, 0.0, 1.0])
    cph.setGroupTypeStateParameters(t_his, 2, [-0.2, 0.2], 7.0, [0.0] * 6)

    t_buf = cph.addGroupType("BUF", 1, [-0.5])
    cph.setGroupTypeStateParameters(t_buf, 0, [0.5], 0.0, [0.0])

    cph.addSite(t_glu, [0, 1, 2], [0.25], barrier=7.5, chargeConstraintGroup=1, isBuffer=False, bufferMultiplier=1)
    cph.addSite(t_his, [3, 4], [0.4, 0.3, 0.3], barrier=5.0, chargeConstraintGroup=1, isBuffer=False, bufferMultiplier=1)
    cph.addSite(t_buf, [5, 6, 7, 8], [0.6], barrier=0.0, chargeConstraintGroup=1, isBuffer=True, bufferMultiplier=4)

    cph.addScaled14Exception(0, 3, 0.833333)
    cph.addScaled14Exception(2, 5, 0.5)

    xml_str = openmm.XmlSerializer.serialize(cph)
    cph2 = openmm.XmlSerializer.deserialize(xml_str)
    assert isinstance(cph2, openmm.ConstantPHForce)

    assert unwrap(cph2.getPH()) == pytest.approx(5.75)
    assert unwrap(cph2.getTemperature(), unit.kelvin) == pytest.approx(310.0)
    assert unwrap(cph2.getLambdaMass()) == pytest.approx(7.5)
    assert unwrap(cph2.getThermostatTau()) == pytest.approx(1.25)
    assert cph2.isCalibrationMode() is True
    assert cph2.getUseMultiStateConstraints() is False
    assert cph2.getUseChargeConstraints() is False
    assert cph2.getRandomNumberSeed() == 12345
    assert cph2.getCheckLambdaBounds() is False

    assert cph2.getNumGroupTypes() == cph.getNumGroupTypes()
    for t_idx in range(cph.getNumGroupTypes()):
        name1, n1, q0_1 = unwrap(cph.getGroupTypeParameters(t_idx))
        name2, n2, q0_2 = unwrap(cph2.getGroupTypeParameters(t_idx))
        assert name1 == name2
        assert n1 == n2
        assert np.allclose(q0_1, q0_2)
        for s_idx in range(n1):
            qs1, pka1, coef1 = unwrap(cph.getGroupTypeStateParameters(t_idx, s_idx))
            qs2, pka2, coef2 = unwrap(cph2.getGroupTypeStateParameters(t_idx, s_idx))
            assert np.allclose(qs1, qs2)
            assert pka1 == pytest.approx(pka2)
            assert np.allclose(coef1, coef2)

    assert cph2.getNumSites() == cph.getNumSites()
    assert cph2.getNumLambdaCoordinates() == cph.getNumLambdaCoordinates()
    for s_idx in range(cph.getNumSites()):
        p1 = unwrap(cph.getSiteParameters(s_idx))
        p2 = unwrap(cph2.getSiteParameters(s_idx))
        assert p1[0] == p2[0]
        assert list(p1[1]) == list(p2[1])
        assert np.allclose(p1[2], p2[2])
        assert p1[3] == pytest.approx(p2[3])
        assert p1[4] == p2[4]
        assert bool(p1[5]) is bool(p2[5])
        assert p1[6] == p2[6]

    assert cph2.getNumScaled14Exceptions() == cph.getNumScaled14Exceptions()
    for e_idx in range(cph.getNumScaled14Exceptions()):
        e1 = unwrap(cph.getScaled14ExceptionParameters(e_idx))
        e2 = unwrap(cph2.getScaled14ExceptionParameters(e_idx))
        assert e1[0] == e2[0] and e1[1] == e2[1]
        assert e1[2] == pytest.approx(e2[2])


# ---------------------------------------------------------------------------
# 9. updateParametersInContext pH Switch
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("platform_name", PLATFORMS)
def test_update_parameters_in_context_ph_switch(platform_name):
    """Verify setPH() + updateParametersInContext(context) immediately updates energyPH and dvdlPH."""
    system = openmm.System()
    system.addParticle(12.0)

    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    nb.addParticle(0.0, 0.3, 0.0)
    system.addForce(nb)

    cph = openmm.ConstantPHForce()
    ref_pka = 4.25
    temperature = 300.0
    lam_val = 0.5
    cph.setPH(3.0)
    cph.setTemperature(temperature)
    cph.setUseChargeConstraints(False)

    gtype = cph.addGroupType("GLU", 1, [0.0])
    cph.setGroupTypeStateParameters(gtype, 0, [0.0], ref_pka, [0.0])
    cph.addSite(gtype, [0], [lam_val], barrier=5.0)
    system.addForce(cph)

    integrator = openmm.VerletIntegrator(0.001)
    context = openmm.Context(system, integrator, make_platform(platform_name))
    context.setPositions([openmm.Vec3(0.0, 0.0, 0.0)])

    dwp = to_array(openmm.ConstantPHForce.computeDwpParameters(5.0))
    st, a = float(dwp[4]), float(dwp[6])
    tol = 1e-6 if not is_single_precision_platform(platform_name) else 1e-4

    # Evaluate at pH = 3.0 < pKa = 4.25
    context.getState(getForces=True, getEnergy=True)
    _, e_ph_low, _ = unwrap(cph.getLambdaPotentialEnergies(context), unit.kilojoules_per_mole)
    _, _, d_ph_low, _ = [to_array(x) for x in cph.getDvdlComponents(context)]

    exp_e_low = _reference_ph_potential(lam_val, st, a, 3.0, ref_pka, temperature)
    exp_d_low = _reference_ph_dvdl(lam_val, st, a, 3.0, ref_pka, temperature)
    assert e_ph_low > 0.0 and d_ph_low[0] > 0.0
    assert abs(e_ph_low - exp_e_low) < tol
    assert abs(d_ph_low[0] - exp_d_low) < tol

    # Switch pH to 8.0 > pKa = 4.25 in existing Context
    cph.setPH(8.0)
    cph.updateParametersInContext(context)
    context.getState(getForces=True, getEnergy=True)
    _, e_ph_high, _ = unwrap(cph.getLambdaPotentialEnergies(context), unit.kilojoules_per_mole)
    _, _, d_ph_high, _ = [to_array(x) for x in cph.getDvdlComponents(context)]

    exp_e_high = _reference_ph_potential(lam_val, st, a, 8.0, ref_pka, temperature)
    exp_d_high = _reference_ph_dvdl(lam_val, st, a, 8.0, ref_pka, temperature)
    assert e_ph_high < 0.0 and d_ph_high[0] < 0.0
    assert abs(e_ph_high - exp_e_high) < tol
    assert abs(d_ph_high[0] - exp_d_high) < tol
