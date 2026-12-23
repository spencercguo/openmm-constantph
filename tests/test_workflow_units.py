"""Pure-Python unit tests for the ``omm_cph`` workflow package.

These tests use synthetic data and lightweight pure-Python mocks, so they run
without requiring the compiled OpenMM C++ ``ConstantPHForce`` extension.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from omm_cph import (
    ConstantPHBuilder,
    ConstantPHSimulation,
    CoordPHSpec,
    LambdaReporter,
    PHReplicaExchange,
    compute_multisite_populations,
    compute_protonation_fraction,
    default_amber14sb_library,
    default_charmm36m_library,
    evaluate_1d_dvdl,
    evaluate_1d_potential,
    evaluate_ph_potential,
    fit_1d_calibration_polynomial,
    fit_multisite_calibration_polynomial,
    fit_titration_curve,
    generate_simplex_grid,
    henderson_hasselbalch,
    inverse_boltzmann_refinement_1d,
    inverse_boltzmann_refinement_multisite,
    load_parameter_library,
    multisite_basis_matrix,
    power_components_basis,
    run_ti_calibration_1d,
    run_ti_calibration_multisite,
    save_parameter_library,
)


# ---------------------------------------------------------------------------
# 1. Parameter Library Net Charges, Aliases, Buffer, & JSON Roundtrip
# ---------------------------------------------------------------------------


def test_parameter_library_net_charges_and_buffer():
    """Verify exact integer net charges and Delta Q across all CHARMM36m residues."""
    lib = default_charmm36m_library()

    # 2-state acidic residues: protonated (0.0 e) -> deprotonated (-1.0 e)
    for name, expected_pka in [("ASP", 3.65), ("GLU", 4.25), ("TYR", 9.8), ("CYS", 8.55)]:
        res = lib.resolve_residue_type(name)
        assert not res.is_multisite
        assert res.num_states == 1
        assert res.net_charge(None) == pytest.approx(0.0, abs=1e-12)
        assert res.net_charge(0) == pytest.approx(-1.0, abs=1e-12)
        assert res.delta_charges()[0] == pytest.approx(-1.0, abs=1e-12)
        assert res.states[0].reference_pka == pytest.approx(expected_pka)

    # 2-state basic residue LYS: protonated (+1.0 e) -> deprotonated (0.0 e)
    lys = lib.resolve_residue_type("LYS")
    assert not lys.is_multisite
    assert lys.net_charge(None) == pytest.approx(1.0, abs=1e-12)
    assert lys.net_charge(0) == pytest.approx(0.0, abs=1e-12)
    assert lys.delta_charges()[0] == pytest.approx(-1.0, abs=1e-12)
    assert lys.states[0].reference_pka == pytest.approx(10.4)

    # 3-state multisite HIS: state0 baseline = 0, HSP = +1, HSD = 0, HSE = 0
    his = lib.resolve_residue_type("HIS")
    assert his.is_multisite
    assert his.num_states == 3
    assert his.net_charge(None) == pytest.approx(0.0, abs=1e-12)
    assert his.net_charge(0) == pytest.approx(1.0, abs=1e-12)
    assert his.net_charge(1) == pytest.approx(0.0, abs=1e-12)
    assert his.net_charge(2) == pytest.approx(0.0, abs=1e-12)
    assert his.states[0].name == "HSP"
    assert his.states[0].reference_pka is None
    assert his.states[1].name == "HSD"
    assert his.states[1].reference_pka == pytest.approx(6.92)
    assert his.states[2].name == "HSE"
    assert his.states[2].reference_pka == pytest.approx(6.53)

    # Alias lookup
    assert lib.resolve_residue_type("ASPP").name == "ASP"
    assert lib.resolve_residue_type("GLUP").name == "GLU"
    assert lib.resolve_residue_type("HSD").name == "HIS"
    assert lib.resolve_residue_type("LSN").name == "LYS"
    assert lib.resolve_residue_type("CYSD").name == "CYS"

    # Buffer parameters (Buslaev et al. 2022)
    buf = lib.buffer
    assert buf.name == "BUF"
    assert buf.mass == pytest.approx(12.011)
    assert buf.q_min == pytest.approx(-0.5)
    assert buf.q_max == pytest.approx(0.5)
    assert buf.sigma_ot == pytest.approx(0.28253)
    assert buf.epsilon_ot == pytest.approx(1.59548)
    assert buf.sigma_ht == pytest.approx(0.145)
    assert buf.epsilon_ht == pytest.approx(0.400)


def test_parameter_library_json_roundtrip(tmp_path):
    """Verify calibrated coefficients and metadata survive JSON save/load."""
    lib = default_charmm36m_library()
    new_coeffs = [1.234, -5.678, 9.012, -3.456, 7.89, -0.12, 42.0]
    lib.residues["LYS"].states[0].dvdl_coefficients = list(new_coeffs)
    lib.residues["LYS"].calibrated = True

    json_path = tmp_path / "cph_params.json"
    save_parameter_library(lib, json_path)
    loaded = load_parameter_library(json_path)

    assert loaded.forcefield_name == lib.forcefield_name
    assert loaded.residues["LYS"].calibrated is True
    assert loaded.residues["LYS"].states[0].dvdl_coefficients == pytest.approx(new_coeffs)
    assert loaded.residues["HIS"].states[0].reference_pka is None
    assert loaded.residues["HIS"].states[1].reference_pka == pytest.approx(6.92)
    assert loaded.residues["HIS"].states[2].reference_pka == pytest.approx(6.53)
    assert loaded.buffer.sigma_ot == pytest.approx(0.28253)


# ---------------------------------------------------------------------------
# 2. 1D & 2D Multisite Polynomial Basis & Calibration Fitting
# ---------------------------------------------------------------------------


def test_power_components_basis_ordering_matches_gromacs():
    """Verify exact GROMACS calcPowerComponents monomial ordering for 2D degree 3."""
    l0, l1 = 0.37, 0.41
    basis = power_components_basis([l0, l1], degree=3)
    expected = np.array([
        l0 ** 3, (l0 ** 2) * l1, l0 * (l1 ** 2), l1 ** 3,
        l0 ** 2, l0 * l1, l1 ** 2,
        l0, l1,
        1.0,
    ])
    np.testing.assert_allclose(basis, expected, rtol=1e-14, atol=1e-14)

    # multisite_basis_matrix with 3-state simplex input should automatically pop lambda_2
    grid3 = np.array([[l0, l1, 1.0 - l0 - l1], [0.2, 0.5, 0.3]])
    mat = multisite_basis_matrix(grid3, max_degree=3, num_states=3)
    assert mat.shape == (2, 10)
    np.testing.assert_allclose(mat[0], expected, rtol=1e-14, atol=1e-14)


def test_fit_1d_calibration_polynomial_exact():
    """Verify 1D degree-6 fit recovers exact coefficients to < 1e-10."""
    true_coeffs = [12.5, -45.0, 78.3, -110.2, 230.4, -180.1, 195.7]
    lam = np.linspace(0.0, 1.0, 21)
    mean_dvdl = np.polyval(true_coeffs, lam)

    fitted, rmsd, dg_profile = fit_1d_calibration_polynomial(lam, mean_dvdl, degree=6)
    assert rmsd < 1e-10
    np.testing.assert_allclose(fitted, true_coeffs, rtol=1e-10, atol=1e-10)

    # Check integrated potential V^MM(lambda) = -Delta G_elec(lambda)
    vmm = evaluate_1d_potential(lam, fitted)
    np.testing.assert_allclose(vmm, -dg_profile, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(evaluate_1d_dvdl(lam, fitted), -mean_dvdl, rtol=1e-10, atol=1e-10)


def test_fit_multisite_calibration_polynomial_conservative_exact():
    """Verify conservative 2D multisite fit recovers exact gradients to < 1e-10."""
    # Construct a 4th-order scalar potential W(l0, l1) -> 3rd-order derivatives (max_degree=3)
    A = {
        (4, 0): 12.0, (3, 1): -8.0, (2, 2): 15.0, (1, 3): -6.0, (0, 4): 10.0,
        (3, 0): -5.0, (2, 1): 9.0,  (1, 2): -7.0, (0, 3): 4.0,
        (2, 0): 6.0,  (1, 1): -3.0, (0, 2): 5.0,
        (1, 0): -2.0, (0, 1): 3.5,
    }

    def eval_dW(l0, l1):
        dw0 = sum(a * c * (l0 ** (a - 1)) * (l1 ** b) for (a, b), c in A.items() if a >= 1)
        dw1 = sum(b * c * (l0 ** a) * (l1 ** (b - 1)) for (a, b), c in A.items() if b >= 1)
        return dw0, dw1

    # Generate simplex grid (l0, l1, l2) with l0 + l1 + l2 == 1
    pts = []
    for i in range(9):
        for j in range(9 - i):
            l0 = i / 8.0
            l1 = j / 8.0
            l2 = 1.0 - l0 - l1
            pts.append([l0, l1, l2])
    grid = np.asarray(pts, dtype=np.float64)

    # Raw 3-coordinate derivatives where d_2 is nonzero offset (e.g. from arbitrary charge baseline)
    dvdl_raw = np.zeros((grid.shape[0], 3), dtype=np.float64)
    for idx, (l0, l1, l2) in enumerate(grid):
        dw0, dw1 = eval_dW(l0, l1)
        offset = 17.5 * l0 - 4.2 * l1 + 3.1
        dvdl_raw[idx, 0] = dw0 + offset
        dvdl_raw[idx, 1] = dw1 + offset
        dvdl_raw[idx, 2] = offset

    res = fit_multisite_calibration_polynomial(grid, dvdl_raw, num_states=3, max_degree=3)
    assert res.fit_rmsd < 1e-10
    assert len(res.coefficients_per_state) == 3
    assert all(c == 0.0 for c in res.coefficients_per_state[2])

    # Verify predicted derivatives match (d_0 - d_2, d_1 - d_2) at arbitrary interior point
    basis = power_components_basis([0.33, 0.41], degree=3)
    pred0 = float(np.dot(res.coefficients_per_state[0], basis))
    pred1 = float(np.dot(res.coefficients_per_state[1], basis))
    true0, true1 = eval_dW(0.33, 0.41)
    assert pred0 == pytest.approx(true0, abs=1e-10)
    assert pred1 == pytest.approx(true1, abs=1e-10)


# ---------------------------------------------------------------------------
# 3. Inverse-Boltzmann Refinement (IBR)
# ---------------------------------------------------------------------------


def test_inverse_boltzmann_refinement_recovers_perturbing_potential():
    """Verify IBR recovers a known perturbing potential and flattens PMF."""
    T = 300.0
    kT = 8.314462618e-3 * T
    # Known residual potential V_err(lam) = 6*(lam - 0.5)^2 - 3*lam + 2*lam^3
    # dV_err/dlam = 6*lam^2 + 12*lam - 9 -> Delta c = [6, 12, -9]
    true_delta_c = np.array([6.0, 12.0, -9.0])

    def v_err(lam):
        return 2.0 * (lam ** 3) + 6.0 * (lam ** 2) - 9.0 * lam

    rng = np.random.default_rng(42)
    # Rejection sampling on [0, 1] from P(lam) ~ exp(-v_err(lam) / kT)
    lam_grid = np.linspace(0.0, 1.0, 1000)
    vmax = np.min(v_err(lam_grid))
    samples = []
    while len(samples) < 120000:
        x = rng.uniform(0.0, 1.0, size=50000)
        u = rng.uniform(0.0, 1.0, size=50000)
        accept = u < np.exp(-(v_err(x) - vmax) / kT)
        samples.extend(x[accept].tolist())
    samples = np.asarray(samples[:120000])

    curr_coeffs = [1.0, 2.0, -3.0, 5.0]
    updated, flatness = inverse_boltzmann_refinement_1d(
        samples,
        temperature=T,
        current_coeffs=curr_coeffs,
        degree=3,
        n_bins=40,
        damping=1.0,
        lambda_range=(0.0, 1.0),
    )

    assert flatness > 2.0  # Original potential is non-flat
    # Expected new coeffs = curr_coeffs + [0, 6, 12, -9]
    expected = np.array([1.0, 8.0, 9.0, -4.0])
    # Compare reconstructed dV/dlam across [0.05, 0.95] to avoid finite-bin variance on individual monomials
    eval_x = np.linspace(0.05, 0.95, 50)
    dv_updated = np.polyval(updated, eval_x)
    dv_expected = np.polyval(expected, eval_x)
    assert np.sqrt(np.mean((dv_updated - dv_expected) ** 2)) < 0.25


# ---------------------------------------------------------------------------
# 4. Analysis: Protonation Fraction, Multisite Populations, & Titration Fit
# ---------------------------------------------------------------------------


def test_protonation_fraction_and_transition_counting():
    """Verify S_deprot, physical fraction, block stderr, and state-crossing count."""
    # Sequence: 4 frames prot -> 2 intermediate -> 4 frames deprot -> 1 intermediate -> 2 prot
    # Physical frames: 4 prot + 4 deprot + 2 prot = 10 out of 13; 4/10 = 0.4 deprot
    # Transitions: 0 -> 1 (once), 1 -> 0 (once) => 2 transitions total
    traj = [0.05, 0.10, 0.15, 0.18, 0.45, 0.55, 0.85, 0.90, 0.95, 0.88, 0.50, 0.12, 0.08]
    # Note: noisy wobble inside [0.2, 0.8] must NOT inflate transitions
    res = compute_protonation_fraction(traj, low_cutoff=0.2, high_cutoff=0.8, n_blocks=2)
    assert res.n_prot == 6
    assert res.n_deprot == 4
    assert res.n_total == 13
    assert res.physical_fraction == pytest.approx(10.0 / 13.0)
    assert res.deprot_fraction == pytest.approx(0.4)
    assert res.prot_fraction == pytest.approx(0.6)
    assert res.n_0_to_1 == 1
    assert res.n_1_to_0 == 1
    assert res.n_transitions == 2
    assert res.deprot_stderr > 0.0


def test_multisite_populations():
    """Verify 3-state HIS population and transition counting."""
    traj = np.array([
        [0.92, 0.04, 0.04],  # state 0 (HSP)
        [0.90, 0.05, 0.05],  # state 0
        [0.50, 0.45, 0.05],  # intermediate (ignored)
        [0.05, 0.90, 0.05],  # state 1 (HSD)
        [0.04, 0.06, 0.90],  # state 2 (HSE)
        [0.02, 0.03, 0.95],  # state 2
    ])
    res = compute_multisite_populations(traj, low_cutoff=0.2, high_cutoff=0.8, n_blocks=3)
    assert res.physical_fraction == pytest.approx(5.0 / 6.0)
    np.testing.assert_allclose(res.state_counts, [2, 1, 2])
    np.testing.assert_allclose(res.populations, [0.4, 0.2, 0.4])
    assert res.n_transitions == 2


def test_fit_titration_curve_hh_and_hill():
    """Verify Henderson-Hasselbalch and Hill pKa recovery within < 0.01 pH units."""
    pH_vals = np.array([1.5, 2.5, 3.5, 4.0, 4.25, 4.5, 5.0, 6.0, 7.0])
    true_pka = 4.25
    y_hh = henderson_hasselbalch(pH_vals, true_pka, hill_n=1.0)

    fit_hh = fit_titration_curve(pH_vals, y_hh, fix_hill_n=True)
    assert abs(fit_hh.pka - true_pka) < 1e-6
    assert fit_hh.hill_n == pytest.approx(1.0)
    assert fit_hh.r_squared > 0.999999

    # Hill curve with n = 0.82 and small synthetic noise
    true_n = 0.82
    rng = np.random.default_rng(7)
    y_hill = henderson_hasselbalch(pH_vals, true_pka, hill_n=true_n) + rng.normal(0.0, 0.002, size=pH_vals.size)
    y_hill = np.clip(y_hill, 0.001, 0.999)
    fit_hill = fit_titration_curve(pH_vals, y_hill, fix_hill_n=False)
    assert abs(fit_hill.pka - true_pka) < 0.01
    assert abs(fit_hill.hill_n - true_n) < 0.02
    assert fit_hill.r_squared > 0.999


# ---------------------------------------------------------------------------
# 5. Pure-Python Mock Tests for Builder 1-4 Discovery & LambdaReporter
# ---------------------------------------------------------------------------


@dataclass
class _MockAtom:
    index: int
    name: str


class _MockTopology:
    def __init__(self, bonds):
        self._bonds = [(_MockAtom(i, f"A{i}"), _MockAtom(j, f"A{j}")) for i, j in bonds]

    def bonds(self):
        return self._bonds


class _MockNonbondedForce:
    def __init__(self, particles, exceptions=None):
        self._particles = [list(p) for p in particles]
        self._exceptions = [list(e) for e in (exceptions or [])]

    def getNumParticles(self):
        return len(self._particles)

    def getParticleParameters(self, idx):
        return tuple(self._particles[idx])

    def setParticleParameters(self, idx, q, sig, eps):
        self._particles[idx] = [q, sig, eps]

    def getNumExceptions(self):
        return len(self._exceptions)

    def getExceptionParameters(self, idx):
        return tuple(self._exceptions[idx])

    def addException(self, p1, p2, qprod, sig, eps):
        self._exceptions.append([p1, p2, qprod, sig, eps])
        return len(self._exceptions) - 1

    def setExceptionParameters(self, idx, p1, p2, qprod, sig, eps):
        self._exceptions[idx] = [p1, p2, qprod, sig, eps]


class _MockCPHForce:
    def __init__(self):
        self.s14 = []
        self._lambdas = [0.25, 0.75]
        self._dvdl = [1.5, -2.5]

    def addScaled14Exception(self, p1, p2, scale):
        self.s14.append((p1, p2, scale))

    def getLambdas(self, ctx):
        return list(self._lambdas)

    def getDvdl(self, ctx):
        return list(self._dvdl)

    def getLambdaPotentialEnergies(self, ctx):
        return (10.0, -3.0, 2.5)


def test_discover_scaled_14_exceptions_handles_rings_and_zero_q():
    """Verify bond-distance==3 discovery excludes 1-2/1-3 ring shortcuts and keeps q=0 pairs."""
    # 5-membered ring 0-1-2-3-4-0 plus exocyclic atom 5 bonded to 4 (so 1-4: 1-4? No, 1-2-3-4 is 3 hops AND 1-0-4 is 2 hops -> 1-4 is 1-3!)
    # True 1-4 pairs involving titratable atom 5: 5-4-0-1 -> (1, 5) and 5-4-3-2 -> (2, 5)!
    bonds = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (4, 5)]
    topo = _MockTopology(bonds)
    particles = [
        (0.1, 0.3, 0.2),
        (-0.2, 0.3, 0.2),
        (0.3, 0.3, 0.2),
        (-0.4, 0.3, 0.2),
        (0.5, 0.3, 0.2),
        (0.0, 0.1, 0.0),  # dummy H with q=0, eps=0
    ]
    # Pre-seed (1, 5) with chargeProd=0, eps=0; leave (2, 5) missing so builder adds it
    nb = _MockNonbondedForce(particles, exceptions=[(1, 5, 0.0, 0.1, 0.0)])
    cph = _MockCPHForce()
    builder = ConstantPHBuilder()

    discovered = builder.discover_scaled_14_exceptions(
        topo, nb, titratable_atoms=[5], coulomb14_scale=0.8333333333, cph_force=cph
    )
    pairs = [(a, b) for a, b, _ in discovered]
    assert pairs == [(1, 5), (2, 5)]
    assert nb.getNumExceptions() == 2
    assert len(cph.s14) == 2


def test_lambda_reporter_csv_and_npz(tmp_path):
    """Verify LambdaReporter writes valid CSV and NPZ trajectories."""
    cph = _MockCPHForce()
    sim = SimpleNamespace(currentStep=100, context=object())
    state = SimpleNamespace(getTime=lambda: 0.2)

    csv_path = tmp_path / "traj.csv"
    rep_csv = LambdaReporter(csv_path, reportInterval=50, cph_force=cph, report_dvdl=True, report_energies=True)
    assert rep_csv.describeNextReport(sim) == (50, False, False, True, True)
    rep_csv.report(sim, state)
    sim.currentStep = 150
    cph._lambdas = [0.30, 0.70]
    rep_csv.report(sim, SimpleNamespace(getTime=lambda: 0.3))
    rep_csv.close()

    lines = csv_path.read_text().strip().splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("step,time_ps,lambda_0,lambda_1,dvdl_0,dvdl_1,energy_mm,energy_ph,energy_dwp")

    npz_path = tmp_path / "traj.npz"
    with LambdaReporter(npz_path, reportInterval=50, cph_force=cph, report_dvdl=True, report_energies=True) as rep_npz:
        rep_npz.report(sim, state)
    data = np.load(npz_path)
    assert data["step"][0] == 150
    np.testing.assert_allclose(data["lambdas"][0], [0.30, 0.70])
    np.testing.assert_allclose(data["dvdl"][0], [1.5, -2.5])
    assert data["energy_mm"][0] == pytest.approx(10.0)


def test_recommended_buffer_count_and_register_site():
    """Verify site registration and buffer count sizing ensure |q_buf| <= 0.5 e."""
    @dataclass
    class _MockRes:
        index: int
        name: str
        id: str
        _atoms: list
        chain: object = None

        def atoms(self):
            return self._atoms

    glu_atoms = [_MockAtom(i, n) for i, n in enumerate(["CG", "HG1", "HG2", "CD", "OE1", "OE2", "HE2"])]
    his_atoms = [
        _MockAtom(10 + i, n)
        for i, n in enumerate(["CB", "HB1", "HB2", "CG", "ND1", "HD1", "CE1", "HE1", "NE2", "HE2", "CD2", "HD2"])
    ]
    topo = SimpleNamespace(bonds=lambda: [])

    builder = ConstantPHBuilder(pH=7.0)
    for idx in range(4):
        res = _MockRes(idx, "GLU", str(idx + 1), glu_atoms)
        meta = builder.register_site_from_residue(topo, res)
        assert meta.initial_lambdas == [0.0]

    # 4 GLUs swinging from 0 to -4 e requires at least 10 buffers with default headroom=0.8
    # (|q_buf| <= 0.4 e so lam_buf stays inside [0.1, 0.9]); headroom=1.0 allows 8.
    assert builder.recommended_buffer_count() >= 10
    assert builder.recommended_buffer_count(headroom=1.0) >= 8

    his_res = _MockRes(4, "HIS", "5", his_atoms)
    his_meta = builder.register_site_from_residue(topo, his_res)
    assert his_meta.initial_lambdas == [1.0, 0.0, 0.0]


def test_run_ti_calibration_1d_with_mock_context():
    """Verify run_ti_calibration_1d orchestrates windows and fits exact polynomial."""
    true_coeffs = [-18.677, 587.47, -210.99, 225.81]

    class _MockTICPH:
        def __init__(self):
            self.cal_mode = False
            self.lam = 0.0

        def setCalibrationMode(self, flag):
            self.cal_mode = bool(flag)

        def getLambdas(self, ctx):
            return [self.lam]

        def setLambdas(self, ctx, lams):
            self.lam = float(lams[0])

        def updateParametersInContext(self, ctx):
            pass

        def getDvdlComponents(self, ctx):
            val = float(np.polyval(true_coeffs, self.lam))
            return ([val], [0.0], [0.0], [0.0])

    class _MockIntegrator:
        def step(self, n):
            pass

    class _MockContext:
        def __init__(self):
            self._integ = _MockIntegrator()

        def getIntegrator(self):
            return self._integ

        def getState(self, **kwargs):
            return None

    cph = _MockTICPH()
    lam_grid = np.linspace(0.0, 1.0, 9)
    res = run_ti_calibration_1d(
        create_context_fn=lambda l: _MockContext(),
        cph_force=cph,
        lambda_grid=lam_grid,
        equilibration_steps=10,
        production_steps=100,
        sample_interval=10,
        degree=3,
    )
    assert cph.cal_mode is True
    assert res.fit_rmsd < 1e-10
    np.testing.assert_allclose(res.coefficients, true_coeffs, rtol=1e-10, atol=1e-10)
    assert np.allclose(res.stderr_dvdl, 0.0)


def test_constant_ph_simulation_checkpoint_and_ph_series(tmp_path):
    """Verify ConstantPHSimulation checkpointing, pH-tracking multisite update, and pH series."""
    class _MockSimCPH:
        def __init__(self):
            self._pH = 7.0
            self._cal = False
            self._lams = [0.2, 0.8]
            self._vels = [0.01, -0.02]
            self.group_params = {(0, 0): ([0.5], 7.0, [0.0])}

        def getPH(self):
            return self._pH

        def setPH(self, pH):
            self._pH = float(pH)

        def isCalibrationMode(self):
            return self._cal

        def setCalibrationMode(self, flag):
            self._cal = bool(flag)

        def getGroupTypeStateParameters(self, t, s):
            return self.group_params[(t, s)]

        def setGroupTypeStateParameters(self, t, s, q, pka, coeffs):
            self.group_params[(t, s)] = (list(q), float(pka), list(coeffs))

        def updateParametersInContext(self, ctx):
            pass

        def getLambdas(self, ctx):
            return list(self._lams)

        def setLambdas(self, ctx, lams):
            self._lams = [float(x) for x in lams]

        def getLambdaVelocities(self, ctx):
            return list(self._vels)

        def setLambdaVelocities(self, ctx, vels):
            self._vels = [float(x) for x in vels]

    class _MockSimContext:
        def __init__(self):
            self._chk = b"CARTESIAN_BYTES"

        def createCheckpoint(self):
            return self._chk

        def loadCheckpoint(self, data):
            self._chk = data

    class _MockSimObj:
        def __init__(self):
            self.context = _MockSimContext()
            self.topology = None
            self.system = None
            self.integrator = None
            self.reporters = []
            self.currentStep = 42

        def step(self, n):
            self.currentStep += int(n)

    cph = _MockSimCPH()
    sim_wrap = ConstantPHSimulation.from_simulation(
        _MockSimObj(), cph, multisite_ph_tracking_states=[(0, 0)]
    )
    sim_wrap.set_pH(5.5)
    assert cph.getPH() == pytest.approx(5.5)
    assert cph.group_params[(0, 0)][1] == pytest.approx(5.5)

    chk_path = tmp_path / "cph_ckpt.zip"
    sim_wrap.save_checkpoint(chk_path)

    sim_wrap.set_pH(8.0)
    sim_wrap.set_lambdas([0.9, 0.1])
    sim_wrap.set_lambda_velocities([0.0, 0.0])
    sim_wrap.simulation.currentStep = 999

    sim_wrap.load_checkpoint(chk_path)
    assert sim_wrap.pH == pytest.approx(5.5)
    assert cph.group_params[(0, 0)][1] == pytest.approx(5.5)
    assert sim_wrap.simulation.currentStep == 42
    np.testing.assert_allclose(sim_wrap.get_lambdas(), [0.2, 0.8])
    np.testing.assert_allclose(sim_wrap.get_lambda_velocities(), [0.01, -0.02])

    series = sim_wrap.run_ph_series([4.0, 7.0], steps_per_ph=20, report_interval=10, output_dir=tmp_path)
    assert set(series.keys()) == {4.0, 7.0}
    assert series[4.0].shape == (2, 2)
    assert (tmp_path / "lambdas_pH_4.00.npy").exists()


def test_simplex_grid_and_multisite_ti_and_ibr():
    """Verify generate_simplex_grid, constrained multisite TI, and 2D multisite IBR."""
    grid = generate_simplex_grid(num_states=3, step=0.2)
    assert grid.shape == (21, 3)
    np.testing.assert_allclose(np.sum(grid, axis=1), 1.0, atol=1e-12)
    assert np.all(grid >= -1e-12)

    # Exact cubic scalar potential W(x, y) = 4 x^3 - 2 x^2 y + 3 x y^2 - 5 y^3 + 7 x^2 - 6 x y + 2 y^2 + 12 x - 9 y
    # plus a residual buffer derivative to verify buffer coupling projection
    def grad_w(x: float, y: float) -> tuple[float, float]:
        dw_dx = 12.0 * x**2 - 4.0 * x * y + 3.0 * y**2 + 14.0 * x - 6.0 * y + 12.0
        dw_dy = -2.0 * x**2 + 6.0 * x * y - 15.0 * y**2 - 6.0 * x + 4.0 * y - 9.0
        return dw_dx, dw_dy

    buf_slope = [-0.25, 0.0, 0.0]  # HSP(+1) -> M=4 buffers

    class _MockMSCPH:
        def __init__(self):
            self.lams = [1.0, 0.0, 0.0, 0.25]
            self.cal = False

        def setCalibrationMode(self, flag):
            self.cal = bool(flag)

        def getLambdas(self, ctx):
            return list(self.lams)

        def setLambdas(self, ctx, vals):
            self.lams = [float(v) for v in vals]

        def updateParametersInContext(self, ctx):
            pass

        def getDvdlComponents(self, ctx):
            x, y, z, lbuf = self.lams
            gx, gy = grad_w(x, y)
            # Raw elec derivatives minus buffer residual so effective constrained derivative == (gx, gy)
            buf_elec = 8.0 * lbuf
            buf_mm = -2.0 * lbuf
            buf_res = buf_elec + buf_mm
            d0 = gx - buf_slope[0] * buf_res
            d1 = gy
            d2 = 0.0
            return ([d0, d1, d2, buf_elec], [0.0, 0.0, 0.0, buf_mm], [0.0] * 4, [0.0] * 4)

    class _MockCtx:
        def getIntegrator(self):
            return SimpleNamespace(step=lambda n: None)

        def getState(self, **kwargs):
            return None

    cph = _MockMSCPH()
    ms_res = run_ti_calibration_multisite(
        create_context_fn=lambda lvec: _MockCtx(),
        cph_force=cph,
        lambda_grid=grid,
        equilibration_steps=2,
        production_steps=20,
        sample_interval=5,
        max_degree=2,
        coord_offset=0,
        buffer_coord_index=3,
        buffer_coupling_slopes=buf_slope,
        buffer_lambda_at_zero=0.5,
        include_buffer_residual=True,
    )
    assert ms_res.fit_rmsd < 1e-10
    assert ms_res.stderr_dvdl is not None and ms_res.stderr_dvdl.shape == (21, 3)

    # Verify predicted derivatives match (gx, gy) on independent test simplex points
    B = multisite_basis_matrix(grid, max_degree=2, num_states=3)
    pred_0 = B @ np.asarray(ms_res.coefficients_per_state[0])
    pred_1 = B @ np.asarray(ms_res.coefficients_per_state[1])
    for i, (x, y, _) in enumerate(grid):
        gx, gy = grad_w(x, y)
        assert pred_0[i] == pytest.approx(gx, abs=1e-9)
        assert pred_1[i] == pytest.approx(gy, abs=1e-9)

    # Verify inverse_boltzmann_refinement_multisite recovers a quadratic 2D residual potential
    rng = np.random.default_rng(77)
    temperature = 300.0
    kT = 8.314462618e-3 * temperature
    # W_err(x, y) = 2.0 x^2 - 1.5 x y + 1.0 y^2 - 0.8 x + 0.6 y
    # Sample from simplex by rejection sampling
    pts = []
    total_pts = 0
    while total_pts < 250000:
        cand = rng.uniform(0.0, 1.0, size=(30000, 2))
        cand = cand[cand[:, 0] + cand[:, 1] <= 1.0]
        w = 2.0 * cand[:, 0]**2 - 1.5 * cand[:, 0] * cand[:, 1] + 1.0 * cand[:, 1]**2 - 0.8 * cand[:, 0] + 0.6 * cand[:, 1]
        w -= np.min(w)
        acc = rng.uniform(0.0, 1.0, size=w.shape[0]) < np.exp(-w / kT)
        kept = cand[acc]
        pts.append(kept)
        total_pts += kept.shape[0]
    xy = np.vstack(pts)[:250000]
    samples_3d = np.column_stack([xy[:, 0], xy[:, 1], 1.0 - xy[:, 0] - xy[:, 1]])

    updated, flat_err = inverse_boltzmann_refinement_multisite(
        lambda_samples=samples_3d,
        temperature=temperature,
        current_coeffs_per_state=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        max_degree=1,
        n_bins_per_axis=15,
        damping=1.0,
        min_counts=30,
        subtract_dwp_walls=False,
        lambda_bounds=(0.0, 1.0),
    )
    assert flat_err > 0.5
    # Exact derivatives in degree-1 order [(1,0), (0,1), (0,0)]:
    # dW/dx = 4.0 x - 1.5 y - 0.8; dW/dy = -1.5 x + 2.0 y + 0.6
    np.testing.assert_allclose(updated[0], [4.0, -1.5, -0.8], atol=0.35)
    np.testing.assert_allclose(updated[1], [-1.5, 2.0, 0.6], atol=0.35)
    np.testing.assert_allclose(updated[2], [0.0, 0.0, 0.0], atol=1e-12)


def test_amber14sb_library_charges_and_14_scale():
    """Verify Amber ff14SB sidechain-only charges, Delta Q=-1, aliases, barriers, 1/1.2 1-4 scale, and seed."""
    from pathlib import Path

    lib = default_amber14sb_library()
    assert lib.forcefield_name == "Amber14SB"
    assert lib.coulomb14_scale == pytest.approx(1.0 / 1.2, abs=1e-12)

    backbone_atoms = {"N", "H", "CA", "HA", "C", "O"}

    for rname, pka_exp in [
        ("ASP", 3.65),
        ("GLU", 4.25),
        ("LYS", 10.4),
        ("TYR", 9.8),
        ("CYS", 8.55),
    ]:
        rt = lib.resolve_residue_type(rname)
        assert not (set(rt.atom_names) & backbone_atoms), f"{rname} should exclude backbone atoms"
        assert rt.delta_charges()[0] == pytest.approx(-1.0, abs=1e-6)
        assert rt.states[0].reference_pka == pytest.approx(pka_exp)

    # Check Amber TYR phenolate symmetry and zeroed HH dummy charge
    tyr = lib.resolve_residue_type("TYM")
    assert tyr.name == "TYR"
    q1_tyr = tyr.states[0].charges
    assert q1_tyr["HH"] == pytest.approx(0.0)
    assert q1_tyr["CD1"] == pytest.approx(q1_tyr["CD2"])
    assert q1_tyr["HD1"] == pytest.approx(q1_tyr["HD2"])
    assert q1_tyr["CE1"] == pytest.approx(q1_tyr["CE2"])
    assert q1_tyr["HE1"] == pytest.approx(q1_tyr["HE2"])

    his = lib.resolve_residue_type("HIP")
    assert his.name == "HIS" and his.is_multisite
    assert not (set(his.atom_names) & backbone_atoms), "HIS should exclude backbone atoms"
    assert his.default_barrier == pytest.approx(2.5)
    assert his.net_charge(1) - his.net_charge(0) == pytest.approx(-1.0, abs=1e-6)
    assert his.net_charge(2) - his.net_charge(0) == pytest.approx(-1.0, abs=1e-6)
    assert his.net_charge(1) == pytest.approx(his.net_charge(2), abs=1e-6)
    assert his.states[1].reference_pka == pytest.approx(6.92)
    assert his.states[2].reference_pka == pytest.approx(6.53)

    # Alias checks across Amber naming conventions
    for alias, canon in [
        ("ASH", "ASP"), ("GLH", "GLU"), ("HIP", "HIS"), ("HID", "HIS"),
        ("HIE", "HIS"), ("LYN", "LYS"), ("CYM", "CYS"), ("TYM", "TYR"), ("TYD", "TYR"),
    ]:
        assert lib.resolve_residue_type(alias).name == canon

    # Verify bundled BUF+ASP+TYR+GLU+LYS+CYS seed matches sidechain-only atom lists
    seed_path = Path(__file__).resolve().parent.parent / "omm_cph" / "data" / "amber14sb_tip3p_seed.json"
    seed = load_parameter_library(seed_path)
    assert seed.buffer.calibrated is True
    assert len(seed.buffer.dvdl_coefficients) > 1
    for rname in ("ASP", "TYR", "GLU", "LYS", "CYS"):
        assert seed.residues[rname].calibrated is True
        assert len(seed.residues[rname].states[0].dvdl_coefficients) > 1
        assert seed.residues[rname].atom_names == lib.residues[rname].atom_names
    assert seed.residues["HIS"].calibrated is False
    assert seed.residues["HIS"].atom_names == lib.residues["HIS"].atom_names


def test_apply_validation_pka_offset():
    """Verify 1D and multisite post-validation linear-offset polish shifts V^MM in the exact direction."""
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from calibrate_compound import apply_validation_pka_offset
    from omm_cph.calibration import evaluate_1d_potential

    lib = default_amber14sb_library()
    kT_ln10 = 8.31446261815324e-3 * 300.0 * math.log(10.0)

    # 1D: pka_error = -1.0 (too deprotonated) -> delta_c < 0 -> V^MM(1) rises by +kT*ln(10)
    asp = lib.resolve_residue_type("ASP")
    asp.states[0].dvdl_coefficients = [10.0, -5.0, 20.0]
    v_before = float(evaluate_1d_potential(np.array([1.0]), asp.states[0].dvdl_coefficients)[0])
    dc = apply_validation_pka_offset(asp, pka_error=-1.0, temperature=300.0, damping=1.0)
    v_after = float(evaluate_1d_potential(np.array([1.0]), asp.states[0].dvdl_coefficients)[0])
    assert dc == pytest.approx(-kT_ln10, rel=1e-9)
    assert v_after - v_before == pytest.approx(+kT_ln10, rel=1e-9)
    # Higher-degree coefficients are untouched
    assert asp.states[0].dvdl_coefficients[:2] == [10.0, -5.0]

    # Multisite (HIS): pka_error = -0.8 (too deprotonated -> HIP too high) -> delta_0 > 0 -> V^MM(HIP) drops
    his = lib.resolve_residue_type("HIS")
    his.states[0].dvdl_coefficients = [1.0, 2.0, 3.0]
    his.states[1].dvdl_coefficients = [4.0, 5.0, 6.0]
    his.states[2].dvdl_coefficients = [0.0, 0.0, 0.0]
    d0 = apply_validation_pka_offset(his, pka_error=-0.8, temperature=300.0, damping=0.85)
    assert d0 == pytest.approx(+0.85 * 0.8 * kT_ln10, rel=1e-9)
    assert his.states[0].dvdl_coefficients[-1] == pytest.approx(3.0 + d0, rel=1e-9)
    # HID and HIE coefficients are untouched (tautomer ratio preserved)
    assert his.states[1].dvdl_coefficients == [4.0, 5.0, 6.0]
    assert his.states[2].dvdl_coefficients == [0.0, 0.0, 0.0]


def test_compute_bracketed_polish_step_prevents_oscillation():
    """Verify bracketed secant polish stays strictly inside opposite-sign brackets."""
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from calibrate_compound import compute_bracketed_polish_step

    lib = default_amber14sb_library()
    his = lib.resolve_residue_type("HIS")
    kT_ln10 = 8.31446261815324e-3 * 300.0 * math.log(10.0)

    # Round 1 (single sign): damped theoretical step (-0.65 * kT*ln10 * err)
    dc1, strat1 = compute_bracketed_polish_step(his, [(262.535, +0.312)], temperature=300.0, round_index=1)
    assert strat1 == "damping=0.65"
    assert dc1 == pytest.approx(-0.65 * kT_ln10 * 0.312, rel=1e-9)

    # Round 2 (sign flip, replicating the H100 HIS run): must stay strictly inside (261.014, 262.535)
    dc2, strat2 = compute_bracketed_polish_step(
        his, [(262.535, +0.312), (261.014, -0.565)], temperature=300.0, round_index=2
    )
    assert strat2.startswith("bracketed-secant")
    target_c0 = 261.014 + dc2
    assert 261.014 < target_c0 < 262.535
    # Clamped alpha=0.565/(0.565+0.312) ~ 0.644 -> target ~ 261.994
    assert target_c0 == pytest.approx(261.014 + (0.565 / (0.565 + 0.312)) * (262.535 - 261.014), rel=1e-6)

    # Extreme noisy sign flip: alpha clamped to [0.25, 0.75] so it never pins to an endpoint
    dc3, strat3 = compute_bracketed_polish_step(
        his, [(262.5, +0.05), (261.0, -5.0)], temperature=300.0, round_index=2
    )
    assert strat3 == "bracketed-secant(alpha=0.75)"
    assert 261.0 + dc3 == pytest.approx(261.0 + 0.75 * 1.5, rel=1e-9)


def test_calibrated_charmm36m_library_loads_all_residues():
    """Verify bundled calibrated CHARMM36m + TIP3P library has calibrated BUF + 6 residues."""
    from omm_cph import calibrated_charmm36m_library

    lib = calibrated_charmm36m_library()
    assert lib.buffer.calibrated is True
    assert len(lib.buffer.dvdl_coefficients) >= 4
    for rname in ("ASP", "GLU", "HIS", "LYS", "TYR", "CYS"):
        rt = lib.resolve_residue_type(rname)
        assert rt.calibrated is True
        if rt.is_multisite:
            assert len(rt.states) == 3
            assert len(rt.states[0].dvdl_coefficients) == 10
            assert len(rt.states[1].dvdl_coefficients) == 10
            assert all(c == 0.0 for c in rt.states[2].dvdl_coefficients)
        else:
            assert len(rt.states[0].dvdl_coefficients) >= 4


def test_ph_replica_exchange_detailed_balance_and_demux(tmp_path):
    """Verify PHReplicaExchange satisfies exact Metropolis swaps and recovers Henderson-Hasselbalch."""
    import openmm

    # 1. Exact V^pH parity against OpenMM ConstantPHForce::getLambdaPotentialEnergies
    dwp = openmm.ConstantPHForce.computeDwpParameters(5.0)
    spec = CoordPHSpec(coord_index=0, ref_pka=4.0, st=float(dwp[4]), a=float(dwp[6]), is_buffer=False)
    sys = openmm.System()
    sys.addParticle(12.0)
    nb = openmm.NonbondedForce()
    nb.addParticle(0.0, 0.3, 0.0)
    sys.addForce(nb)
    cph = openmm.ConstantPHForce()
    cph.setPH(5.0)
    cph.setTemperature(300.0)
    cph.setUseChargeConstraints(False)
    g = cph.addGroupType("ASP", 1, [0.0])
    cph.setGroupTypeStateParameters(g, 0, [0.0], 4.0, [0.0])
    cph.addSite(g, [0], [0.5], 5.0, -1, False, 1)
    sys.addForce(cph)
    ctx = openmm.Context(sys, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions([openmm.Vec3(0, 0, 0)])
    for ph_test in [2.5, 4.0, 5.5]:
        cph.setPH(ph_test)
        cph.updateParametersInContext(ctx)
        for lam_test in [0.0, 0.25, 0.5, 0.75, 1.0]:
            cph.setLambdas(ctx, [lam_test])
            ctx.getState(getEnergy=True)
            e_ph_openmm = cph.getLambdaPotentialEnergies(ctx)[1]._value
            e_ph_py = evaluate_ph_potential([lam_test], ph_test, [spec], 300.0)
            assert e_ph_py == pytest.approx(e_ph_openmm, abs=1e-10)

    # 2. Synthetic Boltzmann replicas: exact Metropolis exchange preserves HH equilibrium
    pH_ladder = [3.0, 4.0, 5.0]
    kT = 8.314462618e-3 * 300.0

    class _MockBoltzmannReplica:
        def __init__(self, seed):
            self.pH = 4.0
            self.lam = 0.0
            self.rng = np.random.default_rng(seed)

        def set_pH(self, ph):
            self.pH = float(ph)

        def get_lambdas(self):
            return np.array([self.lam], dtype=np.float64)

        def run_production(self, steps):
            # Local Metropolis move between lam=0.0 and lam=1.0 under V^pH
            for _ in range(steps):
                cand = 1.0 - self.lam
                u_old = evaluate_ph_potential([self.lam], self.pH, [spec], 300.0)
                u_new = evaluate_ph_potential([cand], self.pH, [spec], 300.0)
                if u_new <= u_old or self.rng.random() < math.exp(-(u_new - u_old) / kT):
                    self.lam = cand

    replicas = [_MockBoltzmannReplica(100 + i) for i in range(len(pH_ladder))]
    remd = PHReplicaExchange(
        replicas=replicas,
        pH_values=pH_ladder,
        temperature=300.0,
        coord_specs=[spec],
        seed=42,
    )
    res = remd.run(n_cycles=600, steps_per_cycle=5, equilibration_cycles=50, output_dir=tmp_path)
    assert res.replica_ph_history.shape == (600, 3)
    assert np.all(res.acceptance_rates > 0.15)
    assert (tmp_path / "remd_diagnostics.npz").exists()

    s_vals = [compute_protonation_fraction(res.trajectories_by_ph[ph][:, 0]).deprot_fraction for ph in pH_ladder]
    expected = [henderson_hasselbalch(ph, 4.0) for ph in pH_ladder]
    np.testing.assert_allclose(s_vals, expected, atol=0.06)


def test_multisite_ibr_barycentric_symmetry_and_degree_preservation():
    """Verify 3-state barycentric IBR treats all 3 corners symmetrically and preserves higher-degree TI terms."""
    rng = np.random.default_rng(123)
    # Uniform samples over the 2-simplex: Dirichlet(1, 1, 1)
    samples = rng.dirichlet([1.0, 1.0, 1.0], size=120000)

    # Start with degree-3 TI coefficients (10 terms) and refine with lower max_degree=2
    ti_c0 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    ti_c1 = [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0, -9.0, -10.0]
    ti_c2 = [0.0] * 10
    updated, flatness = inverse_boltzmann_refinement_multisite(
        lambda_samples=samples,
        temperature=300.0,
        current_coeffs_per_state=[ti_c0, ti_c1, ti_c2],
        max_degree=2,
        n_bins_per_axis=10,
        damping=0.5,
        min_counts=10,
        subtract_dwp_walls=False,
        lambda_bounds=(0.0, 1.0),
    )
    # Degree-3 output shape preserved (10 terms) and degree-3 leading terms untouched
    assert len(updated[0]) == 10 and len(updated[1]) == 10 and len(updated[2]) == 10
    np.testing.assert_allclose(updated[0][:4], ti_c0[:4], atol=1e-12)
    np.testing.assert_allclose(updated[1][:4], ti_c1[:4], atol=1e-12)
    assert all(v == 0.0 for v in updated[2])
    # Flat uniform simplex should have small flatness error and near-zero residual derivative across the simplex
    assert flatness < 0.8
    grid = generate_simplex_grid(num_states=3, step=0.1)
    B = multisite_basis_matrix(grid, max_degree=3, num_states=3)
    dv0_diff = B @ (np.asarray(updated[0]) - np.asarray(ti_c0))
    dv1_diff = B @ (np.asarray(updated[1]) - np.asarray(ti_c1))
    assert float(np.sqrt(np.mean(dv0_diff ** 2))) < 0.25
    assert float(np.sqrt(np.mean(dv1_diff ** 2))) < 0.25

    # Exact permutation symmetry: permuting (l0, l1, l2) -> (l1, l2, l0) gives identical flatness to 1e-12
    _, flatness_perm = inverse_boltzmann_refinement_multisite(
        lambda_samples=samples[:, [1, 2, 0]],
        temperature=300.0,
        current_coeffs_per_state=[[0.0], [0.0], [0.0]],
        max_degree=2,
        n_bins_per_axis=10,
        damping=0.5,
        min_counts=10,
        subtract_dwp_walls=False,
        lambda_bounds=(0.0, 1.0),
    )
    assert flatness_perm == pytest.approx(flatness, abs=1e-12)


def test_builder_pdb_v3_atom_aliasing_and_default_his_barrier():
    """Verify ConstantPHBuilder maps PDB v3/OpenMM Modeller H names and uses HIS default_barrier=2.5."""
    @dataclass
    class _MockRes:
        index: int
        name: str
        id: str
        _atoms: list
        chain: object = None

        def atoms(self):
            return self._atoms

    topo = SimpleNamespace(bonds=lambda: [])
    builder = ConstantPHBuilder(pH=7.0)

    # PDB v3 naming produced by OpenMM Modeller.addHydrogens: HB2/HB3, HG2/HG3, HE2/HE3, HG
    asp = _MockRes(0, "ASP", "1", [_MockAtom(i, n) for i, n in enumerate(["CB", "HB2", "HB3", "CG", "OD1", "OD2", "HD2"])])
    glu = _MockRes(1, "GLU", "2", [_MockAtom(10 + i, n) for i, n in enumerate(["CG", "HG2", "HG3", "CD", "OE1", "OE2", "HE2"])])
    his = _MockRes(2, "HIS", "3", [_MockAtom(20 + i, n) for i, n in enumerate(["CB", "HB2", "HB3", "CG", "ND1", "HD1", "CE1", "HE1", "NE2", "HE2", "CD2", "HD2"])])
    lys = _MockRes(3, "LYS", "4", [_MockAtom(40 + i, n) for i, n in enumerate(["CE", "HE2", "HE3", "NZ", "HZ1", "HZ2", "HZ3"])])
    cys = _MockRes(4, "CYS", "5", [_MockAtom(50 + i, n) for i, n in enumerate(["CB", "HB2", "HB3", "SG", "HG"])])

    s_asp = builder.register_site_from_residue(topo, asp)
    s_glu = builder.register_site_from_residue(topo, glu)
    s_his = builder.register_site_from_residue(topo, his)
    s_lys = builder.register_site_from_residue(topo, lys)
    s_cys = builder.register_site_from_residue(topo, cys)

    assert s_asp.atom_names == ["CB", "HB2", "HB3", "CG", "OD1", "OD2", "HD2"]
    assert s_glu.atom_names == ["CG", "HG2", "HG3", "CD", "OE1", "OE2", "HE2"]
    assert s_lys.atom_names == ["CE", "HE2", "HE3", "NZ", "HZ1", "HZ2", "HZ3"]
    assert s_cys.atom_names == ["CB", "HB2", "HB3", "SG", "HG"]
    assert s_asp.barrier == pytest.approx(5.0)
    assert s_his.barrier == pytest.approx(2.5)
    # Ensure no duplicate particle index mapping in any site
    for s in (s_asp, s_glu, s_his, s_lys, s_cys):
        assert len(set(s.particle_indices)) == len(s.particle_indices)


def test_add_missing_terminal_oxt_multichain_and_charmm36():
    """Verify _add_missing_terminal_oxt repairs missing C-terminal OXT without disturbing capped/complete chains."""
    import openmm
    import openmm.app as app
    import openmm.unit as unit
    from scripts.benchmark_protein_pka import _add_missing_terminal_oxt

    # Build a 2-chain topology: Chain A (GLY-GLY missing OXT), Chain B (GLY with OXT already present)
    top = app.Topology()
    pos: list[openmm.Vec3] = []

    def _add_gly(chain, res_id: str, x0: float, with_oxt: bool = False):
        res = top.addResidue("GLY", chain, res_id)
        n = top.addAtom("N", app.Element.getBySymbol("N"), res)
        ca = top.addAtom("CA", app.Element.getBySymbol("C"), res)
        c = top.addAtom("C", app.Element.getBySymbol("C"), res)
        o = top.addAtom("O", app.Element.getBySymbol("O"), res)
        pos.extend([
            openmm.Vec3(x0, 0.0, 0.0),
            openmm.Vec3(x0 + 0.145, 0.0, 0.0),
            openmm.Vec3(x0 + 0.220, 0.130, 0.0),
            openmm.Vec3(x0 + 0.160, 0.238, 0.0),
        ])
        top.addBond(n, ca)
        top.addBond(ca, c)
        top.addBond(c, o)
        if with_oxt:
            oxt = top.addAtom("OXT", app.Element.getBySymbol("O"), res)
            pos.append(openmm.Vec3(x0 + 0.345, 0.130, 0.0))
            top.addBond(c, oxt)
        return n, c

    ch_a = top.addChain("A")
    _, c1 = _add_gly(ch_a, "1", 0.0, with_oxt=False)
    n2, _ = _add_gly(ch_a, "2", 0.35, with_oxt=False)
    top.addBond(c1, n2)

    ch_b = top.addChain("B")
    _add_gly(ch_b, "1", 2.0, with_oxt=True)

    modeller = app.Modeller(top, pos * unit.nanometer)
    fixed, n_added = _add_missing_terminal_oxt(modeller)
    assert n_added == 1
    assert fixed.topology.getNumAtoms() == top.getNumAtoms() + 1
    assert len(fixed.positions) == fixed.topology.getNumAtoms()

    # Chain A residue 2 should now have OXT at ~0.125 nm from C; Chain B stays unchanged
    chains = list(fixed.topology.chains())
    a_last = list(chains[0].residues())[-1]
    a_atoms = {a.name: a for a in a_last.atoms()}
    assert "OXT" in a_atoms
    pos_nm = np.asarray(fixed.positions.value_in_unit(unit.nanometer))
    dist_c_oxt = float(np.linalg.norm(pos_nm[a_atoms["OXT"].index] - pos_nm[a_atoms["C"].index]))
    assert dist_c_oxt == pytest.approx(0.125, abs=1e-4)

    # Chain B atoms stayed at x >= 2.0 nm (no position/atom misalignment across chains)
    b_res = list(chains[1].residues())[0]
    for a in b_res.atoms():
        assert pos_nm[a.index][0] >= 1.9

    # Calling a second time is a no-op
    fixed2, n_added2 = _add_missing_terminal_oxt(fixed)
    assert n_added2 == 0
    assert fixed2 is fixed

    # CHARMM36 addHydrogens must now match CTER cleanly on both chains
    ff = app.ForceField("charmm36.xml")
    fixed.addHydrogens(ff, pH=7.0)
    system = ff.createSystem(fixed.topology)
    assert system.getNumParticles() == fixed.topology.getNumAtoms()


def test_calibrated_amber14sb_library_roundtrip_and_missing(tmp_path):
    """Verify calibrated_amber14sb_library raises when missing and roundtrips JSON cleanly."""
    from omm_cph import calibrated_amber14sb_library

    with pytest.raises(FileNotFoundError, match="calibrate_compound.py"):
        calibrated_amber14sb_library(tmp_path / "missing_amber14sb.json")

    lib = default_amber14sb_library()
    lib.residues["TYR"].states[0].dvdl_coefficients = [1.0, -2.0, 3.0]
    lib.residues["TYR"].calibrated = True
    out = tmp_path / "amber14sb_tip3p_calibrated.json"
    save_parameter_library(lib, out)

    loaded = calibrated_amber14sb_library(out)
    assert loaded.forcefield_name == "Amber14SB"
    assert loaded.coulomb14_scale == pytest.approx(1.0 / 1.2, abs=1e-12)
    assert loaded.residues["TYR"].calibrated is True
    assert loaded.residues["TYR"].states[0].dvdl_coefficients == pytest.approx([1.0, -2.0, 3.0])
    assert loaded.residues["HIS"].default_barrier == pytest.approx(2.5)


def test_builder_amide_h_aliasing():
    """Verify ConstantPHBuilder aliases backbone amide H <-> HN safely."""
    @dataclass
    class _MockRes:
        index: int
        name: str
        id: str
        _atoms: list
        chain: object = None

        def atoms(self):
            return self._atoms

    # Custom library/template requesting "H" against a CHARMM-named residue with "HN"
    asp_charmm_hn = _MockRes(
        0, "ASP", "1",
        [_MockAtom(i, n) for i, n in enumerate(["N", "HN", "CA", "HA", "CB", "HB2", "HB3", "CG", "OD1", "OD2", "HD2", "C", "O"])],
    )
    resolved, indices, missing = ConstantPHBuilder._resolve_residue_atoms(
        asp_charmm_hn, ["N", "H", "CA", "HA", "CB", "HB2", "HB3", "CG", "OD1", "OD2", "HD2", "C", "O"]
    )
    assert not missing
    assert "HN" in resolved
    assert len(set(indices)) == len(indices)

    # Reverse direction: template requesting "HN" against an Amber-named residue with "H"
    asp_amber_h = _MockRes(
        1, "ASP", "2",
        [_MockAtom(i, n) for i, n in enumerate(["N", "H", "CA", "HA", "CB", "HB2", "HB3", "CG", "OD1", "OD2", "HD2", "C", "O"])],
    )
    resolved_r, indices_r, missing_r = ConstantPHBuilder._resolve_residue_atoms(
        asp_amber_h, ["N", "HN", "CA", "HA", "CB", "HB2", "HB3", "CG", "OD1", "OD2", "HD2", "C", "O"]
    )
    assert not missing_r
    assert "H" in resolved_r
    assert len(set(indices_r)) == len(indices_r)


def test_amber14sb_capped_models_and_buffer_box():
    """Verify Amber ff14SB ACE-X-(NME|NHE) builders, BUF box, and ConstantPHBuilder neutrality."""
    import openmm.unit as unit
    from omm_cph import build_buffer_calibration_box, build_capped_amino_acid

    lib = default_amber14sb_library()
    for rname, expected_mid in [
        ("ASP", "ASH"), ("GLU", "GLH"), ("HIS", "HIP"),
        ("LYS", "LYS"), ("TYR", "TYR"), ("CYS", "CYS"),
    ]:
        mod, sys, nb = build_capped_amino_acid(
            rname, cap="NME", box_nm=2.2, nonbonded_cutoff_nm=0.8, forcefield="amber14sb"
        )
        assert not nb.getUseSwitchingFunction()
        solute_res = [r for r in mod.topology.residues() if r.name != "HOH"]
        assert [r.name for r in solute_res] == ["ACE", expected_mid, "NME"]

        builder = ConstantPHBuilder(library=lib, pH=7.0, use_charge_constraints=True, use_multisite_constraints=True)
        builder.register_site_from_residue(mod.topology, solute_res[1], type_name=rname)
        if rname in ("ASP", "GLU"):
            assert builder.lower_carboxyl_dihedral_barriers(sys, mod.topology, target_barrier_kj=2.0) > 0
        builder.add_buffer_particles(mod, mod.positions, sys, nb, n_buffers=4, min_solute_distance_nm=0.4)
        cph, _ = builder.build_constant_ph_force(sys, mod.topology, nb, coulomb14_scale=None)
        assert cph.getNumScaled14Exceptions() > 0
        q_tot = sum(nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(nb.getNumParticles()))
        assert q_tot == pytest.approx(0.0, abs=1e-5)

    # Also spot-check NHE cap on ASP
    mod_nhe, _, _ = build_capped_amino_acid(
        "ASP", cap="NHE", box_nm=2.2, nonbonded_cutoff_nm=0.8, forcefield="amber14sb"
    )
    solute_nhe = [r for r in mod_nhe.topology.residues() if r.name != "HOH"]
    assert [r.name for r in solute_nhe] == ["ACE", "ASH", "NHE"]

    # Pure Amber TIP3P buffer box without switching
    mod_buf, _, nb_buf = build_buffer_calibration_box(
        box_nm=2.0, nonbonded_cutoff_nm=0.8, forcefield="amber14sb"
    )
    assert not nb_buf.getUseSwitchingFunction()
    assert mod_buf.topology.getNumAtoms() > 0


def test_build_solvated_solute_box_custom_pdb(tmp_path):
    """Verify build_solvated_solute_box loads a user PDB, solvates, and feeds ConstantPHBuilder."""
    import openmm.app as app
    import openmm.unit as unit
    from omm_cph import build_capped_amino_acid, build_solvated_solute_box

    mod_ref, _, _ = build_capped_amino_acid(
        "ASP", cap="NME", box_nm=2.2, nonbonded_cutoff_nm=0.8, forcefield="amber14sb"
    )
    waters = [r for r in mod_ref.topology.residues() if r.name == "HOH"]
    mod_ref.delete(waters)
    pdb_path = tmp_path / "ace_ash_nme.pdb"
    with pdb_path.open("w", encoding="utf-8") as fh:
        app.PDBFile.writeFile(mod_ref.topology, mod_ref.positions, fh)

    mod, sys, nb = build_solvated_solute_box(
        forcefield_files=("amber14/protein.ff14SB.xml", "amber14/tip3p.xml"),
        solute_path=pdb_path,
        box_nm=2.2,
        nonbonded_cutoff_nm=0.8,
        switch_distance_nm=None,
    )
    assert any(r.name == "HOH" for r in mod.topology.residues())
    assert sys.usesPeriodicBoundaryConditions()
    assert not nb.getUseSwitchingFunction()
    builder = ConstantPHBuilder(library=default_amber14sb_library(), pH=4.0)
    ash_res = next(r for r in mod.topology.residues() if r.name in ("ASH", "ASP"))
    builder.register_site_from_residue(mod.topology, ash_res, type_name="ASP")
    builder.add_buffer_particles(mod, mod.positions, sys, nb, n_buffers=4, min_solute_distance_nm=0.4)
    cph, _ = builder.build_constant_ph_force(sys, mod.topology, nb, coulomb14_scale=None)
    assert cph.getNumSites() == 2
    q_tot = sum(nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(nb.getNumParticles()))
    assert q_tot == pytest.approx(0.0, abs=1e-5)
