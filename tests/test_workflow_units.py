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
    LambdaReporter,
    compute_multisite_populations,
    compute_protonation_fraction,
    default_charmm36m_library,
    evaluate_1d_dvdl,
    evaluate_1d_potential,
    fit_1d_calibration_polynomial,
    fit_multisite_calibration_polynomial,
    fit_titration_curve,
    henderson_hasselbalch,
    inverse_boltzmann_refinement_1d,
    load_parameter_library,
    multisite_basis_matrix,
    power_components_basis,
    run_ti_calibration_1d,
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
    assert his.states[1].reference_pka == pytest.approx(6.53)
    assert his.states[2].reference_pka == pytest.approx(6.92)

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
    assert loaded.residues["HIS"].states[1].reference_pka == pytest.approx(6.53)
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

    # 4 GLUs swinging from 0 to -4 e requires at least 8 buffers so |q_buf| <= 0.5 e
    assert builder.recommended_buffer_count() >= 8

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
