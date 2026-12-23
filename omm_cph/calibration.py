"""Thermodynamic integration (TI) and inverse Boltzmann refinement (IBR) calibration.

All polynomial monomial orderings and coefficient signs match OpenMM
``ConstantPHForce``:

- **One-dimensional** (:math:`K = 1`):
  :math:`\\partial V^{\\mathrm{MM}} / \\partial \\lambda = -\\sum_{j=0}^{d} c_j \\lambda^{d - j}`
  and :math:`V^{\\mathrm{MM}}(\\lambda) = -\\sum_{j=0}^{d} c_j \\lambda^{d + 1 - j} / (d + 1 - j)`.
- **Multisite** (:math:`K > 1`):
  Evaluated over the :math:`K - 1` independent coordinates
  :math:`(\\lambda_0, \\dots, \\lambda_{K-2})` using homogeneous monomials in
  descending total degree in reverse-lexicographic order via
  :func:`calc_power_components`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

BOLTZ_KJ_MOL_K = 8.31446261815324e-3  # Exact SI R_GAS * 1e-3 in kJ/(mol*K) matching OpenMM


@dataclass
class CalibrationResult:
    """Result of a 1D TI calibration polynomial fit."""

    coefficients: List[float]
    lambda_grid: np.ndarray
    mean_dvdl: np.ndarray
    stderr_dvdl: np.ndarray
    fit_rmsd: float
    delta_g_profile: np.ndarray
    delta_g_total: float


@dataclass
class MultisiteCalibrationResult:
    """Result of a conservative multisite polynomial fit."""

    coefficients_per_state: List[List[float]]
    lambda_grid: np.ndarray
    mean_dvdl: np.ndarray
    fit_rmsd: float
    potential_coefficients: Dict[Tuple[int, ...], float]
    stderr_dvdl: Optional[np.ndarray] = None


def generate_simplex_grid(num_states: int = 3, step: float = 0.2) -> np.ndarray:
    """Generate a regular barycentric grid on the ``(num_states - 1)``-simplex.

    Every row ``lam`` satisfies ``lam_k >= 0`` and ``sum(lam) == 1.0``.
    """
    if num_states < 2:
        raise ValueError(f"num_states must be >= 2, got {num_states}")
    if step <= 0.0 or step > 1.0:
        raise ValueError(f"step must be in (0, 1], got {step}")

    n_intervals = int(round(1.0 / float(step)))
    if n_intervals < 1:
        raise ValueError(f"step={step} produces invalid grid resolution")

    def _compositions(k_vars: int, total: int) -> List[Tuple[int, ...]]:
        if k_vars == 1:
            return [(total,)]
        out: List[Tuple[int, ...]] = []
        for i in range(total, -1, -1):
            for rest in _compositions(k_vars - 1, total - i):
                out.append((i,) + rest)
        return out

    tuples = _compositions(num_states, n_intervals)
    return np.asarray(tuples, dtype=np.float64) / float(n_intervals)


def power_components_exponents(n_vars: int, total_power: int) -> List[Tuple[int, ...]]:
    """Return exponent tuples of homogeneous degree ``total_power`` in ``n_vars`` variables.

    Matches the reverse-lexicographic ordering of ``ConstantPHForce``: for
    ``i = 0 .. total_power``, assigns ``total_power - i`` to variable 0 and
    recursively generates degree ``i`` over variables ``1 .. n_vars - 1``.
    """
    if n_vars <= 0:
        raise ValueError(f"n_vars must be positive, got {n_vars}")
    if total_power < 0:
        raise ValueError(f"total_power must be non-negative, got {total_power}")
    if n_vars == 1:
        return [(total_power,)]
    if total_power == 0:
        return [(0,) * n_vars]
    if total_power == 1:
        exps: List[Tuple[int, ...]] = []
        for idx in range(n_vars):
            row = [0] * n_vars
            row[idx] = 1
            exps.append(tuple(row))
        return exps

    result: List[Tuple[int, ...]] = []
    for i in range(total_power + 1):
        sub_exps = power_components_exponents(n_vars - 1, i)
        lead = total_power - i
        for sub in sub_exps:
            result.append((lead,) + sub)
    return result


def all_monomial_exponents(n_vars: int, max_degree: int) -> List[Tuple[int, ...]]:
    """Return all monomial exponents from total degree ``max_degree`` down to ``0``."""
    exponents: List[Tuple[int, ...]] = []
    for p in range(max_degree, -1, -1):
        exponents.extend(power_components_exponents(n_vars, p))
    return exponents


def calc_power_components(lambdas: Sequence[float], power: int) -> List[float]:
    """Evaluate homogeneous monomials of degree ``power`` in ``ConstantPHForce`` order."""
    n = len(lambdas)
    if n == 1:
        return [float(lambdas[0] ** power)]
    if power == 0:
        return [1.0]
    if power == 1:
        return [float(x) for x in lambdas]

    sub = lambdas[1:]
    result: List[float] = []
    lead_val = float(lambdas[0])
    for i in range(power + 1):
        lead_pow = lead_val ** (power - i)
        for j in calc_power_components(sub, i):
            result.append(lead_pow * j)
    return result


def power_components_basis(lambdas: Sequence[float], degree: int) -> np.ndarray:
    """Evaluate the full polynomial basis for :math:`dV / d\\lambda` in ``ConstantPHForce`` order.

    Concatenates :func:`calc_power_components` for ``p = degree, ..., 0``.
    """
    if len(lambdas) == 0:
        raise ValueError("lambdas must be non-empty")
    if degree < 0:
        raise ValueError(f"degree must be non-negative, got {degree}")

    vals: List[float] = []
    for p in range(degree, -1, -1):
        vals.extend(calc_power_components(lambdas, p))
    return np.asarray(vals, dtype=np.float64)


def multisite_basis_matrix(
    lambda_grid: np.ndarray,
    max_degree: int,
    num_states: Optional[int] = None,
) -> np.ndarray:
    """Build the multivariate design matrix for a grid of multisite coordinates.

    If ``num_states`` is provided and ``lambda_grid.shape[1] == num_states``,
    the last coordinate ``lambda_{K-1}`` is automatically dropped (leaving the
    ``K - 1`` independent coordinates), matching ``ConstantPHForce``.
    """
    grid = np.asarray(lambda_grid, dtype=np.float64)
    if grid.ndim == 1:
        grid = grid[:, np.newaxis]
    if num_states is not None and grid.shape[1] == num_states:
        grid = grid[:, : num_states - 1]
    n_vars = grid.shape[1]
    exps = all_monomial_exponents(n_vars, max_degree)
    mat = np.ones((grid.shape[0], len(exps)), dtype=np.float64)
    for col, exp_tuple in enumerate(exps):
        for var_idx, power in enumerate(exp_tuple):
            if power > 0:
                mat[:, col] *= grid[:, var_idx] ** power
    return mat


def evaluate_1d_dvdl(lambdas: np.ndarray, dvdl_coefficients: Sequence[float]) -> np.ndarray:
    """Evaluate ``dV^MM / dlambda = -sum c_j lambda^{d-j}`` on 1D ``lambdas``."""
    x = np.asarray(lambdas, dtype=np.float64)
    return -np.polyval(np.asarray(dvdl_coefficients, dtype=np.float64), x)


def evaluate_1d_potential(lambdas: np.ndarray, dvdl_coefficients: Sequence[float]) -> np.ndarray:
    """Evaluate ``V^MM(lambda) = -sum c_j lambda^{d+1-j} / (d+1-j)`` on 1D ``lambdas``."""
    x = np.asarray(lambdas, dtype=np.float64)
    int_coeffs = np.polyint(np.asarray(dvdl_coefficients, dtype=np.float64))
    return -np.polyval(int_coeffs, x)


def fit_1d_calibration_polynomial(
    lambda_values: Sequence[float],
    mean_dvdl: Sequence[float],
    degree: int = 6,
    weights: Optional[Sequence[float]] = None,
) -> Tuple[List[float], float, np.ndarray]:
    """Fit 1D :math:`\\langle \\partial V_{\\mathrm{elec}} / \\partial \\lambda \\rangle` to polynomial coefficients.

    Fits :math:`\\sum_{j=0}^{d} c_j \\lambda^{d - j} \\approx \\langle \\partial V_{\\mathrm{elec}} / \\partial \\lambda \\rangle`
    so ``ConstantPHForce`` applies :math:`dV^{\\mathrm{MM}} / d\\lambda = -\\sum_j c_j \\lambda^{d - j}`
    to flatten the model compound free-energy profile.

    Parameters
    ----------
    lambda_values : sequence of float
        Sampled :math:`\\lambda` coordinates.
    mean_dvdl : sequence of float
        Ensemble-averaged :math:`\\langle \\partial V_{\\mathrm{elec}} / \\partial \\lambda \\rangle`
        in kJ/mol.
    degree : int, optional
        Polynomial degree for :math:`dV / d\\lambda` (default ``6``).
    weights : sequence of float, optional
        Non-negative sample weights (for example, ``1 / stderr**2``).

    Returns
    -------
    tuple of (list of float, float, numpy.ndarray)
        ``(dvdl_coefficients, fit_rmsd, delta_g_profile)``, where
        ``dvdl_coefficients`` is ordered from highest degree to 0, ``fit_rmsd``
        is the unweighted residual RMSD in kJ/mol, and ``delta_g_profile`` is
        :math:`\\Delta G_{\\mathrm{elec}}(\\lambda) = -V^{\\mathrm{MM}}(\\lambda)`
        relative to :math:`\\lambda = 0`.
    """
    x = np.asarray(lambda_values, dtype=np.float64)
    y = np.asarray(mean_dvdl, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError("lambda_values and mean_dvdl must be 1D arrays of equal length")
    if degree < 0:
        raise ValueError(f"degree must be non-negative, got {degree}")
    if x.shape[0] <= degree:
        raise ValueError(
            f"Need at least degree + 1 ({degree + 1}) points to fit degree {degree}, got {x.shape[0]}"
        )

    design = np.vander(x, N=degree + 1, increasing=False)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != x.shape or np.any(w < 0):
            raise ValueError("weights must match lambda_values shape and be non-negative")
        sqrt_w = np.sqrt(w)
        lhs = design * sqrt_w[:, np.newaxis]
        rhs = y * sqrt_w
    else:
        lhs = design
        rhs = y

    coeffs, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
    pred = design @ coeffs
    fit_rmsd = float(np.sqrt(np.mean((pred - y) ** 2)))

    # Delta G_elec(lambda) = int_0^lambda <dV_elec/dl'> dl' = -V^MM(lambda)
    int_coeffs = np.polyint(coeffs)
    delta_g_profile = np.polyval(int_coeffs, x)
    return [float(c) for c in coeffs], fit_rmsd, delta_g_profile


def fit_multisite_calibration_polynomial(
    lambda_grid: np.ndarray,
    mean_dvdl_per_coord: np.ndarray,
    num_states: int = 3,
    max_degree: int = 6,
    weights: Optional[np.ndarray] = None,
) -> MultisiteCalibrationResult:
    """Fit a conservative scalar polynomial :math:`W(\\lambda_0, \\dots, \\lambda_{K-2})` to multisite derivatives.

    For a K-state multisite residue constrained to :math:`\\sum_{k=0}^{K-1} \\lambda_k = 1`,
    ``ConstantPHForce`` evaluates :math:`V^{\\mathrm{MM}}` in the ``K - 1`` independent
    coordinates, with state ``K - 1`` coefficients set to zero.

    Parameters
    ----------
    lambda_grid : numpy.ndarray
        Grid of shape ``(N, num_states)`` on the simplex or ``(N, num_states - 1)``.
    mean_dvdl_per_coord : numpy.ndarray
        Shape ``(N, num_states)`` raw derivatives or shape ``(N, num_states - 1)``
        simplex-projected derivatives.
    num_states : int, optional
        Total number of coupled states ``K`` (default ``3``).
    max_degree : int, optional
        Maximum polynomial degree of :math:`dV / d\\lambda` (default ``6``).
    weights : numpy.ndarray, optional
        Sample weights of shape ``(N,)`` or ``(N, num_states - 1)``.

    Returns
    -------
    MultisiteCalibrationResult
        Per-state ``dvdl_coefficients`` lists, fit RMSD, and scalar potential terms.
    """
    if num_states < 2:
        raise ValueError(f"Multisite fitting requires num_states >= 2, got {num_states}")
    if max_degree < 0:
        raise ValueError(f"max_degree must be non-negative, got {max_degree}")

    grid = np.asarray(lambda_grid, dtype=np.float64)
    dvdl = np.asarray(mean_dvdl_per_coord, dtype=np.float64)
    if grid.ndim != 2 or dvdl.ndim != 2 or grid.shape[0] != dvdl.shape[0]:
        raise ValueError("lambda_grid and mean_dvdl_per_coord must be 2D with matching rows")

    n_indep = num_states - 1
    if grid.shape[1] == num_states:
        indep_grid = grid[:, :n_indep]
    elif grid.shape[1] == n_indep:
        indep_grid = grid
    else:
        raise ValueError(
            f"Expected lambda_grid with {num_states} or {n_indep} columns, got {grid.shape[1]}"
        )

    if dvdl.shape[1] == num_states:
        targets = dvdl[:, :n_indep] - dvdl[:, n_indep : n_indep + 1]
    elif dvdl.shape[1] == n_indep:
        targets = dvdl
    else:
        raise ValueError(
            f"Expected mean_dvdl_per_coord with {num_states} or {n_indep} columns, got {dvdl.shape[1]}"
        )

    pot_degree = max_degree + 1
    pot_exps: List[Tuple[int, ...]] = []
    for p in range(pot_degree, 0, -1):
        pot_exps.extend(power_components_exponents(n_indep, p))
    exp_to_idx = {exp: idx for idx, exp in enumerate(pot_exps)}

    n_pts = indep_grid.shape[0]
    n_pot = len(pot_exps)
    jac_blocks: List[np.ndarray] = []
    rhs_blocks: List[np.ndarray] = []

    # Precompute powers of each coordinate up to pot_degree
    powers = [
        {p: indep_grid[:, v] ** p for p in range(pot_degree + 1)}
        for v in range(n_indep)
    ]

    for k in range(n_indep):
        block = np.zeros((n_pts, n_pot), dtype=np.float64)
        for col, exp in enumerate(pot_exps):
            if exp[k] == 0:
                continue
            term = np.full(n_pts, float(exp[k]), dtype=np.float64)
            for v in range(n_indep):
                pw = exp[v] - 1 if v == k else exp[v]
                if pw > 0:
                    term *= powers[v][pw]
            block[:, col] = term
        jac_blocks.append(block)
        rhs_blocks.append(targets[:, k])

    jac = np.vstack(jac_blocks)
    rhs = np.concatenate(rhs_blocks)

    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim == 1 and w.shape[0] == n_pts:
            w_vec = np.tile(w, n_indep)
        elif w.shape == (n_pts, n_indep):
            w_vec = np.concatenate([w[:, k] for k in range(n_indep)])
        else:
            raise ValueError("weights must have shape (N,) or (N, num_states - 1)")
        sqrt_w = np.sqrt(w_vec)
        w_coeffs, *_ = np.linalg.lstsq(jac * sqrt_w[:, np.newaxis], rhs * sqrt_w, rcond=None)
    else:
        w_coeffs, *_ = np.linalg.lstsq(jac, rhs, rcond=None)

    pred = jac @ w_coeffs
    fit_rmsd = float(np.sqrt(np.mean((pred - rhs) ** 2)))

    deriv_exps = all_monomial_exponents(n_indep, max_degree)
    coeffs_per_state: List[List[float]] = []
    for k in range(n_indep):
        state_coeffs: List[float] = []
        for dexp in deriv_exps:
            pexp = list(dexp)
            pexp[k] += 1
            p_idx = exp_to_idx[tuple(pexp)]
            state_coeffs.append(float(pexp[k] * w_coeffs[p_idx]))
        coeffs_per_state.append(state_coeffs)

    # Popped final state has identically zero dvdlCoefficients
    coeffs_per_state.append([0.0] * len(deriv_exps))

    pot_dict = {exp: float(w_coeffs[idx]) for idx, exp in enumerate(pot_exps)}
    return MultisiteCalibrationResult(
        coefficients_per_state=coeffs_per_state,
        lambda_grid=grid,
        mean_dvdl=dvdl,
        fit_rmsd=fit_rmsd,
        potential_coefficients=pot_dict,
    )


def _block_mean_stderr(values: np.ndarray, n_blocks: int) -> Tuple[float, float]:
    """Compute sample mean and block-averaged standard error."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("No samples collected during TI window")
    mean = float(np.mean(arr))
    effective_blocks = min(max(1, n_blocks), arr.size)
    if effective_blocks < 2:
        return mean, 0.0
    blocks = np.array_split(arr, effective_blocks)
    block_means = np.array([float(np.mean(b)) for b in blocks if b.size > 0], dtype=np.float64)
    if block_means.size < 2:
        return mean, 0.0
    stderr = float(np.std(block_means, ddof=1) / math.sqrt(block_means.size))
    return mean, stderr


def _extract_context_and_step(obj: Any) -> Tuple[Any, Callable[[int], None]]:
    """Normalize a Simulation, ``(Context, Integrator)`` tuple, or Context."""
    if hasattr(obj, "context") and hasattr(obj, "step"):
        return obj.context, obj.step
    if isinstance(obj, tuple) and len(obj) == 2:
        context, integrator = obj
        return context, integrator.step
    return obj, obj.getIntegrator().step


def _unwrap_float_seq(vals: Any) -> np.ndarray:
    """Convert a sequence of floats or OpenMM Quantities to float64 ndarray."""
    if hasattr(vals, "value_in_unit"):
        vals = vals.value_in_unit(vals.unit)
    out = []
    for v in vals:
        if hasattr(v, "value_in_unit"):
            v = v._value
        out.append(float(v))
    return np.asarray(out, dtype=np.float64)


def run_ti_calibration_1d(
    create_context_fn: Callable[[float], Any],
    cph_force: Any,
    lambda_grid: Sequence[float],
    equilibration_steps: int = 5000,
    production_steps: int = 25000,
    sample_interval: int = 50,
    degree: int = 6,
    n_blocks: int = 5,
    site_index: int = 0,
    buffer_coord_index: Optional[int] = None,
    buffer_coupling_slope: Optional[float] = None,
    buffer_lambda_at_zero: Optional[float] = None,
    include_buffer_residual: bool = True,
) -> CalibrationResult:
    """Run fixed-lambda TI calibration windows and fit 1D ``dvdlCoefficients``.

    ``create_context_fn(lam)`` may return an OpenMM ``Simulation``, a
    ``(context, integrator)`` tuple, or a ``Context``. ``cph_force`` is placed
    in ``calibrationMode=True`` during execution.

    When ``buffer_coord_index`` is provided (along with ``buffer_coupling_slope``
    and ``buffer_lambda_at_zero``), each window neutralizes the box by setting
    ``lambda_buf = buffer_lambda_at_zero + buffer_coupling_slope * lam`` and,
    if ``include_buffer_residual=True``, adds the exact constrained residual
    ``buffer_coupling_slope * (dvdl_elec[buf] + dvdl_mm[buf])`` to the sampled
    derivative.
    """
    if sample_interval <= 0:
        raise ValueError("sample_interval must be positive")
    if production_steps <= 0:
        raise ValueError("production_steps must be positive")
    if buffer_coord_index is not None and (
        buffer_coupling_slope is None or buffer_lambda_at_zero is None
    ):
        raise ValueError(
            "buffer_coupling_slope and buffer_lambda_at_zero are required when buffer_coord_index is set"
        )

    cph_force.setCalibrationMode(True)
    grid = np.asarray(lambda_grid, dtype=np.float64)
    means = np.zeros(grid.shape[0], dtype=np.float64)
    stderrs = np.zeros(grid.shape[0], dtype=np.float64)

    for idx, lam in enumerate(grid):
        obj = create_context_fn(float(lam))
        context, step_fn = _extract_context_and_step(obj)

        current_lams = list(_unwrap_float_seq(cph_force.getLambdas(context)))
        current_lams[site_index] = float(lam)
        if buffer_coord_index is not None:
            assert buffer_coupling_slope is not None and buffer_lambda_at_zero is not None
            current_lams[buffer_coord_index] = float(
                buffer_lambda_at_zero + buffer_coupling_slope * float(lam)
            )
        cph_force.setLambdas(context, current_lams)
        cph_force.updateParametersInContext(context)

        if equilibration_steps > 0:
            step_fn(int(equilibration_steps))

        n_samples = max(1, int(production_steps) // int(sample_interval))
        samples = np.empty(n_samples, dtype=np.float64)
        for s_idx in range(n_samples):
            step_fn(int(sample_interval))
            context.getState(getForces=True)
            comps = cph_force.getDvdlComponents(context)
            dvdl_elec = _unwrap_float_seq(comps[0])
            val = float(dvdl_elec[site_index])
            if buffer_coord_index is not None and include_buffer_residual:
                assert buffer_coupling_slope is not None
                dvdl_mm = _unwrap_float_seq(comps[1])
                val += float(buffer_coupling_slope) * float(
                    dvdl_elec[buffer_coord_index] + dvdl_mm[buffer_coord_index]
                )
            samples[s_idx] = val

        means[idx], stderrs[idx] = _block_mean_stderr(samples, n_blocks)

    coeffs, fit_rmsd, dg_profile = fit_1d_calibration_polynomial(
        grid, means, degree=degree
    )
    dg_total = float(
        evaluate_1d_potential(np.array([0.0]), coeffs)[0]
        - evaluate_1d_potential(np.array([1.0]), coeffs)[0]
    )
    # Note: Delta G_elec(1) - Delta G_elec(0) = -(V^MM(1) - V^MM(0))
    return CalibrationResult(
        coefficients=coeffs,
        lambda_grid=grid,
        mean_dvdl=means,
        stderr_dvdl=stderrs,
        fit_rmsd=fit_rmsd,
        delta_g_profile=dg_profile,
        delta_g_total=dg_total,
    )


def run_ti_calibration_multisite(
    create_context_fn: Callable[[np.ndarray], Any],
    cph_force: Any,
    lambda_grid: np.ndarray,
    equilibration_steps: int = 5000,
    production_steps: int = 25000,
    sample_interval: int = 50,
    max_degree: int = 5,
    n_blocks: int = 5,
    coord_offset: int = 0,
    buffer_coord_index: Optional[int] = None,
    buffer_coupling_slopes: Optional[Sequence[float]] = None,
    buffer_lambda_at_zero: Optional[float] = None,
    include_buffer_residual: bool = True,
) -> MultisiteCalibrationResult:
    """Run fixed-lambda TI windows on a K-state simplex grid and fit conservative :math:`V^{\\mathrm{MM}}`.

    Parameters
    ----------
    create_context_fn : callable
        Callable receiving a 1D simplex coordinate array of shape ``(K,)`` and
        returning a ``Simulation``, ``(Context, Integrator)`` tuple, or ``Context``.
    cph_force : openmm.ConstantPHForce
        Constant-pH force instance.
    lambda_grid : numpy.ndarray
        Array of shape ``(N, K)`` with rows summing to ``1.0``.
    equilibration_steps : int, optional
        Equilibration steps per simplex point (default ``5000``).
    production_steps : int, optional
        Production steps per simplex point (default ``25000``).
    sample_interval : int, optional
        Steps between ``dvdl`` samples (default ``50``).
    max_degree : int, optional
        Maximum degree of :math:`dV / d\\lambda` polynomial (default ``5``).
    n_blocks : int, optional
        Number of blocks for standard-error estimation (default ``5``).
    coord_offset : int, optional
        First :math:`\\lambda` coordinate index of this multisite residue (default ``0``).
    buffer_coord_index : int, optional
        Coordinate index of a collective ``BUF`` site.
    buffer_coupling_slopes : sequence of float, optional
        Length-``K`` sequence giving :math:`d\\lambda_{\\mathrm{buf}} / d\\lambda_k`.
    buffer_lambda_at_zero : float, optional
        Buffer coordinate value when solute net charge is zero.
    include_buffer_residual : bool, optional
        If ``True`` and ``buffer_coord_index`` is set, include the constrained
        buffer residual in each coordinate derivative (default ``True``).

    Returns
    -------
    MultisiteCalibrationResult
        Fitted per-state polynomial coefficients and diagnostics.
    """
    if sample_interval <= 0:
        raise ValueError("sample_interval must be positive")
    if production_steps <= 0:
        raise ValueError("production_steps must be positive")

    grid = np.asarray(lambda_grid, dtype=np.float64)
    if grid.ndim != 2 or grid.shape[1] < 2:
        raise ValueError(f"Expected 2D simplex lambda_grid with K >= 2 columns, got shape {grid.shape}")
    n_pts, num_states = grid.shape

    slopes_arr: Optional[np.ndarray] = None
    if buffer_coord_index is not None:
        if buffer_coupling_slopes is None or buffer_lambda_at_zero is None:
            raise ValueError(
                "buffer_coupling_slopes and buffer_lambda_at_zero are required when buffer_coord_index is set"
            )
        slopes_arr = np.asarray(buffer_coupling_slopes, dtype=np.float64)
        if slopes_arr.shape != (num_states,):
            raise ValueError(
                f"Expected buffer_coupling_slopes of length {num_states}, got {slopes_arr.shape}"
            )

    cph_force.setCalibrationMode(True)
    means = np.zeros((n_pts, num_states), dtype=np.float64)
    stderrs = np.zeros((n_pts, num_states), dtype=np.float64)

    for idx in range(n_pts):
        lam_vec = grid[idx]
        obj = create_context_fn(lam_vec)
        context, step_fn = _extract_context_and_step(obj)

        current_lams = list(_unwrap_float_seq(cph_force.getLambdas(context)))
        for k in range(num_states):
            current_lams[coord_offset + k] = float(lam_vec[k])
        if buffer_coord_index is not None:
            assert slopes_arr is not None and buffer_lambda_at_zero is not None
            current_lams[buffer_coord_index] = float(
                buffer_lambda_at_zero + float(np.dot(slopes_arr, lam_vec))
            )
        cph_force.setLambdas(context, current_lams)
        cph_force.updateParametersInContext(context)

        if equilibration_steps > 0:
            step_fn(int(equilibration_steps))

        n_samples = max(1, int(production_steps) // int(sample_interval))
        samples = np.empty((n_samples, num_states), dtype=np.float64)
        for s_idx in range(n_samples):
            step_fn(int(sample_interval))
            context.getState(getForces=True)
            comps = cph_force.getDvdlComponents(context)
            dvdl_elec = _unwrap_float_seq(comps[0])
            vals = dvdl_elec[coord_offset : coord_offset + num_states].copy()
            if buffer_coord_index is not None and include_buffer_residual:
                assert slopes_arr is not None
                dvdl_mm = _unwrap_float_seq(comps[1])
                buf_res = float(dvdl_elec[buffer_coord_index] + dvdl_mm[buffer_coord_index])
                vals += slopes_arr * buf_res
            samples[s_idx, :] = vals

        for k in range(num_states):
            means[idx, k], stderrs[idx, k] = _block_mean_stderr(samples[:, k], n_blocks)

    res = fit_multisite_calibration_polynomial(
        grid, means, num_states=num_states, max_degree=max_degree
    )
    res.stderr_dvdl = stderrs
    return res


def _dwp_barrier0_potential(lam: np.ndarray) -> np.ndarray:
    """Evaluate V^dwp(lambda) for barrier = 0 (outer erf walls only)."""
    from scipy.special import erf

    f = 1000.0
    st = 13.5
    m = 0.201852
    return 0.5 * f * (2.0 + erf(st * (lam - 1.0 - m)) - erf(st * (lam + m)))


def inverse_boltzmann_refinement_1d(
    lambda_samples: Sequence[float],
    temperature: float,
    current_coeffs: Sequence[float],
    degree: int = 6,
    n_bins: int = 50,
    damping: float = 0.5,
    lambda_range: Tuple[float, float] = (-0.05, 1.05),
    min_counts: int = 5,
    subtract_dwp_walls: bool = False,
) -> Tuple[List[float], float]:
    """Refine 1D ``dvdl_coefficients`` via inverse Boltzmann iteration.

    Given ``lambda_samples`` from a free-lambda (``barrier = 0``) simulation at
    :math:`\\mathrm{pH} = \\mathrm{p}K_a^{\\mathrm{ref}}`, computes the residual
    potential of mean force (PMF) :math:`\\Delta V(\\lambda) = -k_B T \\ln P(\\lambda)`,
    fits a weighted polynomial of degree ``degree + 1``, differentiates it to
    obtain :math:`\\Delta c`, and returns ``c_curr + damping * Delta c``.

    Parameters
    ----------
    lambda_samples : sequence of float
        Sampled :math:`\\lambda` values from a free-lambda trajectory.
    temperature : float
        Simulation temperature in K.
    current_coeffs : sequence of float
        Current descending-order ``dvdl_coefficients``.
    degree : int, optional
        Polynomial degree for :math:`dV / d\\lambda` (default ``6``).
    n_bins : int, optional
        Number of histogram bins (default ``50``).
    damping : float, optional
        Update damping factor in ``(0, 1]`` (default ``0.5``).
    lambda_range : tuple of (float, float), optional
        Histogram range (default ``(-0.05, 1.05)``).
    min_counts : int, optional
        Minimum bin count required for fitting (default ``5``).
    subtract_dwp_walls : bool, optional
        If ``True``, subtract outer error-function wall energy from the PMF
        before fitting (default ``False``).

    Returns
    -------
    tuple of (list of float, float)
        ``(updated_coefficients, flatness_error_kj)``, where ``flatness_error_kj``
        is ``max(Delta V) - min(Delta V)`` over populated bins in kJ/mol.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if not (0.0 < damping <= 1.0):
        raise ValueError(f"damping must be in (0, 1], got {damping}")

    samples = np.asarray(lambda_samples, dtype=np.float64)
    counts, edges = np.histogram(samples, bins=n_bins, range=lambda_range)
    centers = 0.5 * (edges[:-1] + edges[1:])

    mask = counts >= min_counts
    if np.sum(mask) <= degree + 1:
        mask = counts >= 1
    if np.sum(mask) <= degree + 1:
        raise ValueError(
            f"Too few populated histogram bins ({int(np.sum(mask))}) for degree {degree}"
        )

    kT = BOLTZ_KJ_MOL_K * float(temperature)
    probs = counts[mask].astype(np.float64) / float(np.sum(counts[mask]))
    delta_v = -kT * np.log(probs)
    if subtract_dwp_walls:
        # Bin-averaged Boltzmann DWP wall potential: -kT ln( (1/dx) int_{bin} exp(-V_dwp(x)/kT) dx )
        # Eliminates discretization bias in edge bins where the barrier=0 confining walls rise steeply.
        quad_u = np.array([0.1, 0.3, 0.5, 0.7, 0.9], dtype=np.float64)
        lo_edges = edges[:-1][mask][:, np.newaxis]
        hi_edges = edges[1:][mask][:, np.newaxis]
        x_quad = lo_edges + (hi_edges - lo_edges) * quad_u[np.newaxis, :]
        v_quad = _dwp_barrier0_potential(x_quad)
        v_min = np.min(v_quad, axis=1, keepdims=True)
        v_bin_avg = v_min[:, 0] - kT * np.log(np.mean(np.exp(-(v_quad - v_min) / kT), axis=1))
        delta_v = delta_v - v_bin_avg
    delta_v = delta_v - np.min(delta_v)
    flatness_error = float(np.max(delta_v) - np.min(delta_v))

    # Weighted polynomial fit of Delta V(lambda) at degree + 1, then differentiate
    x = centers[mask]
    pot_degree = degree + 1
    design = np.vander(x, N=pot_degree + 1, increasing=False)
    sqrt_w = np.sqrt(counts[mask].astype(np.float64))
    pot_coeffs, *_ = np.linalg.lstsq(
        design * sqrt_w[:, np.newaxis], delta_v * sqrt_w, rcond=None
    )
    delta_c = np.polyder(pot_coeffs)

    curr = np.asarray(current_coeffs, dtype=np.float64)
    out_len = max(degree + 1, curr.size)
    curr_padded = np.zeros(out_len, dtype=np.float64)
    curr_padded[out_len - curr.size :] = curr
    dc_padded = np.zeros(out_len, dtype=np.float64)
    dc_padded[out_len - delta_c.size :] = delta_c

    updated = curr_padded + float(damping) * dc_padded
    return [float(c) for c in updated], flatness_error


def inverse_boltzmann_refinement_multisite(
    lambda_samples: np.ndarray,
    temperature: float,
    current_coeffs_per_state: Sequence[Sequence[float]],
    max_degree: int = 5,
    n_bins_per_axis: int = 12,
    damping: float = 0.5,
    min_counts: int = 5,
    subtract_dwp_walls: bool = True,
    lambda_bounds: Tuple[float, float] = (-0.02, 1.02),
) -> Tuple[List[List[float]], float]:
    """Refine conservative multisite ``dvdlCoefficients`` via Inverse-Boltzmann iteration.

    Given ``lambda_samples`` of shape ``(N_frames, K)`` from a free-lambda
    (``barrier = 0``, equal ``reference_pka = pH``) simulation on the K-state
    simplex, histograms the ``K - 1`` independent coordinates, evaluates
    ``Delta V = -k_B T ln P(lambda)``, fits a single scalar polynomial of total
    degree ``max_degree + 1``, differentiates it analytically w.r.t. each
    independent coordinate, and updates ``c_new[k] = c_curr[k] + damping * dc[k]``
    while keeping state ``K - 1`` coefficients identically zero.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if not (0.0 < damping <= 1.0):
        raise ValueError(f"damping must be in (0, 1], got {damping}")

    arr = np.asarray(lambda_samples, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2D lambda_samples of shape (N, K>=2), got {arr.shape}")
    num_states = arr.shape[1]
    n_indep = num_states - 1
    if len(current_coeffs_per_state) != num_states:
        raise ValueError(
            f"Expected {num_states} coefficient lists, got {len(current_coeffs_per_state)}"
        )

    if num_states == 3:
        # Exact permutation-symmetric equal-area barycentric triangle binning on the 2-simplex.
        # Every one of the M^2 triangles (M(M+1)/2 "up" + M(M-1)/2 "down") has identical area
        # and all three corners (1,0,0), (0,1,0), (0,0,1) are included symmetrically.
        lo = float(lambda_bounds[0])
        scale = 1.0 - 3.0 * lo
        if scale <= 0.0:
            raise ValueError(f"Invalid lambda_bounds {lambda_bounds} for 3-state simplex")
        in_bounds = np.all(arr >= lo, axis=1) & np.all(arr <= 1.0 - 2.0 * lo, axis=1)
        u = (arr[in_bounds] - lo) / scale
        u_sum = np.sum(u, axis=1, keepdims=True)
        u = u / np.where(u_sum > 0.0, u_sum, 1.0)

        m = int(n_bins_per_axis)
        ijk = np.floor(u * m).astype(np.int64)
        ijk = np.clip(ijk, 0, m - 1)
        # Handle exact grid-vertex points where i + j + k == m by shifting into the adjacent up-triangle
        over = np.sum(ijk, axis=1) >= m
        if np.any(over):
            max_col = np.argmax(ijk[over], axis=1)
            ijk[over, max_col] -= 1

        tri_counts: Dict[Tuple[int, int, int], int] = {}
        for i_val, j_val, k_val in ijk:
            key = (int(i_val), int(j_val), int(k_val))
            tri_counts[key] = tri_counts.get(key, 0) + 1

        centers_list: List[List[float]] = []
        counts_list: List[int] = []
        tri_ijk_list: List[Tuple[int, int, int, bool]] = []
        # Enumerate all M^2 congruent triangles
        for i_val in range(m):
            for j_val in range(m - i_val):
                # Up triangle: i + j + k = m - 1
                k_up = (m - 1) - i_val - j_val
                c_up = tri_counts.get((i_val, j_val, k_up), 0)
                u0 = (i_val + 1.0 / 3.0) / m
                u1 = (j_val + 1.0 / 3.0) / m
                centers_list.append([lo + scale * u0, lo + scale * u1])
                counts_list.append(c_up)
                tri_ijk_list.append((i_val, j_val, k_up, True))
                # Down triangle: i + j + k = m - 2
                k_dn = (m - 2) - i_val - j_val
                if k_dn >= 0:
                    c_dn = tri_counts.get((i_val, j_val, k_dn), 0)
                    u0_d = (i_val + 2.0 / 3.0) / m
                    u1_d = (j_val + 2.0 / 3.0) / m
                    centers_list.append([lo + scale * u0_d, lo + scale * u1_d])
                    counts_list.append(c_dn)
                    tri_ijk_list.append((i_val, j_val, k_dn, False))

        centers = np.asarray(centers_list, dtype=np.float64)
        flat_counts = np.asarray(counts_list, dtype=np.float64)
        in_simplex = np.ones(flat_counts.shape[0], dtype=bool)
    else:
        tri_ijk_list = []
        indep_samples = arr[:, :n_indep]
        hist_range = [lambda_bounds] * n_indep
        counts, edges = np.histogramdd(indep_samples, bins=n_bins_per_axis, range=hist_range)
        axis_centers = [0.5 * (e[:-1] + e[1:]) for e in edges]
        axis_lo = [e[:-1] for e in edges]
        axis_hi = [e[1:] for e in edges]
        mesh = np.meshgrid(*axis_centers, indexing="ij")
        lo_mesh = np.meshgrid(*axis_lo, indexing="ij")
        hi_mesh = np.meshgrid(*axis_hi, indexing="ij")
        centers = np.column_stack([m.ravel() for m in mesh])
        lo_corners = np.column_stack([m.ravel() for m in lo_mesh])
        hi_corners = np.column_stack([m.ravel() for m in hi_mesh])
        flat_counts = counts.ravel()

        # Keep only full hypercube bins completely inside the simplex support so
        # diagonal boundary bins do not suffer partial-volume histogram bias.
        in_simplex = (
            np.all(lo_corners >= lambda_bounds[0] - 1e-12, axis=1)
            & np.all(hi_corners <= lambda_bounds[1] + 1e-12, axis=1)
            & (1.0 - np.sum(hi_corners, axis=1) >= lambda_bounds[0] - 1e-12)
            & (1.0 - np.sum(lo_corners, axis=1) <= lambda_bounds[1] + 1e-12)
        )

    pot_degree = max_degree + 1
    pot_exps = all_monomial_exponents(n_indep, pot_degree)
    n_pot = len(pot_exps)

    mask = in_simplex & (flat_counts >= min_counts)
    if int(np.sum(mask)) < n_pot:
        mask = in_simplex & (flat_counts >= 1)
    if int(np.sum(mask)) < n_pot:
        raise ValueError(
            f"Too few populated simplex histogram bins ({int(np.sum(mask))}) for degree {max_degree} "
            f"(need at least {n_pot})"
        )

    sel_centers = centers[mask]
    sel_counts = flat_counts[mask].astype(np.float64)
    kT = BOLTZ_KJ_MOL_K * float(temperature)
    probs = sel_counts / float(np.sum(sel_counts))
    delta_v = -kT * np.log(probs)

    if subtract_dwp_walls:
        if num_states == 3:
            # 16-point (N=4 sub-triangle centroid) bin-averaged Boltzmann DWP wall quadrature
            # matching inverse_boltzmann_refinement_1d to avoid corner/edge bias.
            n_sub = 4
            sub_bary: List[Tuple[float, float, float]] = []
            for a_sub in range(n_sub):
                for b_sub in range(n_sub - a_sub):
                    r_up = (a_sub + 1.0 / 3.0) / n_sub
                    s_up = (b_sub + 1.0 / 3.0) / n_sub
                    sub_bary.append((r_up, s_up, 1.0 - r_up - s_up))
                    if a_sub + b_sub < n_sub - 1:
                        r_dn = (a_sub + 2.0 / 3.0) / n_sub
                        s_dn = (b_sub + 2.0 / 3.0) / n_sub
                        sub_bary.append((r_dn, s_dn, 1.0 - r_dn - s_dn))
            bary = np.asarray(sub_bary, dtype=np.float64)
            sel_indices = np.flatnonzero(mask)
            dwp_bin_avg = np.empty(sel_indices.shape[0], dtype=np.float64)
            for out_i, tri_idx in enumerate(sel_indices):
                i_val, j_val, k_val, is_up = tri_ijk_list[int(tri_idx)]
                if is_up:
                    u0_q = (i_val + bary[:, 0]) / m
                    u1_q = (j_val + bary[:, 1]) / m
                    u2_q = (k_val + bary[:, 2]) / m
                else:
                    u0_q = (i_val + 1.0 - bary[:, 0]) / m
                    u1_q = (j_val + 1.0 - bary[:, 1]) / m
                    u2_q = (k_val + 1.0 - bary[:, 2]) / m
                v_q = (
                    _dwp_barrier0_potential(lo + scale * u0_q)
                    + _dwp_barrier0_potential(lo + scale * u1_q)
                    + _dwp_barrier0_potential(lo + scale * u2_q)
                )
                v_min = float(np.min(v_q))
                dwp_bin_avg[out_i] = v_min - kT * math.log(float(np.mean(np.exp(-(v_q - v_min) / kT))))
            delta_v = delta_v - dwp_bin_avg
        else:
            dwp_sum = np.zeros_like(delta_v)
            for v in range(n_indep):
                dwp_sum += _dwp_barrier0_potential(sel_centers[:, v])
            dwp_sum += _dwp_barrier0_potential(1.0 - np.sum(sel_centers, axis=1))
            delta_v = delta_v - dwp_sum

    delta_v = delta_v - np.min(delta_v)
    flatness_error = float(np.max(delta_v) - np.min(delta_v))

    # Weighted least-squares fit of scalar potential Delta W(lam_0, ..., lam_{K-2})
    design = multisite_basis_matrix(sel_centers, max_degree=pot_degree)
    sqrt_w = np.sqrt(sel_counts)
    w_coeffs, *_ = np.linalg.lstsq(
        design * sqrt_w[:, np.newaxis], delta_v * sqrt_w, rcond=None
    )

    exp_to_idx = {exp: idx for idx, exp in enumerate(pot_exps)}
    deriv_exps = all_monomial_exponents(n_indep, max_degree)
    n_deriv = len(deriv_exps)

    # Determine output degree (preserves higher-degree TI coefficients when max_degree < curr_deg)
    def _infer_degree(length: int) -> int:
        if length <= 1:
            return 0
        deg = 0
        while len(all_monomial_exponents(n_indep, deg)) < length:
            deg += 1
        if len(all_monomial_exponents(n_indep, deg)) != length:
            raise ValueError(
                f"Coefficient length {length} does not match any multisite polynomial degree for n_indep={n_indep}"
            )
        return deg

    max_curr_deg = 0
    for k in range(n_indep):
        curr_k = np.asarray(current_coeffs_per_state[k], dtype=np.float64)
        if not (curr_k.size == 1 and curr_k[0] == 0.0):
            max_curr_deg = max(max_curr_deg, _infer_degree(int(curr_k.size)))
    out_degree = max(max_degree, max_curr_deg)
    out_exps = all_monomial_exponents(n_indep, out_degree)
    n_out = len(out_exps)

    updated_per_state: List[List[float]] = []
    for k in range(n_indep):
        dc_map: Dict[Tuple[int, ...], float] = {}
        for dexp in deriv_exps:
            pexp = list(dexp)
            pexp[k] += 1
            p_idx = exp_to_idx[tuple(pexp)]
            dc_map[dexp] = float(pexp[k] * w_coeffs[p_idx])

        curr = np.asarray(current_coeffs_per_state[k], dtype=np.float64)
        if curr.size == 1 and curr[0] == 0.0:
            curr_map: Dict[Tuple[int, ...], float] = {}
        else:
            old_deg = _infer_degree(int(curr.size))
            old_exps = all_monomial_exponents(n_indep, old_deg)
            curr_map = {e: float(c) for e, c in zip(old_exps, curr)}

        updated_per_state.append(
            [float(curr_map.get(e, 0.0) + float(damping) * dc_map.get(e, 0.0)) for e in out_exps]
        )

    updated_per_state.append([0.0] * n_out)
    return updated_per_state, flatness_error
