"""Thermodynamic Integration (TI) and Inverse-Boltzmann calibration for CpHMD.

All polynomial monomial orderings and coefficient signs match
``gromacs-constantph/src/gromacs/applied_forces/constant_ph/constant_ph.cpp``
and OpenMM ``ConstantPHForce``:

- 1D (``K = 1``):
  ``dV^MM / dlambda = -sum_{j=0}^{d} c_j * lambda^{d - j}``
  ``V^MM(lambda)    = -sum_{j=0}^{d} c_j * lambda^{d + 1 - j} / (d + 1 - j)``

- Multisite (``K > 1``):
  Evaluated over the ``K - 1`` independent coordinates ``(lambda_0, ..., lambda_{K-2})``
  using monomials generated in descending total degree ``p = max_degree .. 0`` in
  reverse-lexicographic order via ``calc_power_components()``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

BOLTZ_KJ_MOL_K = 8.314462618e-3  # R_GAS * 1e-3 in kJ/(mol*K)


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


def power_components_exponents(n_vars: int, total_power: int) -> List[Tuple[int, ...]]:
    """Return exponent tuples of homogeneous degree ``total_power`` in ``n_vars`` variables.

    Matches the exact ordering of GROMACS ``calcPowerComponents``:
    for ``i = 0 .. total_power``, assigns ``total_power - i`` to variable 0 and
    recursively generates degree ``i`` over variables ``1 .. n_vars-1``.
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
    """Exact Python equivalent of GROMACS ``calcPowerComponents(lambdas, power)``."""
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
    """Evaluate the full polynomial basis for ``dV/dlambda`` in GROMACS order.

    Concatenates ``calc_power_components(lambdas, p)`` for ``p = degree, ..., 0``.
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
    """Weighted least-squares fit of 1D ``dV_elec / dlambda`` to ``dvdlCoefficients``.

    Fits ``sum_{j=0}^{degree} c_j * lambda^{degree - j} ≈ mean_dvdl`` so that
    ``ConstantPHForce`` applies ``dV^MM / dlambda = -sum c_j * lambda^{degree - j}``
    to flatten the reference environmental free-energy profile.

    Args:
        lambda_values: Sampled ``lambda`` coordinates.
        mean_dvdl: Ensemble-averaged ``<dV_elec / dlambda>`` at each point (kJ/mol).
        degree: Polynomial degree for ``dV / dlambda`` (default 6).
        weights: Optional non-negative sample weights (e.g., ``1 / stderr**2``).

    Returns:
        Tuple ``(dvdl_coefficients, fit_rmsd, delta_g_profile)`` where:
        - ``dvdl_coefficients`` is a descending-order list of length ``degree + 1``,
        - ``fit_rmsd`` is the unweighted residual RMSD (kJ/mol),
        - ``delta_g_profile`` is ``Delta G_elec(lambda) = -V^MM(lambda)`` evaluated
          at ``lambda_values`` relative to ``lambda = 0``.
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
    """Fit a single conservative scalar polynomial ``W(lambda_0, ..., lambda_{K-2})``
    simultaneously to all simplex-projected derivatives.

    For a K-state multisite residue with simplex constraint ``sum_{k=0}^{K-1} lambda_k = 1``,
    ``ConstantPHForce`` evaluates ``V^MM`` in the ``K - 1`` independent coordinates
    ``(lambda_0, ..., lambda_{K-2})``, with ``dvdlCoefficients`` for state ``K - 1``
    equal to zeros. Along the simplex tangent ``e_k - e_{K-1}``:
    ``dW / dlambda_k ≈ d_k - d_{K-1}``, where ``d_m = <dV_elec / dlambda_m>``.

    Args:
        lambda_grid: Grid of shape ``(N, num_states)`` on the simplex (or ``(N, num_states - 1)``).
        mean_dvdl_per_coord: Either shape ``(N, num_states)`` containing raw
            ``<dV_elec / dlambda_m>`` for all K coordinates, or shape ``(N, num_states - 1)``
            containing already-projected derivatives ``<dV/dlambda_k - dV/dlambda_{K-1}>``.
        num_states: Total number of states K (e.g., 3 for HIS).
        max_degree: Maximum polynomial degree of ``dV / dlambda`` (so the scalar
            potential has total degree ``max_degree + 1``).
        weights: Optional weights of shape ``(N,)`` or ``(N, num_states - 1)``.

    Returns:
        ``MultisiteCalibrationResult`` containing per-state ``dvdlCoefficients`` lists
        ready for ``ConstantPHForce.setGroupTypeStateParameters``.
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
) -> CalibrationResult:
    """Run fixed-lambda TI calibration windows and fit 1D ``dvdlCoefficients``.

    ``create_context_fn(lam)`` may return an OpenMM ``Simulation``, a
    ``(context, integrator)`` tuple, or a ``Context``. ``cph_force`` is placed
    in ``calibrationMode=True`` during execution.
    """
    if sample_interval <= 0:
        raise ValueError("sample_interval must be positive")
    if production_steps <= 0:
        raise ValueError("production_steps must be positive")

    cph_force.setCalibrationMode(True)
    grid = np.asarray(lambda_grid, dtype=np.float64)
    means = np.zeros(grid.shape[0], dtype=np.float64)
    stderrs = np.zeros(grid.shape[0], dtype=np.float64)

    for idx, lam in enumerate(grid):
        obj = create_context_fn(float(lam))
        if hasattr(obj, "context") and hasattr(obj, "step"):
            context = obj.context
            step_fn = obj.step
        elif isinstance(obj, tuple) and len(obj) == 2:
            context, integrator = obj
            step_fn = integrator.step
        else:
            context = obj
            step_fn = context.getIntegrator().step

        current_lams = list(cph_force.getLambdas(context))
        current_lams[site_index] = float(lam)
        cph_force.setLambdas(context, current_lams)
        cph_force.updateParametersInContext(context)

        if equilibration_steps > 0:
            step_fn(int(equilibration_steps))

        n_samples = max(1, int(production_steps) // int(sample_interval))
        samples = np.empty(n_samples, dtype=np.float64)
        for s_idx in range(n_samples):
            step_fn(int(sample_interval))
            context.getState(getForces=True)
            dvdl_elec = cph_force.getDvdlComponents(context)[0]
            val = dvdl_elec[site_index]
            if hasattr(val, "value_in_unit"):
                val = val._value
            samples[s_idx] = float(val)

        means[idx], stderrs[idx] = _block_mean_stderr(samples, n_blocks)

    coeffs, fit_rmsd, dg_profile = fit_1d_calibration_polynomial(
        grid, means, degree=degree
    )
    dg_total = float(evaluate_1d_potential(np.array([0.0]), coeffs)[0] - evaluate_1d_potential(np.array([1.0]), coeffs)[0])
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
    """Refine 1D ``dvdlCoefficients`` via Inverse-Boltzmann iteration.

    Given ``lambda_samples`` from a free-lambda (``barrier = 0``) simulation at
    ``pH = ref_pKa``, computes the residual PMF ``Delta V(lambda) = -k_B T ln P(lambda)``,
    fits a weighted polynomial of degree ``degree + 1`` to ``Delta V``, differentiates it
    to obtain ``Delta c``, and updates:
    ``c_new = c_curr + damping * Delta c``.

    Returns:
        ``(updated_coefficients, flatness_error_kj)`` where ``flatness_error_kj``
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
        delta_v = delta_v - _dwp_barrier0_potential(centers[mask])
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
