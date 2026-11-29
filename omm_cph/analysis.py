"""Analysis tools for constant-pH lambda trajectories and titration curves."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import curve_fit


@dataclass
class ProtonationResult:
    """Protonation statistics for a 2-state titratable site trajectory."""

    deprot_fraction: float
    deprot_stderr: float
    prot_fraction: float
    physical_fraction: float
    n_prot: int
    n_deprot: int
    n_total: int
    n_transitions: int
    n_0_to_1: int
    n_1_to_0: int
    block_fractions: np.ndarray


@dataclass
class MultisitePopulationResult:
    """State populations for a K-state multisite residue trajectory."""

    populations: np.ndarray
    stderrs: np.ndarray
    physical_fraction: float
    state_counts: np.ndarray
    n_total: int
    n_transitions: int


@dataclass
class TitrationFitResult:
    """Result of Henderson-Hasselbalch / Hill equation nonlinear regression."""

    pka: float
    pka_stderr: float
    hill_n: float
    hill_n_stderr: float
    r_squared: float
    residuals: np.ndarray


def compute_protonation_fraction(
    lambda_traj: Sequence[float],
    low_cutoff: float = 0.2,
    high_cutoff: float = 0.8,
    n_blocks: int = 5,
) -> ProtonationResult:
    """Compute deprotonated fraction ``S_deprot`` and transition counts from 1D ``lambda``.

    Frames with ``lambda < low_cutoff`` are assigned to protonated state ``0``,
    frames with ``lambda > high_cutoff`` to deprotonated state ``1``, and frames
    in ``[low_cutoff, high_cutoff]`` are excluded as intermediate transition states:
    ``S_deprot = N_{lambda > high} / (N_{lambda < low} + N_{lambda > high})``.
    """
    if not (0.0 < low_cutoff < high_cutoff < 1.0):
        raise ValueError(
            f"Require 0 < low_cutoff < high_cutoff < 1, got ({low_cutoff}, {high_cutoff})"
        )
    if n_blocks < 1:
        raise ValueError(f"n_blocks must be >= 1, got {n_blocks}")

    lam = np.asarray(lambda_traj, dtype=np.float64)
    if lam.ndim == 2 and lam.shape[1] == 1:
        lam = lam[:, 0]
    if lam.ndim != 1:
        raise ValueError(
            f"Expected 1D lambda trajectory, got shape {lam.shape}. "
            "Slice a single coordinate column first."
        )
    if lam.size == 0:
        raise ValueError("lambda_traj must be non-empty")

    is_prot = lam < low_cutoff
    is_deprot = lam > high_cutoff
    n_prot = int(np.sum(is_prot))
    n_deprot = int(np.sum(is_deprot))
    n_phys = n_prot + n_deprot
    n_total = int(lam.size)

    physical_fraction = float(n_phys / n_total)
    deprot_fraction = float(n_deprot / n_phys) if n_phys > 0 else float("nan")
    prot_fraction = float(1.0 - deprot_fraction) if n_phys > 0 else float("nan")

    # Count full physical state-to-state crossings (0 -> 1 and 1 -> 0)
    n_0_to_1 = 0
    n_1_to_0 = 0
    last_state: Optional[int] = None
    for p, d in zip(is_prot, is_deprot):
        if p:
            curr = 0
        elif d:
            curr = 1
        else:
            continue
        if last_state is not None and curr != last_state:
            if last_state == 0 and curr == 1:
                n_0_to_1 += 1
            else:
                n_1_to_0 += 1
        last_state = curr

    # Block averaging
    eff_blocks = min(n_blocks, n_total)
    blocks = np.array_split(lam, eff_blocks)
    block_fracs_list = []
    for blk in blocks:
        bp = int(np.sum(blk < low_cutoff))
        bd = int(np.sum(blk > high_cutoff))
        if bp + bd > 0:
            block_fracs_list.append(bd / (bp + bd))
    block_fractions = np.asarray(block_fracs_list, dtype=np.float64)
    if block_fractions.size >= 2:
        deprot_stderr = float(
            np.std(block_fractions, ddof=1) / math.sqrt(block_fractions.size)
        )
    else:
        deprot_stderr = 0.0

    return ProtonationResult(
        deprot_fraction=deprot_fraction,
        deprot_stderr=deprot_stderr,
        prot_fraction=prot_fraction,
        physical_fraction=physical_fraction,
        n_prot=n_prot,
        n_deprot=n_deprot,
        n_total=n_total,
        n_transitions=n_0_to_1 + n_1_to_0,
        n_0_to_1=n_0_to_1,
        n_1_to_0=n_1_to_0,
        block_fractions=block_fractions,
    )


def compute_multisite_populations(
    lambda_traj_k: Sequence[Sequence[float]],
    low_cutoff: float = 0.2,
    high_cutoff: float = 0.8,
    n_blocks: int = 5,
) -> MultisitePopulationResult:
    """Compute state populations for a K-state multisite trajectory ``(T, K)``.

    Frame ``t`` is assigned to physical state ``k`` when ``lambda[t, k] > high_cutoff``
    and ``lambda[t, m] < low_cutoff`` for all ``m != k``.
    """
    if not (0.0 < low_cutoff < high_cutoff < 1.0):
        raise ValueError(
            f"Require 0 < low_cutoff < high_cutoff < 1, got ({low_cutoff}, {high_cutoff})"
        )
    if n_blocks < 1:
        raise ValueError(f"n_blocks must be >= 1, got {n_blocks}")

    traj = np.asarray(lambda_traj_k, dtype=np.float64)
    if traj.ndim != 2 or traj.shape[1] < 2:
        raise ValueError(
            f"Expected 2D array (T, K) with K >= 2, got shape {traj.shape}"
        )
    if traj.shape[0] == 0:
        raise ValueError("lambda_traj_k must be non-empty")

    n_total, n_states = traj.shape
    state_masks = np.zeros((n_total, n_states), dtype=bool)
    for k in range(n_states):
        mask = traj[:, k] > high_cutoff
        for m in range(n_states):
            if m != k:
                mask &= traj[:, m] < low_cutoff
        state_masks[:, k] = mask

    state_counts = np.sum(state_masks, axis=0, dtype=np.int64)
    n_phys = int(np.sum(state_counts))
    physical_fraction = float(n_phys / n_total)
    if n_phys > 0:
        populations = state_counts.astype(np.float64) / float(n_phys)
    else:
        populations = np.full(n_states, np.nan, dtype=np.float64)

    # Count physical state transitions
    n_transitions = 0
    last_state: Optional[int] = None
    for t in range(n_total):
        hits = np.flatnonzero(state_masks[t])
        if hits.size != 1:
            continue
        curr = int(hits[0])
        if last_state is not None and curr != last_state:
            n_transitions += 1
        last_state = curr

    # Block averaging
    eff_blocks = min(n_blocks, n_total)
    block_masks = np.array_split(state_masks, eff_blocks, axis=0)
    block_pops = []
    for bm in block_masks:
        bc = np.sum(bm, axis=0, dtype=np.float64)
        tot = float(np.sum(bc))
        if tot > 0.0:
            block_pops.append(bc / tot)
    if len(block_pops) >= 2:
        bp_arr = np.vstack(block_pops)
        stderrs = np.std(bp_arr, axis=0, ddof=1) / math.sqrt(bp_arr.shape[0])
    else:
        stderrs = np.zeros(n_states, dtype=np.float64)

    return MultisitePopulationResult(
        populations=populations,
        stderrs=stderrs,
        physical_fraction=physical_fraction,
        state_counts=state_counts,
        n_total=n_total,
        n_transitions=n_transitions,
    )


def henderson_hasselbalch(pH: np.ndarray, pka: float, hill_n: float = 1.0) -> np.ndarray:
    """Evaluate Hill / Henderson-Hasselbalch deprotonated fraction."""
    pH_arr = np.asarray(pH, dtype=np.float64)
    exponent = np.clip(hill_n * (pka - pH_arr), -100.0, 100.0)
    return 1.0 / (1.0 + np.power(10.0, exponent))


def fit_titration_curve(
    pH_values: Sequence[float],
    deprot_fractions: Sequence[float],
    stderrs: Optional[Sequence[float]] = None,
    fix_hill_n: bool = False,
) -> TitrationFitResult:
    """Fit deprotonated fractions vs pH to Henderson-Hasselbalch or Hill equation.

    Model:
        ``S_deprot(pH) = 1 / (1 + 10^(n * (pKa - pH)))``
    """
    ph = np.asarray(pH_values, dtype=np.float64)
    y = np.asarray(deprot_fractions, dtype=np.float64)
    if ph.ndim != 1 or y.ndim != 1 or ph.shape != y.shape:
        raise ValueError("pH_values and deprot_fractions must be 1D arrays of equal length")
    if ph.size < (1 if fix_hill_n else 2):
        raise ValueError("Not enough titration points to perform curve fit")

    # Initial guess for pKa: pH closest to S_deprot = 0.5
    pka0 = float(ph[int(np.argmin(np.abs(y - 0.5)))])

    sigma: Optional[np.ndarray] = None
    absolute_sigma = False
    if stderrs is not None:
        s_arr = np.asarray(stderrs, dtype=np.float64)
        if s_arr.shape != ph.shape:
            raise ValueError("stderrs must match pH_values shape")
        if np.all(s_arr > 0.0):
            sigma = s_arr
            absolute_sigma = True

    if fix_hill_n:
        popt, pcov = curve_fit(
            lambda x, pka: henderson_hasselbalch(x, pka, 1.0),
            ph,
            y,
            p0=[pka0],
            bounds=([-20.0], [30.0]),
            sigma=sigma,
            absolute_sigma=absolute_sigma,
            maxfev=10000,
        )
        pka = float(popt[0])
        pka_stderr = float(np.sqrt(pcov[0, 0])) if np.isfinite(pcov[0, 0]) else 0.0
        hill_n = 1.0
        hill_n_stderr = 0.0
    else:
        popt, pcov = curve_fit(
            henderson_hasselbalch,
            ph,
            y,
            p0=[pka0, 1.0],
            bounds=([-20.0, 0.05], [30.0, 10.0]),
            sigma=sigma,
            absolute_sigma=absolute_sigma,
            maxfev=10000,
        )
        pka = float(popt[0])
        hill_n = float(popt[1])
        pka_stderr = float(np.sqrt(pcov[0, 0])) if np.isfinite(pcov[0, 0]) else 0.0
        hill_n_stderr = float(np.sqrt(pcov[1, 1])) if np.isfinite(pcov[1, 1]) else 0.0

    y_pred = henderson_hasselbalch(ph, pka, hill_n)
    residuals = y - y_pred
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0

    return TitrationFitResult(
        pka=pka,
        pka_stderr=pka_stderr,
        hill_n=hill_n,
        hill_n_stderr=hill_n_stderr,
        r_squared=float(r_squared),
        residuals=residuals,
    )
