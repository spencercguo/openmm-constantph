"""Exact pH replica-exchange molecular dynamics (pH-REMD) for ``ConstantPHForce``.

Implements Hamiltonian replica exchange along a ladder of pH states using the
continuous :math:`\\lambda`-dynamics chemical potential
:math:`V^{\\mathrm{pH}}(\\boldsymbol{\\lambda}; \\mathrm{pH})`. Because only
:math:`V^{\\mathrm{pH}}` depends on pH, exchange probabilities are evaluated
directly from each replica's :math:`\\lambda` vector without recomputing
Cartesian electrostatics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .calibration import BOLTZ_KJ_MOL_K


@dataclass
class CoordPHSpec:
    """Parameters required to evaluate :math:`V^{\\mathrm{pH}}(\\lambda_c; \\mathrm{pH})` for one coordinate.

    Attributes
    ----------
    coord_index : int
        Index of the coordinate in the flattened :math:`\\lambda` vector.
    ref_pka : float or None
        Reference :math:`\\mathrm{p}K_a`, or ``None`` for pH-tracking states and buffers.
    st : float
        Double-well steepness parameter :math:`s_t`.
    a : float
        Double-well width parameter :math:`a`.
    is_buffer : bool
        Whether the coordinate belongs to a collective buffer site.
    """

    coord_index: int
    ref_pka: Optional[float]
    st: float
    a: float
    is_buffer: bool = False


@dataclass
class PHREMDResult:
    """Outputs and exchange diagnostics from a pH-REMD simulation.

    Attributes
    ----------
    pH_values : numpy.ndarray
        Target pH ladder, shape ``(R,)``.
    trajectories_by_ph : dict of float to numpy.ndarray
        Demultiplexed :math:`\\lambda` trajectories keyed by pH value.
    replica_ph_history : numpy.ndarray
        Assigned pH-state index for each replica at every production cycle,
        shape ``(n_cycles, R)``.
    pair_attempts : numpy.ndarray
        Number of swap attempts for each adjacent pH pair, shape ``(R - 1,)``.
    pair_accepts : numpy.ndarray
        Number of accepted swaps for each adjacent pH pair, shape ``(R - 1,)``.
    """

    pH_values: np.ndarray
    trajectories_by_ph: Dict[float, np.ndarray]
    replica_ph_history: np.ndarray
    pair_attempts: np.ndarray
    pair_accepts: np.ndarray

    @property
    def acceptance_rates(self) -> np.ndarray:
        """Per-neighbor-pair exchange acceptance probability in ``[0, 1]``."""
        with np.errstate(divide="ignore", invalid="ignore"):
            rates = np.where(
                self.pair_attempts > 0,
                self.pair_accepts / np.maximum(self.pair_attempts, 1),
                0.0,
            )
        return rates


def evaluate_ph_potential_coord(
    x: float,
    pH: float,
    ref_pka: Optional[float],
    temperature: float,
    st: float,
    a: float,
) -> float:
    """Evaluate single-coordinate :math:`V^{\\mathrm{pH}}(x; \\mathrm{pH})` in kJ/mol.

    Matches ``ConstantPHMath::pHPotential`` in the OpenMM C++ core.

    Parameters
    ----------
    x : float
        Current :math:`\\lambda` coordinate value.
    pH : float
        Target solution pH.
    ref_pka : float or None
        Reference :math:`\\mathrm{p}K_a`. Returns ``0.0`` when ``None``.
    temperature : float
        Reference temperature in K.
    st : float
        Double-well steepness parameter :math:`s_t`.
    a : float
        Double-well width parameter :math:`a`.

    Returns
    -------
    float
        Chemical potential energy in kJ/mol.
    """
    if ref_pka is None:
        return 0.0
    exp_arg = (
        -5.0 * st * (x - 2.0 * a)
        if ref_pka > pH
        else -5.0 * st * (x - 1.0 + 2.0 * a)
    )
    prefactor = BOLTZ_KJ_MOL_K * temperature * math.log(10.0) * (ref_pka - pH)
    if exp_arg > 5.0:
        e = math.exp(-exp_arg)
        return prefactor * e / (1.0 + e)
    e = math.exp(exp_arg)
    return prefactor / (1.0 + e)


def evaluate_ph_potential(
    lambdas: Sequence[float],
    pH: float,
    coord_specs: Sequence[CoordPHSpec],
    temperature: float,
) -> float:
    """Evaluate total :math:`V^{\\mathrm{pH}}(\\boldsymbol{\\lambda}; \\mathrm{pH})` in kJ/mol.

    Parameters
    ----------
    lambdas : sequence of float
        Full vector of :math:`\\lambda` coordinates.
    pH : float
        Target solution pH.
    coord_specs : sequence of CoordPHSpec
        Per-coordinate metadata from :func:`extract_coord_ph_specs`.
    temperature : float
        Reference temperature in K.

    Returns
    -------
    float
        Total pH chemical potential energy in kJ/mol.
    """
    total = 0.0
    for spec in coord_specs:
        if spec.is_buffer or spec.ref_pka is None:
            continue
        total += evaluate_ph_potential_coord(
            float(lambdas[spec.coord_index]),
            float(pH),
            spec.ref_pka,
            float(temperature),
            spec.st,
            spec.a,
        )
    return total


def extract_coord_ph_specs(
    cph_force: Any,
    ph_tracking_states: Optional[Sequence[Tuple[int, int]]] = None,
) -> List[CoordPHSpec]:
    """Extract per-coordinate pH potential metadata from an OpenMM ``ConstantPHForce``.

    Parameters
    ----------
    cph_force : openmm.ConstantPHForce
        Configured constant-pH force instance.
    ph_tracking_states : sequence of tuple of (int, int), optional
        ``(group_type_index, state_index)`` pairs for multisite reference states
        whose reference :math:`\\mathrm{p}K_a` tracks simulation pH.

    Returns
    -------
    list of CoordPHSpec
        Per-coordinate specifications aligned with ``cph_force.getLambdas()``.
    """
    import openmm

    tracking_set = set(ph_tracking_states or ())
    specs: List[CoordPHSpec] = []
    c_idx = 0
    for site_idx in range(cph_force.getNumSites()):
        gtype, _, _, barrier, _, is_buf, _ = cph_force.getSiteParameters(site_idx)
        _, n_states, _ = cph_force.getGroupTypeParameters(gtype)
        if is_buf:
            st_val, a_val = 0.0, 0.0
        else:
            import openmm.unit as unit

            b_val = (
                float(barrier.value_in_unit(unit.kilojoule_per_mole))
                if hasattr(barrier, "value_in_unit")
                else float(barrier)
            )
            dwp = openmm.ConstantPHForce.computeDwpParameters(b_val)
            st_val = float(dwp[4])
            a_val = float(dwp[6])
        for k in range(n_states):
            if is_buf or (gtype, k) in tracking_set:
                ref_pka: Optional[float] = None
            else:
                _, raw_pka, _ = cph_force.getGroupTypeStateParameters(gtype, k)
                ref_pka = float(raw_pka)
            specs.append(
                CoordPHSpec(
                    coord_index=c_idx,
                    ref_pka=ref_pka,
                    st=st_val,
                    a=a_val,
                    is_buffer=bool(is_buf),
                )
            )
            c_idx += 1
    return specs


class PHReplicaExchange:
    """Coordinate pH-REMD across a list of ``ConstantPHSimulation`` replicas.

    Each replica runs an independent OpenMM ``Context`` initialized at one pH
    value on the ladder. At each exchange cycle, every replica advances by
    ``steps_per_cycle`` MD steps, records its lambda vector into its assigned
    pH state's trajectory, and attempts nearest-neighbor pH swaps using the
    exact Metropolis criterion on ``V^pH``.
    """

    def __init__(
        self,
        replicas: Sequence[Any],
        pH_values: Sequence[float],
        temperature: float = 300.0,
        coord_specs: Optional[Sequence[CoordPHSpec]] = None,
        seed: int = 0,
    ) -> None:
        """Create a pH replica-exchange coordinator.

        Parameters
        ----------
        replicas : sequence of ConstantPHSimulation
            Independent constant-pH simulations (at least two).
        pH_values : sequence of float
            Target pH ladder with the same length as ``replicas``.
        temperature : float, optional
            Simulation temperature in K (default ``300.0``).
        coord_specs : sequence of CoordPHSpec, optional
            Pre-extracted coordinate metadata. Extracted from ``replicas[0]``
            if omitted.
        seed : int, optional
            Random number generator seed for Metropolis swap decisions (default ``0``).
        """
        if len(replicas) < 2:
            raise ValueError("pH-REMD requires at least 2 replicas")
        if len(replicas) != len(pH_values):
            raise ValueError(
                f"Number of replicas ({len(replicas)}) must match pH_values ({len(pH_values)})"
            )
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}")

        self.replicas: List[Any] = list(replicas)
        self.pH_values: np.ndarray = np.asarray([float(p) for p in pH_values], dtype=np.float64)
        self.temperature: float = float(temperature)
        self.rng = np.random.default_rng(seed)

        if coord_specs is not None:
            self.coord_specs: List[CoordPHSpec] = list(coord_specs)
        else:
            rep0 = self.replicas[0]
            self.coord_specs = extract_coord_ph_specs(
                rep0.cph_force,
                ph_tracking_states=getattr(rep0, "multisite_ph_tracking_states", None),
            )

        n_rep = len(self.replicas)
        self.replica_to_state: List[int] = list(range(n_rep))
        self.state_to_replica: List[int] = list(range(n_rep))

        # Assign initial pH to each replica
        for r_idx, rep in enumerate(self.replicas):
            rep.set_pH(float(self.pH_values[r_idx]))

    def attempt_neighbor_swaps(
        self,
        parity: int,
        lambdas_by_replica: Sequence[np.ndarray],
        pair_attempts: np.ndarray,
        pair_accepts: np.ndarray,
    ) -> int:
        """Attempt Metropolis swaps between adjacent pH states ``(s, s + 1)`` with ``s % 2 == parity``."""
        n_states = len(self.pH_values)
        beta = 1.0 / (BOLTZ_KJ_MOL_K * self.temperature)
        n_accepted = 0

        for s_left in range(parity % 2, n_states - 1, 2):
            s_right = s_left + 1
            r_left = self.state_to_replica[s_left]
            r_right = self.state_to_replica[s_right]

            ph_left = float(self.pH_values[s_left])
            ph_right = float(self.pH_values[s_right])
            lam_left = lambdas_by_replica[r_left]
            lam_right = lambdas_by_replica[r_right]

            u_old = evaluate_ph_potential(
                lam_left, ph_left, self.coord_specs, self.temperature
            ) + evaluate_ph_potential(
                lam_right, ph_right, self.coord_specs, self.temperature
            )
            u_new = evaluate_ph_potential(
                lam_left, ph_right, self.coord_specs, self.temperature
            ) + evaluate_ph_potential(
                lam_right, ph_left, self.coord_specs, self.temperature
            )
            delta = beta * (u_new - u_old)

            pair_attempts[s_left] += 1
            if delta <= 0.0 or float(self.rng.random()) < math.exp(-delta):
                pair_accepts[s_left] += 1
                n_accepted += 1
                self.state_to_replica[s_left] = r_right
                self.state_to_replica[s_right] = r_left
                self.replica_to_state[r_left] = s_right
                self.replica_to_state[r_right] = s_left
                self.replicas[r_left].set_pH(ph_right)
                self.replicas[r_right].set_pH(ph_left)

        return n_accepted

    def run(
        self,
        n_cycles: int,
        steps_per_cycle: int = 500,
        equilibration_cycles: int = 0,
        output_dir: Optional[Union[str, Path]] = None,
        progress_interval: int = 0,
        save_interval: int = 0,
    ) -> PHREMDResult:
        """Run equilibration and production exchange cycles and return demultiplexed trajectories.

        Parameters
        ----------
        n_cycles : int
            Number of production exchange cycles.
        steps_per_cycle : int, optional
            Molecular dynamics steps executed per replica per cycle (default ``500``).
        equilibration_cycles : int, optional
            Unrecorded equilibration cycles run before production (default ``0``).
        output_dir : str or pathlib.Path, optional
            Directory where demultiplexed ``.npy`` trajectories and
            ``remd_diagnostics.npz`` are written.
        progress_interval : int, optional
            If positive, print progress every ``progress_interval`` cycles.
        save_interval : int, optional
            If positive and ``output_dir`` is set, flush partial trajectories
            and diagnostics every ``save_interval`` production cycles.

        Returns
        -------
        PHREMDResult
            Demultiplexed trajectories, replica pH history, and acceptance counts.
        """
        if n_cycles <= 0:
            raise ValueError(f"n_cycles must be positive, got {n_cycles}")
        if steps_per_cycle <= 0:
            raise ValueError(f"steps_per_cycle must be positive, got {steps_per_cycle}")

        import time

        n_rep = len(self.replicas)
        pair_attempts = np.zeros(n_rep - 1, dtype=np.int64)
        pair_accepts = np.zeros(n_rep - 1, dtype=np.int64)
        trajs_by_state: List[List[np.ndarray]] = [[] for _ in range(n_rep)]
        history: List[List[int]] = []

        def _flush_outputs() -> None:
            if output_dir is None or not history:
                return
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            for s_idx in range(n_rep):
                ph = float(self.pH_values[s_idx])
                np.save(out_path / f"remd_lambdas_pH_{ph:.2f}.npy", np.vstack(trajs_by_state[s_idx]))
            np.savez(
                out_path / "remd_diagnostics.npz",
                pH_values=self.pH_values,
                replica_ph_history=np.asarray(history, dtype=np.int64),
                pair_attempts=pair_attempts,
                pair_accepts=pair_accepts,
            )

        t0 = time.perf_counter()
        total_cycles = int(equilibration_cycles) + int(n_cycles)
        for cyc in range(total_cycles):
            lambdas_by_rep: List[np.ndarray] = []
            for rep in self.replicas:
                rep.run_production(int(steps_per_cycle))
                lambdas_by_rep.append(np.asarray(rep.get_lambdas(), dtype=np.float64))

            if cyc >= equilibration_cycles:
                for r_idx, lam_vec in enumerate(lambdas_by_rep):
                    s_idx = self.replica_to_state[r_idx]
                    trajs_by_state[s_idx].append(lam_vec)
                history.append(list(self.replica_to_state))

            self.attempt_neighbor_swaps(
                parity=cyc % 2,
                lambdas_by_replica=lambdas_by_rep,
                pair_attempts=pair_attempts if cyc >= equilibration_cycles else np.zeros_like(pair_attempts),
                pair_accepts=pair_accepts if cyc >= equilibration_cycles else np.zeros_like(pair_accepts),
            )

            done_cyc = cyc + 1
            if progress_interval > 0 and (done_cyc % progress_interval == 0 or done_cyc == total_cycles):
                phase = "equil" if done_cyc <= equilibration_cycles else "prod"
                elapsed = time.perf_counter() - t0
                rates = np.where(pair_attempts > 0, pair_accepts / np.maximum(pair_attempts, 1), 0.0)
                print(
                    f"  [pH-REMD {phase}] cycle {done_cyc}/{total_cycles} "
                    f"({elapsed:.1f}s) | acc={np.round(rates, 2).tolist()}",
                    flush=True,
                )
            if (
                save_interval > 0
                and output_dir is not None
                and cyc >= equilibration_cycles
                and (len(history) % save_interval == 0)
            ):
                _flush_outputs()

        trajectories_by_ph: Dict[float, np.ndarray] = {
            float(self.pH_values[s_idx]): np.vstack(trajs_by_state[s_idx])
            for s_idx in range(n_rep)
        }
        history_arr = np.asarray(history, dtype=np.int64)

        _flush_outputs()

        return PHREMDResult(
            pH_values=self.pH_values.copy(),
            trajectories_by_ph=trajectories_by_ph,
            replica_ph_history=history_arr,
            pair_attempts=pair_attempts,
            pair_accepts=pair_accepts,
        )
