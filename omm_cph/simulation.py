"""Simulation orchestration, lambda-trajectory reporting, and checkpointing."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


def _unwrap_array(val: Any) -> np.ndarray:
    """Convert an OpenMM Quantity sequence or array to a 1D float64 ndarray."""
    if hasattr(val, "value_in_unit"):
        val = val.value_in_unit(val.unit)
    return np.asarray([float(x) for x in val], dtype=np.float64)


def _unwrap_scalar(val: Any, unit_name: Optional[str] = None) -> float:
    """Convert an OpenMM scalar Quantity or float to plain float."""
    if hasattr(val, "value_in_unit"):
        if unit_name is not None:
            import openmm.unit as unit

            return float(val.value_in_unit(getattr(unit, unit_name)))
        return float(val.value_in_unit(val.unit))
    return float(val)


class LambdaReporter:
    """OpenMM ``Simulation`` reporter recording :math:`\\lambda` coordinates, derivatives, and energies.

    Compatible with ``openmm.app.Simulation.reporters`` and supports CSV and NPZ
    output formats.

    Parameters
    ----------
    file : str, pathlib.Path, or file-like
        Output file path or open text file handle (for CSV output).
    reportInterval : int
        Number of molecular dynamics steps between recorded frames.
    cph_force : openmm.ConstantPHForce
        Constant-pH force instance to query at each report interval.
    report_dvdl : bool, optional
        If ``True``, also record :math:`\\partial V / \\partial \\lambda` (default ``False``).
    report_energies : bool, optional
        If ``True``, also record ``energy_mm``, ``energy_ph``, and ``energy_dwp``
        (default ``False``).
    format : {'csv', 'npz'}, optional
        Output file format. Inferred from file extension if omitted.
    append : bool, optional
        If ``True`` and writing CSV to an existing file, append rows instead of
        overwriting (default ``False``).
    """

    def __init__(
        self,
        file: Union[str, Path, Any],
        reportInterval: int,
        cph_force: Any,
        report_dvdl: bool = False,
        report_energies: bool = False,
        format: Optional[str] = None,
        append: bool = False,
    ) -> None:
        if reportInterval <= 0:
            raise ValueError(f"reportInterval must be positive, got {reportInterval}")
        self._reportInterval = int(reportInterval)
        self.cph_force = cph_force
        self.report_dvdl = bool(report_dvdl)
        self.report_energies = bool(report_energies)
        self.append = bool(append)

        if isinstance(file, (str, Path)):
            self._path: Optional[Path] = Path(file)
            self._owns_file = True
            self._fh = None
        else:
            self._path = None
            self._owns_file = False
            self._fh = file

        if format is None:
            if self._path is not None and self._path.suffix.lower() == ".npz":
                self.format = "npz"
            else:
                self.format = "csv"
        else:
            self.format = format.lower()
            if self.format not in ("csv", "npz"):
                raise ValueError(f"Unsupported format '{format}'; expected 'csv' or 'npz'")

        self._csv_writer = None
        self._header_written = False

        # In-memory buffers for NPZ output
        self._steps: List[int] = []
        self._times_ps: List[float] = []
        self._lambdas: List[np.ndarray] = []
        self._dvdl: List[np.ndarray] = []
        self._energies: List[Tuple[float, float, float]] = []

        if self.format == "csv" and self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if (self.append and self._path.exists()) else "w"
            self._header_written = mode == "a" and self._path.stat().st_size > 0
            self._fh = self._path.open(mode, newline="", encoding="utf-8")
            self._csv_writer = csv.writer(self._fh)
        elif self.format == "csv" and self._fh is not None:
            self._csv_writer = csv.writer(self._fh)

    def describeNextReport(self, simulation: Any) -> Tuple[int, bool, bool, bool, bool]:
        """Return OpenMM ``(steps, positions, velocities, forces, energies)`` tuple."""
        steps = self._reportInterval - (simulation.currentStep % self._reportInterval)
        need_forces = self.report_dvdl or self.report_energies
        need_energies = self.report_energies
        return (steps, False, False, need_forces, need_energies)

    def report(self, simulation: Any, state: Any) -> None:
        """Record one frame of constant-pH observables."""
        step = int(simulation.currentStep)
        time_ps = _unwrap_scalar(state.getTime(), "picosecond")
        ctx = simulation.context

        lams = _unwrap_array(self.cph_force.getLambdas(ctx))
        dvdl = _unwrap_array(self.cph_force.getDvdl(ctx)) if self.report_dvdl else None
        energies = None
        if self.report_energies:
            e_mm, e_ph, e_dwp = self.cph_force.getLambdaPotentialEnergies(ctx)
            energies = (
                _unwrap_scalar(e_mm, "kilojoule_per_mole"),
                _unwrap_scalar(e_ph, "kilojoule_per_mole"),
                _unwrap_scalar(e_dwp, "kilojoule_per_mole"),
            )

        if self.format == "csv":
            assert self._csv_writer is not None
            if not self._header_written:
                n_coords = lams.size
                header = ["step", "time_ps"] + [f"lambda_{i}" for i in range(n_coords)]
                if self.report_dvdl:
                    header.extend(f"dvdl_{i}" for i in range(n_coords))
                if self.report_energies:
                    header.extend(["energy_mm", "energy_ph", "energy_dwp"])
                self._csv_writer.writerow(header)
                self._header_written = True

            row: List[Any] = [step, f"{time_ps:.6f}"] + [f"{v:.8f}" for v in lams]
            if dvdl is not None:
                row.extend(f"{v:.8f}" for v in dvdl)
            if energies is not None:
                row.extend(f"{v:.8f}" for v in energies)
            self._csv_writer.writerow(row)
            if self._fh is not None:
                self._fh.flush()
        else:
            self._steps.append(step)
            self._times_ps.append(time_ps)
            self._lambdas.append(lams)
            if dvdl is not None:
                self._dvdl.append(dvdl)
            if energies is not None:
                self._energies.append(energies)

    def flush(self) -> None:
        """Flush buffered output to disk."""
        if self.format == "csv":
            if self._fh is not None:
                self._fh.flush()
        elif self._path is not None and self._steps:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            payload: Dict[str, np.ndarray] = {
                "step": np.asarray(self._steps, dtype=np.int64),
                "time_ps": np.asarray(self._times_ps, dtype=np.float64),
                "lambdas": np.vstack(self._lambdas),
            }
            if self._dvdl:
                payload["dvdl"] = np.vstack(self._dvdl)
            if self._energies:
                e_arr = np.asarray(self._energies, dtype=np.float64)
                payload["energy_mm"] = e_arr[:, 0]
                payload["energy_ph"] = e_arr[:, 1]
                payload["energy_dwp"] = e_arr[:, 2]
            np.savez(self._path, **payload)

    def close(self) -> None:
        """Finalize output and close owned file handles."""
        self.flush()
        if self._owns_file and self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "LambdaReporter":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class ConstantPHSimulation:
    """Orchestration wrapper around ``openmm.app.Simulation`` and ``ConstantPHForce``.

    Parameters
    ----------
    topology : openmm.app.Topology
        Molecular topology of the simulated system.
    system : openmm.System
        OpenMM system containing ``cph_force``.
    integrator : openmm.Integrator
        OpenMM integrator used to advance Cartesian dynamics.
    cph_force : openmm.ConstantPHForce
        Constant-pH force instance attached to ``system``.
    platform : openmm.Platform, optional
        OpenMM execution platform. Selected automatically if omitted.
    platformProperties : dict of str to str, optional
        Platform-specific configuration properties.
    positions : openmm.unit.Quantity or array-like, optional
        Initial atomic coordinates.
    multisite_ph_tracking_states : sequence of tuple of (int, int), optional
        ``(group_type_index, state_index)`` pairs updated whenever :meth:`set_pH`
        is called.
    """

    def __init__(
        self,
        topology: Any,
        system: Any,
        integrator: Any,
        cph_force: Any,
        platform: Optional[Any] = None,
        platformProperties: Optional[Dict[str, str]] = None,
        positions: Optional[Any] = None,
        multisite_ph_tracking_states: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> None:
        from openmm import app

        self.cph_force = cph_force
        self.multisite_ph_tracking_states: List[Tuple[int, int]] = list(
            multisite_ph_tracking_states or []
        )
        kwargs: Dict[str, Any] = {}
        if platform is not None:
            kwargs["platform"] = platform
        if platformProperties is not None:
            kwargs["platformProperties"] = platformProperties
        self.simulation = app.Simulation(topology, system, integrator, **kwargs)
        if positions is not None:
            self.simulation.context.setPositions(positions)

    @classmethod
    def from_simulation(
        cls,
        simulation: Any,
        cph_force: Any,
        multisite_ph_tracking_states: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> "ConstantPHSimulation":
        """Wrap an already-constructed ``openmm.app.Simulation``."""
        obj = cls.__new__(cls)
        obj.simulation = simulation
        obj.cph_force = cph_force
        obj.multisite_ph_tracking_states = list(multisite_ph_tracking_states or [])
        return obj

    @property
    def context(self) -> Any:
        return self.simulation.context

    @property
    def topology(self) -> Any:
        return self.simulation.topology

    @property
    def system(self) -> Any:
        return self.simulation.system

    @property
    def integrator(self) -> Any:
        return self.simulation.integrator

    @property
    def reporters(self) -> List[Any]:
        return self.simulation.reporters

    @property
    def pH(self) -> float:
        return float(self.cph_force.getPH())

    def set_pH(self, pH: float) -> None:
        """Update simulation pH and any pH-tracking multisite reference states.

        Parameters
        ----------
        pH : float
            New target solution pH.
        """
        pH_val = float(pH)
        self.cph_force.setPH(pH_val)
        for type_idx, state_idx in self.multisite_ph_tracking_states:
            charges, _, coeffs = self.cph_force.getGroupTypeStateParameters(type_idx, state_idx)
            self.cph_force.setGroupTypeStateParameters(type_idx, state_idx, charges, pH_val, coeffs)
        self.cph_force.updateParametersInContext(self.context)

    def minimize(self, tolerance: float = 10.0, maxIterations: int = 0) -> None:
        """Minimize Cartesian energy with :math:`\\lambda` coordinates frozen.

        Parameters
        ----------
        tolerance : float or openmm.unit.Quantity, optional
            Force convergence tolerance in kJ/(mol*nm) (default ``10.0``).
        maxIterations : int, optional
            Maximum number of minimizer iterations; ``0`` runs until converged
            (default ``0``).
        """
        import openmm.unit as unit

        prev_cal = bool(self.cph_force.isCalibrationMode())
        self.cph_force.setCalibrationMode(True)
        self.cph_force.updateParametersInContext(self.context)
        try:
            tol = tolerance if hasattr(tolerance, "value_in_unit") else tolerance * unit.kilojoule_per_mole / unit.nanometer
            self.simulation.minimizeEnergy(tolerance=tol, maxIterations=maxIterations)
        finally:
            self.cph_force.setCalibrationMode(prev_cal)
            self.cph_force.updateParametersInContext(self.context)

    def equilibrate(
        self,
        steps: int,
        freeze_lambda: bool = True,
        temperature: Optional[float] = None,
    ) -> None:
        """Run equilibration steps, optionally holding :math:`\\lambda` coordinates fixed.

        Parameters
        ----------
        steps : int
            Number of molecular dynamics steps to run.
        freeze_lambda : bool, optional
            If ``True``, enable ``calibrationMode`` temporarily so :math:`\\lambda`
            coordinates remain fixed (default ``True``).
        temperature : float or openmm.unit.Quantity, optional
            If provided, initialize Cartesian velocities to this temperature in K.
        """
        if temperature is not None:
            self.context.setVelocitiesToTemperature(temperature)

        prev_cal = bool(self.cph_force.isCalibrationMode())
        if freeze_lambda:
            self.cph_force.setCalibrationMode(True)
            self.cph_force.updateParametersInContext(self.context)
        try:
            self.simulation.step(int(steps))
        finally:
            if freeze_lambda:
                self.cph_force.setCalibrationMode(prev_cal)
                self.cph_force.updateParametersInContext(self.context)

    def run_production(self, steps: int, pH: Optional[float] = None) -> None:
        """Run constant-pH production molecular dynamics steps.

        Parameters
        ----------
        steps : int
            Number of molecular dynamics steps to run.
        pH : float, optional
            If provided, update simulation pH before advancing dynamics.
        """
        if pH is not None:
            self.set_pH(pH)
        if self.cph_force.isCalibrationMode():
            self.cph_force.setCalibrationMode(False)
            self.cph_force.updateParametersInContext(self.context)
        self.simulation.step(int(steps))

    def get_lambdas(self) -> np.ndarray:
        return _unwrap_array(self.cph_force.getLambdas(self.context))

    def set_lambdas(self, lambdas: Sequence[float]) -> None:
        self.cph_force.setLambdas(self.context, [float(x) for x in lambdas])

    def get_lambda_velocities(self) -> np.ndarray:
        return _unwrap_array(self.cph_force.getLambdaVelocities(self.context))

    def set_lambda_velocities(self, velocities: Sequence[float]) -> None:
        self.cph_force.setLambdaVelocities(self.context, [float(x) for x in velocities])

    def get_dvdl(self) -> np.ndarray:
        return _unwrap_array(self.cph_force.getDvdl(self.context))

    def get_dvdl_components(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        comps = self.cph_force.getDvdlComponents(self.context)
        return tuple(_unwrap_array(c) for c in comps)  # type: ignore[return-value]

    def get_lambda_energies(self) -> Tuple[float, float, float]:
        e_mm, e_ph, e_dwp = self.cph_force.getLambdaPotentialEnergies(self.context)
        return (
            _unwrap_scalar(e_mm, "kilojoule_per_mole"),
            _unwrap_scalar(e_ph, "kilojoule_per_mole"),
            _unwrap_scalar(e_dwp, "kilojoule_per_mole"),
        )

    def save_checkpoint(self, path: Union[str, Path]) -> None:
        """Save Cartesian OpenMM checkpoint and :math:`\\lambda` state to a ZIP archive.

        Parameters
        ----------
        path : str or pathlib.Path
            Destination ZIP file path.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        chk_bytes = self.context.createCheckpoint()
        cph_meta = {
            "pH": self.pH,
            "currentStep": int(self.simulation.currentStep),
            "lambdas": self.get_lambdas().tolist(),
            "lambda_velocities": self.get_lambda_velocities().tolist(),
        }
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("openmm.chk", chk_bytes)
            zf.writestr("cph_state.json", json.dumps(cph_meta, indent=2))

    def load_checkpoint(self, path: Union[str, Path]) -> None:
        """Restore Cartesian OpenMM checkpoint and :math:`\\lambda` state from a ZIP archive.

        Parameters
        ----------
        path : str or pathlib.Path
            Path to a checkpoint ZIP archive created by :meth:`save_checkpoint`.
        """
        in_path = Path(path)
        with zipfile.ZipFile(in_path, "r") as zf:
            chk_bytes = zf.read("openmm.chk")
            cph_meta = json.loads(zf.read("cph_state.json").decode("utf-8"))

        self.context.loadCheckpoint(chk_bytes)
        self.simulation.currentStep = int(cph_meta["currentStep"])
        self.set_pH(float(cph_meta["pH"]))
        self.set_lambdas(cph_meta["lambdas"])
        self.set_lambda_velocities(cph_meta["lambda_velocities"])

    def run_ph_series(
        self,
        pH_values: Sequence[float],
        steps_per_ph: int,
        equilibration_steps_per_ph: int = 0,
        report_interval: int = 100,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[float, np.ndarray]:
        """Run a sequential titration series across target pH values.

        Parameters
        ----------
        pH_values : sequence of float
            Target pH values to sample sequentially.
        steps_per_ph : int
            Production steps per pH value.
        equilibration_steps_per_ph : int, optional
            Unrecorded equilibration steps after each pH switch (default ``0``).
        report_interval : int, optional
            Step interval between recorded :math:`\\lambda` frames (default ``100``).
        output_dir : str or pathlib.Path, optional
            If provided, save per-pH ``.npy`` trajectories to this directory.

        Returns
        -------
        dict of float to numpy.ndarray
            Mapping from pH value to recorded :math:`\\lambda` trajectory arrays.
        """
        if report_interval <= 0:
            raise ValueError("report_interval must be positive")
        results: Dict[float, np.ndarray] = {}
        out_dir = Path(output_dir) if output_dir is not None else None
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)

        for pH in pH_values:
            pH_f = float(pH)
            self.set_pH(pH_f)
            if equilibration_steps_per_ph > 0:
                self.run_production(equilibration_steps_per_ph)

            n_chunks = max(1, int(steps_per_ph) // int(report_interval))
            traj: List[np.ndarray] = []
            for _ in range(n_chunks):
                self.run_production(report_interval)
                traj.append(self.get_lambdas())

            rem = int(steps_per_ph) % int(report_interval)
            if rem > 0:
                self.run_production(rem)
                traj.append(self.get_lambdas())

            arr = np.vstack(traj)
            results[pH_f] = arr
            if out_dir is not None:
                np.save(out_dir / f"lambdas_pH_{pH_f:.2f}.npy", arr)

        return results
