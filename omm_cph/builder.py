"""System preparation and ``ConstantPHForce`` builder.

Automates titratable residue registration, scaled 1--4 exception discovery,
proton-buffer (``BUF``) particle insertion, carboxyl dihedral barrier lowering,
and charge-neutral ``ConstantPHForce`` assembly.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Collection, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .parameters import BufferSpec, ParameterLibrary, TitratableResidueType, default_charmm36m_library

WATER_RESIDUE_NAMES = frozenset({"HOH", "SOL", "WAT", "TIP3", "TIP3P", "SPC", "SPCE"})


@dataclass
class SiteMetadata:
    """Metadata describing a registered titratable site or collective buffer."""

    site_index: int
    type_name: str
    residue_index: Optional[int]
    residue_name: str
    chain_id: Optional[str]
    atom_names: List[str]
    particle_indices: List[int]
    initial_lambdas: List[float]
    barrier: float
    charge_constraint_group: int
    is_buffer: bool = False
    buffer_multiplier: int = 1


def _unwrap_quantity(val: Any, unit_attr: str) -> float:
    """Convert an OpenMM Quantity or float to a plain float."""
    if hasattr(val, "value_in_unit"):
        import openmm.unit as unit

        if unit_attr == "elementary_charge**2":
            target = unit.elementary_charge ** 2
        else:
            target = getattr(unit, unit_attr)
        return float(val.value_in_unit(target))
    return float(val)


def _positions_to_nm_array(positions: Any) -> np.ndarray:
    """Convert positions (Quantity, list of Vec3, or ndarray) to (N, 3) float64 nm."""
    if hasattr(positions, "value_in_unit"):
        import openmm.unit as unit

        positions = positions.value_in_unit(unit.nanometer)
    arr = np.asarray([[float(p[0]), float(p[1]), float(p[2])] for p in positions], dtype=np.float64)
    return arr


def _get_box_lengths_nm(topology: Any, system: Any) -> Optional[np.ndarray]:
    """Return orthorhombic box edge lengths in nm if periodic box vectors are set."""
    vecs = None
    if topology is not None and hasattr(topology, "getPeriodicBoxVectors"):
        vecs = topology.getPeriodicBoxVectors()
    if vecs is None and system is not None and hasattr(system, "usesPeriodicBoundaryConditions"):
        if system.usesPeriodicBoundaryConditions():
            vecs = system.getDefaultPeriodicBoxVectors()
    if vecs is None:
        return None
    lengths = np.array(
        [
            _unwrap_quantity(vecs[0][0], "nanometer"),
            _unwrap_quantity(vecs[1][1], "nanometer"),
            _unwrap_quantity(vecs[2][2], "nanometer"),
        ],
        dtype=np.float64,
    )
    if np.any(lengths <= 0.0):
        return None
    return lengths


def _min_image_distances(point: np.ndarray, others: np.ndarray, box: Optional[np.ndarray]) -> np.ndarray:
    """Compute Euclidean distances from ``point`` (3,) to ``others`` (M, 3)."""
    diff = others - point[np.newaxis, :]
    if box is not None:
        diff -= np.round(diff / box[np.newaxis, :]) * box[np.newaxis, :]
    return np.linalg.norm(diff, axis=1)


class ConstantPHBuilder:
    """High-level builder for preparing OpenMM constant-pH simulations."""

    def __init__(
        self,
        library: Optional[ParameterLibrary] = None,
        pH: float = 7.0,
        temperature: float = 300.0,
        lambda_mass: float = 5.0,
        thermostat_tau: float = 2.0,
        use_charge_constraints: bool = True,
        use_multisite_constraints: bool = True,
        calibration_mode: bool = False,
        check_lambda_bounds: bool = True,
        random_seed: int = 0,
    ) -> None:
        self.library: ParameterLibrary = library or default_charmm36m_library()
        self.pH = float(pH)
        self.temperature = float(temperature)
        self.lambda_mass = float(lambda_mass)
        self.thermostat_tau = float(thermostat_tau)
        self.use_charge_constraints = bool(use_charge_constraints)
        self.use_multisite_constraints = bool(use_multisite_constraints)
        self.calibration_mode = bool(calibration_mode)
        self.check_lambda_bounds = bool(check_lambda_bounds)
        self.random_seed = int(random_seed)

        self._sites: List[SiteMetadata] = []
        self._scaled_14_exceptions: List[Tuple[int, int, float]] = []
        self._ph_tracking_states: List[Tuple[int, int]] = []

    @property
    def sites(self) -> List[SiteMetadata]:
        """Return registered site metadata list."""
        return list(self._sites)

    @property
    def ph_tracking_states(self) -> List[Tuple[int, int]]:
        """Return ``(type_index, state_index)`` pairs whose reference_pka tracks simulation pH."""
        return list(self._ph_tracking_states)

    def titratable_atom_indices(self, include_buffer: bool = False) -> List[int]:
        """Return sorted list of particle indices belonging to registered sites."""
        indices: List[int] = []
        for s in self._sites:
            if s.is_buffer and not include_buffer:
                continue
            indices.extend(s.particle_indices)
        return sorted(set(indices))

    @staticmethod
    def _resolve_residue_atoms(
        residue: Any,
        required_names: Sequence[str],
    ) -> Tuple[List[str], List[int], List[str]]:
        """Map library atom names to topology atoms, handling CHARMM vs PDB v3 H naming.

        Supports methylene pairs (``HB1/HB2`` <-> ``HB2/HB3``, ``HG1/HG2`` <-> ``HG2/HG3``,
        ``HD1/HD2`` <-> ``HD2/HD3``, ``HE1/HE2`` <-> ``HE2/HE3``) and single thiol
        ``HG1`` <-> ``HG`` without ever aliasing two logical atoms to the same atom.
        """
        name_to_atom = {atom.name: atom for atom in residue.atoms()}
        req_set = set(required_names)
        alias_map: Dict[str, str] = {}

        # Methylene pairs: CHARMM (H*1, H*2) <-> PDB v3 / OpenMM Modeller (H*2, H*3)
        for prefix in ("HB", "HG", "HD", "HE"):
            h1, h2, h3 = f"{prefix}1", f"{prefix}2", f"{prefix}3"
            if h1 in req_set and h2 in req_set:
                if h1 not in name_to_atom and h2 in name_to_atom and h3 in name_to_atom:
                    alias_map[h1] = h2
                    alias_map[h2] = h3
            elif h2 in req_set and h3 in req_set:
                if h3 not in name_to_atom and h1 in name_to_atom and h2 in name_to_atom:
                    alias_map[h2] = h1
                    alias_map[h3] = h2

        # Single thiol hydrogen: CHARMM CYS HG1 <-> PDB v3 / Amber CYS HG
        if "HG1" in req_set and "HG2" not in req_set:
            if "HG1" not in name_to_atom and "HG" in name_to_atom:
                alias_map["HG1"] = "HG"
        elif "HG" in req_set and "HG" not in name_to_atom and "HG1" in name_to_atom:
            alias_map["HG"] = "HG1"

        # Backbone amide hydrogen: Amber/PDB v3 H <-> CHARMM HN
        if "H" in req_set and "H" not in name_to_atom and "HN" in name_to_atom:
            alias_map["H"] = "HN"
        elif "HN" in req_set and "HN" not in name_to_atom and "H" in name_to_atom:
            alias_map["HN"] = "H"

        resolved_names: List[str] = []
        particle_indices: List[int] = []
        missing: List[str] = []
        used_indices: Set[int] = set()
        for req in required_names:
            actual = alias_map.get(req, req)
            atom = name_to_atom.get(actual)
            if atom is None or int(atom.index) in used_indices:
                missing.append(req)
            else:
                resolved_names.append(actual)
                particle_indices.append(int(atom.index))
                used_indices.add(int(atom.index))
        return resolved_names, particle_indices, missing

    def register_site_from_residue(
        self,
        topology: Any,
        residue: Any,
        type_name: Optional[str] = None,
        initial_lambdas: Optional[Sequence[float]] = None,
        barrier: Optional[float] = None,
        charge_constraint_group: int = 0,
    ) -> SiteMetadata:
        """Register a titratable residue from an OpenMM ``Topology`` residue.

        Parameters
        ----------
        topology : openmm.app.Topology
            Topology containing ``residue``.
        residue : openmm.app.Residue
            Residue instance to register.
        type_name : str, optional
            Override for the parameter-library type name (for example,
            ``"ASP"``, ``"GLU"``, or ``"HIS"``). Inferred from ``residue.name``
            when omitted.
        initial_lambdas : sequence of float, optional
            Initial :math:`\\lambda` coordinates. Defaults to ``[0.0]`` for
            two-state residues and ``[1.0, 0.0, ...]`` for multisite residues.
        barrier : float, optional
            Double-well barrier height in kJ/mol. Defaults to
            ``res_type.default_barrier``.
        charge_constraint_group : int, optional
            Charge-neutrality constraint group index (default ``0``).

        Returns
        -------
        SiteMetadata
            Metadata describing the registered site.
        """
        res_type = self.library.resolve_residue_type(type_name or residue.name)
        resolved_names, particle_indices, missing = self._resolve_residue_atoms(
            residue, res_type.atom_names
        )
        if missing:
            raise ValueError(
                f"Residue {residue.name}{residue.id} (index {residue.index}) is missing "
                f"titratable atoms {missing} required for type '{res_type.name}'. "
                "Ensure protonated hydrogens are built in the topology before setup."
            )

        eff_barrier = float(res_type.default_barrier if barrier is None else barrier)

        if initial_lambdas is None:
            if res_type.is_multisite:
                init_lams = [1.0] + [0.0] * (res_type.num_states - 1)
            else:
                init_lams = [0.0]
        else:
            init_lams = [float(x) for x in initial_lambdas]

        if len(init_lams) != res_type.num_states:
            raise ValueError(
                f"Expected {res_type.num_states} initial lambda(s) for '{res_type.name}', "
                f"got {len(init_lams)}"
            )
        if res_type.is_multisite and abs(sum(init_lams) - 1.0) > 1e-5:
            raise ValueError(
                f"Multisite initial_lambdas for '{res_type.name}' must sum to 1.0, "
                f"got {sum(init_lams):.6f}"
            )

        chain_id = residue.chain.id if getattr(residue, "chain", None) is not None else None
        meta = SiteMetadata(
            site_index=len(self._sites),
            type_name=res_type.name,
            residue_index=int(residue.index),
            residue_name=str(residue.name),
            chain_id=str(chain_id) if chain_id is not None else None,
            atom_names=resolved_names,
            particle_indices=particle_indices,
            initial_lambdas=init_lams,
            barrier=eff_barrier,
            charge_constraint_group=int(charge_constraint_group),
            is_buffer=False,
            buffer_multiplier=1,
        )
        self._sites.append(meta)
        return meta

    def _compute_site_charges(self, site: SiteMetadata) -> List[float]:
        """Compute current interpolated charges for ``site`` at ``site.initial_lambdas``."""
        if site.is_buffer:
            buf = self.library.buffer
            lam = site.initial_lambdas[0]
            q = (1.0 - lam) * buf.q_min + lam * buf.q_max
            return [float(q)] * len(site.particle_indices)

        res_type = self.library.resolve_residue_type(site.type_name)
        q0 = res_type.ordered_state0_charges()
        n_atoms = len(q0)
        if not res_type.is_multisite:
            lam = site.initial_lambdas[0]
            q1 = res_type.ordered_state_charges(0)
            return [float((1.0 - lam) * a + lam * b) for a, b in zip(q0, q1)]

        out = [0.0] * n_atoms
        for k in range(res_type.num_states):
            lk = site.initial_lambdas[k]
            qk = res_type.ordered_state_charges(k)
            for idx in range(n_atoms):
                out[idx] += (1.0 - lk) * q0[idx] + lk * qk[idx]
        return out

    def _apply_initial_site_charges(self, nonbonded_force: Any) -> None:
        """Write interpolated initial charges for all registered sites to ``nonbonded_force``."""
        for site in self._sites:
            charges = self._compute_site_charges(site)
            for pidx, q_new in zip(site.particle_indices, charges):
                _, sig, eps = nonbonded_force.getParticleParameters(pidx)
                nonbonded_force.setParticleParameters(pidx, q_new, sig, eps)

    def discover_scaled_14_exceptions(
        self,
        topology: Any,
        nonbonded_force: Any,
        titratable_atoms: Optional[Collection[int]] = None,
        coulomb14_scale: float = 1.0,
        cph_force: Optional[Any] = None,
    ) -> List[Tuple[int, int, float]]:
        """Discover all 1-4 pairs involving at least one titratable atom.

        Finds all topological bond distance == 3 pairs ``(i, j)`` where at least
        one atom is in ``titratable_atoms``, ensures each exists as an exception in
        ``nonbonded_force`` (even when initial ``chargeProd == 0, epsilon == 0``),
        and optionally registers them via ``cph_force.addScaled14Exception``.
        """
        if titratable_atoms is None:
            tit_set: Set[int] = set(self.titratable_atom_indices(include_buffer=False))
        else:
            tit_set = {int(i) for i in titratable_atoms}

        if not tit_set:
            self._scaled_14_exceptions = []
            return []

        adj: Dict[int, List[int]] = {}
        for bond in topology.bonds():
            i = int(bond[0].index)
            j = int(bond[1].index)
            adj.setdefault(i, []).append(j)
            adj.setdefault(j, []).append(i)

        pairs_14: Set[Tuple[int, int]] = set()
        for src in tit_set:
            if src not in adj:
                continue
            dist: Dict[int, int] = {src: 0}
            queue: deque[int] = deque([src])
            while queue:
                curr = queue.popleft()
                d = dist[curr]
                if d == 3:
                    continue
                for nbr in adj.get(curr, ()):
                    if nbr not in dist:
                        dist[nbr] = d + 1
                        if d + 1 == 3:
                            a, b = (src, nbr) if src < nbr else (nbr, src)
                            pairs_14.add((a, b))
                        else:
                            queue.append(nbr)

        existing: Dict[Tuple[int, int], Tuple[int, float, Any, Any]] = {}
        for exc_idx in range(nonbonded_force.getNumExceptions()):
            p1, p2, qprod, sig, eps = nonbonded_force.getExceptionParameters(exc_idx)
            key = (p1, p2) if p1 < p2 else (p2, p1)
            existing[key] = (
                exc_idx,
                _unwrap_quantity(qprod, "elementary_charge**2") if hasattr(qprod, "value_in_unit") else float(qprod),
                sig,
                eps,
            )

        scale = float(coulomb14_scale)
        discovered: List[Tuple[int, int, float]] = []
        for p1, p2 in sorted(pairs_14):
            q1_raw, sig1_raw, eps1_raw = nonbonded_force.getParticleParameters(p1)
            q2_raw, sig2_raw, eps2_raw = nonbonded_force.getParticleParameters(p2)
            q1 = _unwrap_quantity(q1_raw, "elementary_charge")
            q2 = _unwrap_quantity(q2_raw, "elementary_charge")
            qprod_expected = scale * q1 * q2

            if (p1, p2) not in existing:
                sig1 = _unwrap_quantity(sig1_raw, "nanometer")
                sig2 = _unwrap_quantity(sig2_raw, "nanometer")
                eps1 = _unwrap_quantity(eps1_raw, "kilojoule_per_mole")
                eps2 = _unwrap_quantity(eps2_raw, "kilojoule_per_mole")
                sig14 = 0.5 * (sig1 + sig2)
                eps14 = math.sqrt(eps1 * eps2) if (eps1 > 0.0 and eps2 > 0.0) else 0.0
                nonbonded_force.addException(p1, p2, qprod_expected, sig14, eps14)
            else:
                exc_idx, old_qprod, old_sig, old_eps = existing[(p1, p2)]
                if abs(old_qprod - qprod_expected) > 1e-12:
                    nonbonded_force.setExceptionParameters(
                        exc_idx, p1, p2, qprod_expected, old_sig, old_eps
                    )

            discovered.append((p1, p2, scale))
            if cph_force is not None:
                cph_force.addScaled14Exception(p1, p2, scale)

        self._scaled_14_exceptions = discovered
        return discovered

    def recommended_buffer_count(
        self,
        nonbonded_force: Optional[Any] = None,
        charge_constraint_group: Optional[int] = None,
        headroom: float = 0.8,
    ) -> int:
        """Compute recommended ``BUF`` particle count with safety headroom.

        Defaults to at least ``max(2, ceil(1.5 * n_titratable_sites))``, and scales
        up so even the worst-case charge excursion across all protonation states
        keeps ``|q_buf| <= headroom * min(|q_min|, |q_max|)`` (i.e., ``lam_buf``
        inside ``[0.1, 0.9]`` for the default ``headroom=0.8``).
        """
        if not (0.0 < headroom <= 1.0):
            raise ValueError(f"headroom must be in (0, 1], got {headroom}")
        group_sites = [
            s for s in self._sites
            if not s.is_buffer
            and (charge_constraint_group is None or s.charge_constraint_group == charge_constraint_group)
        ]
        n_sites = len(group_sites)
        if n_sites == 0:
            return 2

        q_min_sum = 0.0
        q_max_sum = 0.0
        q_init_sum = 0.0
        for s in group_sites:
            res_type = self.library.resolve_residue_type(s.type_name)
            if res_type.is_multisite:
                qs = [res_type.net_charge(k) for k in range(res_type.num_states)]
            else:
                qs = [res_type.net_charge(None), res_type.net_charge(0)]
            q_min_sum += min(qs)
            q_max_sum += max(qs)
            q_init_sum += sum(self._compute_site_charges(s))

        fixed_charge = 0.0
        if nonbonded_force is not None:
            tit_indices = set(self.titratable_atom_indices(include_buffer=True))
            for pidx in range(nonbonded_force.getNumParticles()):
                if pidx not in tit_indices:
                    q_raw, _, _ = nonbonded_force.getParticleParameters(pidx)
                    fixed_charge += _unwrap_quantity(q_raw, "elementary_charge")

        worst_abs_charge = max(
            abs(fixed_charge + q_min_sum),
            abs(fixed_charge + q_max_sum),
            abs(fixed_charge + q_init_sum),
        )
        buf_spec = self.library.buffer
        max_abs_q_buf = min(abs(buf_spec.q_min), abs(buf_spec.q_max))
        if max_abs_q_buf <= 0.0:
            max_abs_q_buf = 0.5
        max_eff_q_buf = float(headroom) * max_abs_q_buf

        m_charge = math.ceil(worst_abs_charge / max_eff_q_buf - 1e-12)
        m_default = max(2, math.ceil(1.5 * n_sites))
        return max(m_default, m_charge)

    def add_buffer_particles(
        self,
        modeller_or_topology: Any,
        positions: Any,
        system: Any,
        nonbonded_force: Any,
        n_buffers: Optional[int] = None,
        min_solute_distance_nm: float = 0.6,
        charge_constraint_group: int = 0,
        use_buslaev_water_lj: bool = True,
    ) -> Tuple[List[int], np.ndarray]:
        """Insert or repurpose ``BUF`` proton-buffer particles in the system.

        If ``n_buffers`` bulk water molecules exist at distance
        ``>= min_solute_distance_nm`` from all non-water atoms, their oxygen atoms
        are repurposed as ``BUF`` particles (and their hydrogens zeroed out and
        unconstrained so particle indices stay intact). Otherwise, new ``BUF``
        particles are placed in the simulation box and appended to ``topology``,
        ``positions``, ``system``, and ``nonbonded_force``.

        Configures ``BUF`` mass (``12.011`` u), Buslaev et al. (2022) LJ
        parameters (purely repulsive ``C12`` with non-water and explicit TIP3P
        ``BUF-OT`` / ``BUF-HT`` via a ``CustomNonbondedForce`` interaction group
        when ``use_buslaev_water_lj=True``), and registers a collective ``BUF``
        site with ``is_buffer=True, buffer_multiplier=n_buffers`` and initial
        ``lambda_buf`` chosen so ``Q_tot = 0``.
        """
        if any(
            s.is_buffer and s.charge_constraint_group == charge_constraint_group
            for s in self._sites
        ):
            raise ValueError(
                f"A buffer site is already registered for charge_constraint_group={charge_constraint_group}"
            )

        topology = getattr(modeller_or_topology, "topology", modeller_or_topology)
        pos_nm = _positions_to_nm_array(positions)
        box = _get_box_lengths_nm(topology, system)

        # Ensure nonbonded_force reflects initial titratable site charges before neutrality calc
        self._apply_initial_site_charges(nonbonded_force)

        if n_buffers is None:
            n_buffers = self.recommended_buffer_count(
                nonbonded_force=nonbonded_force,
                charge_constraint_group=charge_constraint_group,
            )
        if n_buffers < 1:
            raise ValueError(f"n_buffers must be >= 1, got {n_buffers}")

        # Partition existing residues into solute vs bulk water
        water_residues: List[Any] = []
        solute_indices: List[int] = []
        water_o_indices: Set[int] = set()
        water_h_indices: Set[int] = set()
        for res in topology.residues():
            if res.name.strip().upper() in WATER_RESIDUE_NAMES:
                water_residues.append(res)
                for atom in res.atoms():
                    elem_sym = atom.element.symbol.upper() if atom.element is not None else ""
                    if elem_sym == "O" or atom.name.upper().startswith("O"):
                        water_o_indices.add(int(atom.index))
                    elif elem_sym == "H" or atom.name.upper().startswith("H"):
                        water_h_indices.add(int(atom.index))
            else:
                for atom in res.atoms():
                    solute_indices.append(int(atom.index))

        # Find bulk waters >= min_solute_distance_nm from solute
        solute_pos = pos_nm[solute_indices] if solute_indices else np.empty((0, 3), dtype=np.float64)
        candidates: List[Tuple[float, Any, int]] = []
        for res in water_residues:
            atoms = list(res.atoms())
            o_atoms = [
                a for a in atoms
                if (a.element is not None and a.element.symbol.upper() == "O")
                or a.name.upper().startswith("O")
            ]
            if not o_atoms:
                continue
            o_idx = int(o_atoms[0].index)
            if solute_pos.shape[0] > 0:
                dists = _min_image_distances(pos_nm[o_idx], solute_pos, box)
                d_min = float(np.min(dists))
            else:
                d_min = float("inf")
            if d_min >= min_solute_distance_nm:
                candidates.append((d_min, res, o_idx))

        buf_spec: BufferSpec = self.library.buffer
        buf_indices: List[int] = []
        disabled_atoms: Set[int] = set()

        if len(candidates) >= n_buffers:
            # Evenly space selection across candidates sorted by distance descending
            candidates.sort(key=lambda item: -item[0])
            step = max(1, len(candidates) // n_buffers)
            chosen = [candidates[i * step] for i in range(n_buffers)]
            chosen_atom_set: Set[int] = set()
            for _, res, o_idx in chosen:
                buf_indices.append(o_idx)
                water_o_indices.discard(o_idx)
                for atom in res.atoms():
                    idx = int(atom.index)
                    chosen_atom_set.add(idx)
                    if idx != o_idx:
                        disabled_atoms.add(idx)
                        water_h_indices.discard(idx)

            # Remove constraints on repurposed water molecules
            for c_idx in range(system.getNumConstraints() - 1, -1, -1):
                p1, p2, _ = system.getConstraintParameters(c_idx)
                if p1 in chosen_atom_set or p2 in chosen_atom_set:
                    system.removeConstraint(c_idx)

            for o_idx in buf_indices:
                system.setParticleMass(o_idx, buf_spec.mass)
            for h_idx in disabled_atoms:
                system.setParticleMass(h_idx, 0.0)
                nonbonded_force.setParticleParameters(h_idx, 0.0, 0.1, 0.0)
        else:
            # Place new BUF particles cleanly in the box
            from openmm import app

            chain = topology.addChain("BUF")
            box_span = box if box is not None else np.array([3.0, 3.0, 3.0], dtype=np.float64)
            new_coords: List[np.ndarray] = []
            existing_pos = pos_nm.copy()
            grid_n = max(2, math.ceil(n_buffers ** (1.0 / 3.0)) + 2)
            placed = 0
            for ix in range(grid_n):
                for iy in range(grid_n):
                    for iz in range(grid_n):
                        if placed >= n_buffers:
                            break
                        pt = box_span * np.array(
                            [(ix + 0.5) / grid_n, (iy + 0.5) / grid_n, (iz + 0.5) / grid_n],
                            dtype=np.float64,
                        )
                        if existing_pos.shape[0] > 0:
                            d_all = _min_image_distances(pt, existing_pos, box)
                            if float(np.min(d_all)) < min_solute_distance_nm:
                                continue
                        new_coords.append(pt)
                        existing_pos = np.vstack([existing_pos, pt[np.newaxis, :]]) if existing_pos.size else pt[np.newaxis, :]
                        placed += 1
                    if placed >= n_buffers:
                        break
                if placed >= n_buffers:
                    break

            # Fallback if grid couldn't satisfy min_solute_distance_nm
            while len(new_coords) < n_buffers:
                idx_f = len(new_coords)
                pt = box_span * np.array(
                    [
                        ((idx_f * 0.6180339887) % 1.0),
                        ((idx_f * 0.3819660113) % 1.0),
                        ((idx_f * 0.7236067977) % 1.0),
                    ],
                    dtype=np.float64,
                )
                new_coords.append(pt)

            for k_idx, pt in enumerate(new_coords):
                res = topology.addResidue(buf_spec.name, chain)
                atom = topology.addAtom(buf_spec.name, app.Element.getBySymbol("C"), res)
                pidx = system.addParticle(buf_spec.mass)
                assert pidx == int(atom.index)
                nonbonded_force.addParticle(0.0, buf_spec.sigma_nonwater, 0.0)
                buf_indices.append(int(pidx))
            pos_nm = np.vstack([pos_nm, np.asarray(new_coords, dtype=np.float64)]) if pos_nm.size else np.asarray(new_coords, dtype=np.float64)
            if hasattr(modeller_or_topology, "positions"):
                import openmm
                import openmm.unit as unit

                modeller_or_topology.positions = [
                    openmm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in pos_nm
                ] * unit.nanometer

        # Compute total non-buffer charge and initial buffer lambda for Q_tot == 0
        buf_set = set(buf_indices)
        q_nonbuf = 0.0
        for pidx in range(nonbonded_force.getNumParticles()):
            if pidx not in buf_set:
                q_raw, _, _ = nonbonded_force.getParticleParameters(pidx)
                q_nonbuf += _unwrap_quantity(q_raw, "elementary_charge")

        q_buf_init = -q_nonbuf / float(n_buffers)
        if q_buf_init < buf_spec.q_min - 1e-6 or q_buf_init > buf_spec.q_max + 1e-6:
            raise ValueError(
                f"n_buffers={n_buffers} is too small to neutralize Q_nonbuf={q_nonbuf:.4f} e "
                f"(requires q_buf={q_buf_init:.4f} e outside [{buf_spec.q_min}, {buf_spec.q_max}])"
            )
        lam_buf_init = (q_buf_init - buf_spec.q_min) / (buf_spec.q_max - buf_spec.q_min)
        lam_buf_init = min(1.0, max(0.0, float(lam_buf_init)))

        if use_buslaev_water_lj:
            import openmm

            for bidx in buf_indices:
                nonbonded_force.setParticleParameters(bidx, q_buf_init, buf_spec.sigma_nonwater, 0.0)

            c6_ot = 4.0 * buf_spec.epsilon_ot * (buf_spec.sigma_ot ** 6)
            c12_ot = 4.0 * buf_spec.epsilon_ot * (buf_spec.sigma_ot ** 12)
            c6_ht = 4.0 * buf_spec.epsilon_ht * (buf_spec.sigma_ht ** 6)
            c12_ht = 4.0 * buf_spec.epsilon_ht * (buf_spec.sigma_ht ** 12)

            custom_nb = openmm.CustomNonbondedForce(
                "c12/r^12 - c6/r^6;"
                "c12 = is_buf1*c122 + (1 - is_buf1)*c121*is_buf2;"
                "c6 = is_buf1*c62 + (1 - is_buf1)*c61*is_buf2"
            )
            custom_nb.addPerParticleParameter("is_buf")
            custom_nb.addPerParticleParameter("c6")
            custom_nb.addPerParticleParameter("c12")

            nb_method = nonbonded_force.getNonbondedMethod()
            if nb_method == openmm.NonbondedForce.NoCutoff:
                custom_nb.setNonbondedMethod(openmm.CustomNonbondedForce.NoCutoff)
            elif nb_method == openmm.NonbondedForce.CutoffNonPeriodic:
                custom_nb.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffNonPeriodic)
            else:
                custom_nb.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffPeriodic)
            custom_nb.setCutoffDistance(nonbonded_force.getCutoffDistance())
            if hasattr(nonbonded_force, "getUseSwitchingFunction") and nonbonded_force.getUseSwitchingFunction():
                custom_nb.setUseSwitchingFunction(True)
                custom_nb.setSwitchingDistance(nonbonded_force.getSwitchingDistance())
            custom_nb.setUseLongRangeCorrection(False)

            active_partners: Set[int] = set()
            for pidx in range(system.getNumParticles()):
                if pidx in buf_set:
                    custom_nb.addParticle([1.0, 0.0, buf_spec.c12_nonwater])
                    active_partners.add(pidx)
                elif pidx in disabled_atoms:
                    custom_nb.addParticle([0.0, 0.0, 0.0])
                elif pidx in water_o_indices:
                    custom_nb.addParticle([0.0, c6_ot, c12_ot])
                    active_partners.add(pidx)
                elif pidx in water_h_indices:
                    custom_nb.addParticle([0.0, c6_ht, c12_ht])
                    active_partners.add(pidx)
                else:
                    custom_nb.addParticle([0.0, 0.0, buf_spec.c12_nonwater])
                    active_partners.add(pidx)

            for e_idx in range(nonbonded_force.getNumExceptions()):
                ep1, ep2, _, _, _ = nonbonded_force.getExceptionParameters(e_idx)
                custom_nb.addExclusion(int(ep1), int(ep2))

            custom_nb.addInteractionGroup(buf_set, active_partners)
            system.addForce(custom_nb)
        else:
            for bidx in buf_indices:
                nonbonded_force.setParticleParameters(
                    bidx, q_buf_init, buf_spec.sigma_nonwater, buf_spec.epsilon_nonwater
                )

        # Register collective buffer site
        meta = SiteMetadata(
            site_index=len(self._sites),
            type_name=buf_spec.name,
            residue_index=None,
            residue_name=buf_spec.name,
            chain_id=None,
            atom_names=[buf_spec.name] * n_buffers,
            particle_indices=buf_indices,
            initial_lambdas=[lam_buf_init],
            barrier=0.0,
            charge_constraint_group=int(charge_constraint_group),
            is_buffer=True,
            buffer_multiplier=int(n_buffers),
        )
        self._sites.append(meta)
        return buf_indices, pos_nm

    def lower_carboxyl_dihedral_barriers(
        self,
        system: Any,
        topology: Any,
        residue_indices: Optional[Collection[int]] = None,
        target_barrier_kj: float = 4.0,
    ) -> int:
        """Lower ASP and GLU carboxyl C--O--H dihedral barriers for fast syn/anti sampling.

        Identifies ``PeriodicTorsionForce`` terms centered on carboxyl C--O bonds
        with terminal carboxyl hydrogens (``HD1``/``HD2`` for ``ASP``,
        ``HE1``/``HE2`` for ``GLU``) and caps their barrier height ``k`` at
        ``target_barrier_kj``.

        Parameters
        ----------
        system : openmm.System
            System containing ``PeriodicTorsionForce`` instances.
        topology : openmm.app.Topology
            Molecular topology corresponding to ``system``.
        residue_indices : collection of int, optional
            If provided, restrict modifications to these residue indices.
        target_barrier_kj : float, optional
            Maximum barrier height in kJ/mol (default ``4.0``).

        Returns
        -------
        int
            Number of modified torsion terms.
        """
        import openmm

        target_res_set = set(residue_indices) if residue_indices is not None else None
        carboxyl_torsion_atoms: List[Tuple[Set[int], Set[int]]] = []
        # Each tuple: (central_bond_atom_indices, carboxyl_hydrogen_indices)
        for res in topology.residues():
            if target_res_set is not None and int(res.index) not in target_res_set:
                continue
            rname = res.name.strip().upper()
            atoms = {a.name: int(a.index) for a in res.atoms()}
            if rname in ("ASP", "ASPP", "ASH"):
                h_set = {atoms[h] for h in ("HD1", "HD2") if h in atoms}
                if "CG" in atoms and h_set:
                    for o_name in ("OD1", "OD2"):
                        if o_name in atoms:
                            carboxyl_torsion_atoms.append(({atoms["CG"], atoms[o_name]}, h_set))
            elif rname in ("GLU", "GLUP", "GLUH", "GLH"):
                h_set = {atoms[h] for h in ("HE1", "HE2") if h in atoms}
                if "CD" in atoms and h_set:
                    for o_name in ("OE1", "OE2"):
                        if o_name in atoms:
                            carboxyl_torsion_atoms.append(({atoms["CD"], atoms[o_name]}, h_set))

        if not carboxyl_torsion_atoms:
            return 0

        modified = 0
        for force in system.getForces():
            if not isinstance(force, openmm.PeriodicTorsionForce):
                continue
            for tidx in range(force.getNumTorsions()):
                p1, p2, p3, p4, per, phase, k_raw = force.getTorsionParameters(tidx)
                k_val = _unwrap_quantity(k_raw, "kilojoule_per_mole")
                central = {p2, p3}
                ends = {p1, p4}
                if any(central == c_bond and (ends & h_set) for c_bond, h_set in carboxyl_torsion_atoms):
                    if k_val > target_barrier_kj:
                        force.setTorsionParameters(
                            tidx, p1, p2, p3, p4, per, phase, float(target_barrier_kj)
                        )
                        modified += 1
        return modified

    def build_constant_ph_force(
        self,
        system: Any,
        topology: Any,
        nonbonded_force: Any,
        coulomb14_scale: Optional[float] = None,
        attach_to_system: bool = True,
    ) -> Tuple[Any, List[SiteMetadata]]:
        """Assemble ``ConstantPHForce``, verify charge neutrality, and attach to ``system``.

        Parameters
        ----------
        system : openmm.System
            OpenMM system to attach the force to.
        topology : openmm.app.Topology
            Molecular topology matching ``system``.
        nonbonded_force : openmm.NonbondedForce
            Nonbonded force whose charges and 1--4 exceptions are coupled to
            ``ConstantPHForce``.
        coulomb14_scale : float, optional
            1--4 Coulomb scaling factor. Defaults to ``self.library.coulomb14_scale``.
        attach_to_system : bool, optional
            If ``True``, call ``system.addForce(cph_force)`` (default ``True``).

        Returns
        -------
        tuple of (openmm.ConstantPHForce, list of SiteMetadata)
            Configured constant-pH force and registered site metadata.
        """
        import openmm

        if not self._sites:
            raise ValueError("No titratable sites registered in ConstantPHBuilder")

        self._apply_initial_site_charges(nonbonded_force)

        if self.use_charge_constraints:
            has_buffer = any(s.is_buffer for s in self._sites)
            if not has_buffer:
                raise ValueError(
                    "use_charge_constraints=True requires a buffer site; "
                    "call add_buffer_particles(...) or set use_charge_constraints=False."
                )
            total_q = 0.0
            for pidx in range(nonbonded_force.getNumParticles()):
                q_raw, _, _ = nonbonded_force.getParticleParameters(pidx)
                total_q += _unwrap_quantity(q_raw, "elementary_charge")
            if abs(total_q) > 1e-4:
                raise ValueError(
                    f"System total charge is {total_q:.6f} e (!= 0) with use_charge_constraints=True"
                )

        cph = openmm.ConstantPHForce()
        cph.setPH(self.pH)
        cph.setTemperature(self.temperature)
        cph.setLambdaMass(self.lambda_mass)
        cph.setThermostatTau(self.thermostat_tau)
        cph.setCalibrationMode(self.calibration_mode)
        cph.setUseMultiStateConstraints(self.use_multisite_constraints)
        cph.setUseChargeConstraints(self.use_charge_constraints)
        cph.setRandomNumberSeed(self.random_seed)
        cph.setCheckLambdaBounds(self.check_lambda_bounds)

        type_map: Dict[str, int] = {}
        self._ph_tracking_states = []
        for site in self._sites:
            if site.type_name in type_map:
                continue
            if site.is_buffer:
                buf = self.library.buffer
                g_idx = cph.addGroupType(buf.name, 1, [buf.q_min])
                cph.setGroupTypeStateParameters(
                    g_idx, 0, [buf.q_max], self.pH, list(buf.dvdl_coefficients)
                )
                type_map[site.type_name] = g_idx
            else:
                res_type = self.library.resolve_residue_type(site.type_name)
                g_idx = cph.addGroupType(
                    res_type.name, res_type.num_states, res_type.ordered_state0_charges()
                )
                for st_idx, st in enumerate(res_type.states):
                    if st.reference_pka is None:
                        ref_pka = self.pH
                        self._ph_tracking_states.append((g_idx, st_idx))
                    else:
                        ref_pka = float(st.reference_pka)
                    cph.setGroupTypeStateParameters(
                        g_idx,
                        st_idx,
                        st.ordered_charges(res_type.atom_names),
                        ref_pka,
                        list(st.dvdl_coefficients),
                    )
                type_map[site.type_name] = g_idx

        for site in self._sites:
            cph.addSite(
                type_map[site.type_name],
                site.particle_indices,
                site.initial_lambdas,
                site.barrier,
                site.charge_constraint_group,
                site.is_buffer,
                site.buffer_multiplier,
            )

        eff_coulomb14_scale = (
            float(self.library.coulomb14_scale)
            if coulomb14_scale is None
            else float(coulomb14_scale)
        )
        self.discover_scaled_14_exceptions(
            topology=topology,
            nonbonded_force=nonbonded_force,
            titratable_atoms=self.titratable_atom_indices(include_buffer=False),
            coulomb14_scale=eff_coulomb14_scale,
            cph_force=cph,
        )

        # Ensure every CustomNonbondedForce in the system has identical exclusions
        nb_exclusions = set()
        for e_idx in range(nonbonded_force.getNumExceptions()):
            ep1, ep2, _, _, _ = nonbonded_force.getExceptionParameters(e_idx)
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

        if attach_to_system:
            system.addForce(cph)

        return cph, list(self._sites)
