"""Constant-pH parameter library and built-in titratable residue definitions.

Provides data structures and force-field parameter libraries for continuous
constant-pH molecular dynamics (CpHMD), following Aho et al. (*J. Chem. Theory
Comput.* 2022), Buslaev et al. (*J. Chem. Theory Comput.* 2022), and Jansen et
al. (*J. Chem. Inf. Model.* 2024).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union


@dataclass
class TitratableStateSpec:
    """Specification of a single protonation state within a titratable residue type.

    For two-state residues (single :math:`\\lambda` coordinate), one
    ``TitratableStateSpec`` represents state 1 (deprotonated, ``lambda = 1``),
    while state 0 (protonated, ``lambda = 0``) is stored in
    ``TitratableResidueType.state0_charges``. For K-state multisite residues
    (such as three-state histidine with ``HSP``, ``HSD``, and ``HSE``),
    ``TitratableResidueType.states`` holds ``K`` entries corresponding to
    ``lambda_0, ..., lambda_{K-1}``.

    Attributes
    ----------
    name : str
        Human-readable state identifier (for example, ``"ASP_deprot"`` or ``"HSP"``).
    charges : dict of str to float
        Mapping from atom name to partial charge in elementary charge ``e``.
    reference_pka : float or None
        Model-compound reference :math:`\\mathrm{p}K_a`. For the reference state
        of a multisite residue, ``None`` indicates that ``referencePka`` tracks
        the simulation pH.
    dvdl_coefficients : list of float
        Descending-order polynomial coefficients for
        :math:`dV^{\\mathrm{MM}} / d\\lambda_k` in kJ/mol.
    """

    name: str
    charges: Dict[str, float]
    reference_pka: Optional[float]
    dvdl_coefficients: List[float] = field(default_factory=lambda: [0.0])

    def ordered_charges(self, atom_names: Sequence[str]) -> List[float]:
        """Return partial charges ordered according to ``atom_names``."""
        missing = [a for a in atom_names if a not in self.charges]
        if missing:
            raise KeyError(
                f"State '{self.name}' is missing charges for atoms: {missing}"
            )
        return [float(self.charges[a]) for a in atom_names]


@dataclass
class TitratableResidueType:
    """Parameter definition for a chemical titratable residue type.

    Attributes
    ----------
    name : str
        Canonical group-type name (for example, ``"ASP"``, ``"GLU"``, or ``"HIS"``).
    atom_names : list of str
        Ordered list of titratable atom names in the residue.
    state0_charges : dict of str to float
        Partial charges for ``state0`` (protonated state for two-state residues;
        common zero baseline for multisite residues).
    states : list of TitratableStateSpec
        Protonation state specifications (length 1 for two-state, length ``K >= 2``
        for K-state multisite).
    residue_names : list of str
        Topology residue name aliases mapped to this group type.
    default_barrier : float
        Default double-well barrier height in kJ/mol.
    calibrated : bool
        ``True`` if ``dvdl_coefficients`` have been calibrated for the target
        force field, water model, and electrostatic settings.
    """

    name: str
    atom_names: List[str]
    state0_charges: Dict[str, float]
    states: List[TitratableStateSpec]
    residue_names: List[str] = field(default_factory=list)
    default_barrier: float = 5.0
    calibrated: bool = False

    def __post_init__(self) -> None:
        if len(set(self.atom_names)) != len(self.atom_names):
            raise ValueError(f"Duplicate atom names in residue type '{self.name}'")
        if not self.states:
            raise ValueError(f"Residue type '{self.name}' must define at least one state")
        missing_s0 = [a for a in self.atom_names if a not in self.state0_charges]
        if missing_s0:
            raise ValueError(
                f"Residue type '{self.name}' state0_charges missing atoms: {missing_s0}"
            )
        for st in self.states:
            missing = [a for a in self.atom_names if a not in st.charges]
            if missing:
                raise ValueError(
                    f"Residue type '{self.name}' state '{st.name}' missing atoms: {missing}"
                )
        if not self.residue_names:
            self.residue_names = [self.name]

    @property
    def num_states(self) -> int:
        """Number of ``ConstantPHForce`` state parameter sets (1 for 2-state, K for multisite)."""
        return len(self.states)

    @property
    def is_multisite(self) -> bool:
        """Return True if this residue uses K >= 2 constrained multisite coordinates."""
        return len(self.states) > 1

    def ordered_state0_charges(self) -> List[float]:
        """Return ``state0_charges`` ordered by ``atom_names``."""
        return [float(self.state0_charges[a]) for a in self.atom_names]

    def ordered_state_charges(self, state_index: int) -> List[float]:
        """Return state ``state_index`` charges ordered by ``atom_names``."""
        return self.states[state_index].ordered_charges(self.atom_names)

    def net_charge(self, state_index: Optional[int] = None) -> float:
        """Return total charge (e) of state0 (if ``state_index is None``) or state ``state_index``."""
        if state_index is None:
            return float(sum(self.state0_charges[a] for a in self.atom_names))
        st = self.states[state_index]
        return float(sum(st.charges[a] for a in self.atom_names))

    def delta_charges(self) -> List[float]:
        """Return charge derivative ``sum_a (q_a^(k) - q_a^(0))`` for each coordinate ``k``."""
        q0 = self.net_charge(None)
        return [self.net_charge(k) - q0 for k in range(self.num_states)]


@dataclass
class BufferSpec:
    """Parameters for the charge-neutralizing proton buffer particle (``BUF``).

    Follows Buslaev et al. (*J. Chem. Theory Comput.* 2022):

    - Mass: ``12.011`` u
    - Charge range: ``[-0.5, +0.5]`` e
    - Purely repulsive C12 interaction with non-water atoms (C6 = 0)
    - Explicit TIP3P water Lennard-Jones interactions:
      ``BUF-OT`` (``sigma = 0.28253`` nm, ``epsilon = 1.59548`` kJ/mol) and
      ``BUF-HT`` (``sigma = 0.145`` nm, ``epsilon = 0.400`` kJ/mol)
    """

    name: str = "BUF"
    mass: float = 12.011
    q_min: float = -0.5
    q_max: float = 0.5
    sigma_nonwater: float = 0.35
    epsilon_nonwater: float = 0.400
    c12_nonwater: float = 4.0 * 0.400 * (0.35 ** 12)
    sigma_ot: float = 0.28253
    epsilon_ot: float = 1.59548
    sigma_ht: float = 0.145
    epsilon_ht: float = 0.400
    dvdl_coefficients: List[float] = field(default_factory=lambda: [0.0])
    calibrated: bool = False

    @property
    def delta_q(self) -> float:
        """Charge change per buffer copy from lambda=0 to lambda=1."""
        return float(self.q_max - self.q_min)


@dataclass
class ParameterLibrary:
    """Collection of titratable residue definitions and buffer parameters."""

    residues: Dict[str, TitratableResidueType]
    buffer: BufferSpec = field(default_factory=BufferSpec)
    forcefield_name: str = "CHARMM36m"
    coulomb14_scale: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def resolve_residue_type(self, name: str) -> TitratableResidueType:
        """Look up a ``TitratableResidueType`` by canonical name or residue alias."""
        upper = name.strip().upper()
        if upper in self.residues:
            return self.residues[upper]
        for res_type in self.residues.values():
            if upper in [r.upper() for r in res_type.residue_names]:
                return res_type
        raise KeyError(
            f"Unknown titratable residue/type '{name}'. "
            f"Available types: {sorted(self.residues.keys())}"
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this parameter library to a JSON-compatible dictionary."""
        out: Dict[str, Any] = {
            "forcefield_name": self.forcefield_name,
            "coulomb14_scale": float(self.coulomb14_scale),
            "buffer": asdict(self.buffer),
            "residues": {
                k: asdict(v) for k, v in self.residues.items()
            },
        }
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ParameterLibrary":
        """Reconstruct a ``ParameterLibrary`` from a dictionary."""
        buf_data = dict(data.get("buffer", {}))
        buffer = BufferSpec(**buf_data)
        residues: Dict[str, TitratableResidueType] = {}
        for key, rdata in data.get("residues", {}).items():
            states = [
                TitratableStateSpec(**st) for st in rdata["states"]
            ]
            residues[key] = TitratableResidueType(
                name=rdata["name"],
                atom_names=list(rdata["atom_names"]),
                state0_charges={k: float(v) for k, v in rdata["state0_charges"].items()},
                states=states,
                residue_names=list(rdata.get("residue_names", [rdata["name"]])),
                default_barrier=float(rdata.get("default_barrier", 5.0)),
                calibrated=bool(rdata.get("calibrated", False)),
            )
        return cls(
            residues=residues,
            buffer=buffer,
            forcefield_name=str(data.get("forcefield_name", "CHARMM36m")),
            coulomb14_scale=float(data.get("coulomb14_scale", 1.0)),
            metadata=dict(data.get("metadata", {})),
        )


def default_charmm36m_library() -> ParameterLibrary:
    """Build the built-in uncalibrated CHARMM36m constant-pH parameter library.

    Includes ``ASP``, ``GLU``, three-state ``HIS``, ``LYS``, ``TYR``, ``CYS``,
    and the ``BUF`` proton buffer.

    Returns
    -------
    ParameterLibrary
        Uncalibrated CHARMM36m charge templates (``calibrated=False``).

    Notes
    -----
    For production simulations with CHARMM36m + TIP3P, use
    :func:`calibrated_charmm36m_library`, or calibrate custom settings with
    :mod:`omm_cph.calibration`.
    """
    asp = TitratableResidueType(
        name="ASP",
        atom_names=["CB", "HB1", "HB2", "CG", "OD1", "OD2", "HD2"],
        state0_charges={
            "CB": -0.21,
            "HB1": 0.09,
            "HB2": 0.09,
            "CG": 0.75,
            "OD1": -0.55,
            "OD2": -0.61,
            "HD2": 0.44,
        },
        states=[
            TitratableStateSpec(
                name="ASP_deprot",
                charges={
                    "CB": -0.28,
                    "HB1": 0.09,
                    "HB2": 0.09,
                    "CG": 0.62,
                    "OD1": -0.76,
                    "OD2": -0.76,
                    "HD2": 0.00,
                },
                reference_pka=3.65,
                # Reference values from gromacs-constantph cardiatoxinV_constant_ph_input.dat
                dvdl_coefficients=[-30.711, 557.15, -150.29, 178.81],
            )
        ],
        residue_names=["ASP", "ASPP", "ASH"],
        default_barrier=5.0,
        calibrated=False,
    )

    glu = TitratableResidueType(
        name="GLU",
        atom_names=["CG", "HG1", "HG2", "CD", "OE1", "OE2", "HE2"],
        state0_charges={
            "CG": -0.21,
            "HG1": 0.09,
            "HG2": 0.09,
            "CD": 0.75,
            "OE1": -0.55,
            "OE2": -0.61,
            "HE2": 0.44,
        },
        states=[
            TitratableStateSpec(
                name="GLU_deprot",
                charges={
                    "CG": -0.28,
                    "HG1": 0.09,
                    "HG2": 0.09,
                    "CD": 0.62,
                    "OE1": -0.76,
                    "OE2": -0.76,
                    "HE2": 0.00,
                },
                reference_pka=4.25,
                # Reference values from gromacs-constantph GLU_constant_ph_input.dat
                dvdl_coefficients=[-18.677, 587.47, -210.99, 225.81],
            )
        ],
        residue_names=["GLU", "GLUP", "GLUH", "GLH"],
        default_barrier=5.0,
        calibrated=False,
    )

    his_atoms = [
        "CB", "HB1", "HB2", "CG", "ND1", "HD1",
        "CE1", "HE1", "NE2", "HE2", "CD2", "HD2",
    ]
    his = TitratableResidueType(
        name="HIS",
        atom_names=his_atoms,
        state0_charges={a: 0.0 for a in his_atoms},
        states=[
            TitratableStateSpec(
                name="HSP",
                charges={
                    "CB": -0.05,
                    "HB1": 0.09,
                    "HB2": 0.09,
                    "CG": 0.19,
                    "ND1": -0.51,
                    "HD1": 0.44,
                    "CE1": 0.32,
                    "HE1": 0.18,
                    "NE2": -0.51,
                    "HE2": 0.44,
                    "CD2": 0.19,
                    "HD2": 0.13,
                },
                # Multisite reference state: tracks simulation pH
                reference_pka=None,
                dvdl_coefficients=[0.0],
            ),
            TitratableStateSpec(
                name="HSD",
                charges={
                    "CB": -0.09,
                    "HB1": 0.09,
                    "HB2": 0.09,
                    "CG": -0.05,
                    "ND1": -0.36,
                    "HD1": 0.32,
                    "CE1": 0.25,
                    "HE1": 0.13,
                    "NE2": -0.70,
                    "HE2": 0.00,
                    "CD2": 0.22,
                    "HD2": 0.10,
                },
                reference_pka=6.92,
                dvdl_coefficients=[0.0],
            ),
            TitratableStateSpec(
                name="HSE",
                charges={
                    "CB": -0.08,
                    "HB1": 0.09,
                    "HB2": 0.09,
                    "CG": 0.22,
                    "ND1": -0.70,
                    "HD1": 0.00,
                    "CE1": 0.25,
                    "HE1": 0.13,
                    "NE2": -0.36,
                    "HE2": 0.32,
                    "CD2": -0.05,
                    "HD2": 0.09,
                },
                reference_pka=6.53,
                dvdl_coefficients=[0.0],
            ),
        ],
        residue_names=["HIS", "HSP", "HSD", "HSE", "HIP", "HID", "HIE"],
        default_barrier=2.5,
        calibrated=False,
    )

    lys = TitratableResidueType(
        name="LYS",
        atom_names=["CE", "HE1", "HE2", "NZ", "HZ1", "HZ2", "HZ3"],
        state0_charges={
            "CE": 0.21,
            "HE1": 0.05,
            "HE2": 0.05,
            "NZ": -0.30,
            "HZ1": 0.33,
            "HZ2": 0.33,
            "HZ3": 0.33,
        },
        states=[
            TitratableStateSpec(
                name="LYS_deprot",
                charges={
                    "CE": 0.13,
                    "HE1": 0.075,
                    "HE2": 0.075,
                    "NZ": -0.96,
                    "HZ1": 0.34,
                    "HZ2": 0.34,
                    "HZ3": 0.00,
                },
                reference_pka=10.4,
                dvdl_coefficients=[0.0],
            )
        ],
        residue_names=["LYS", "LSN", "LYN"],
        default_barrier=5.0,
        calibrated=False,
    )

    tyr = TitratableResidueType(
        name="TYR",
        atom_names=[
            "CG", "CD1", "HD1", "CE1", "HE1",
            "CD2", "HD2", "CE2", "HE2", "CZ", "OH", "HH",
        ],
        state0_charges={
            "CG": 0.000,
            "CD1": -0.115,
            "HD1": 0.115,
            "CE1": -0.115,
            "HE1": 0.115,
            "CD2": -0.115,
            "HD2": 0.115,
            "CE2": -0.115,
            "HE2": 0.115,
            "CZ": 0.110,
            "OH": -0.540,
            "HH": 0.430,
        },
        states=[
            TitratableStateSpec(
                name="TYR_deprot",
                # CGenFF-derived phenolate delocalized charges summing to -1.000 e
                charges={
                    "CG": -0.140,
                    "CD1": -0.140,
                    "HD1": 0.090,
                    "CE1": -0.220,
                    "HE1": 0.100,
                    "CD2": -0.140,
                    "HD2": 0.090,
                    "CE2": -0.220,
                    "HE2": 0.100,
                    "CZ": 0.240,
                    "OH": -0.760,
                    "HH": 0.000,
                },
                reference_pka=9.8,
                dvdl_coefficients=[0.0],
            )
        ],
        residue_names=["TYR", "TYM", "TYD"],
        default_barrier=5.0,
        calibrated=False,
    )

    cys = TitratableResidueType(
        name="CYS",
        atom_names=["CB", "HB1", "HB2", "SG", "HG1"],
        state0_charges={
            "CB": -0.11,
            "HB1": 0.09,
            "HB2": 0.09,
            "SG": -0.23,
            "HG1": 0.16,
        },
        states=[
            TitratableStateSpec(
                name="CYS_deprot",
                charges={
                    "CB": -0.38,
                    "HB1": 0.09,
                    "HB2": 0.09,
                    "SG": -0.80,
                    "HG1": 0.00,
                },
                reference_pka=8.55,
                dvdl_coefficients=[0.0],
            )
        ],
        residue_names=["CYS", "CYM", "CYSD", "CYH"],
        default_barrier=5.0,
        calibrated=False,
    )

    return ParameterLibrary(
        residues={
            "ASP": asp,
            "GLU": glu,
            "HIS": his,
            "LYS": lys,
            "TYR": tyr,
            "CYS": cys,
        },
        buffer=BufferSpec(),
        forcefield_name="CHARMM36m",
    )


def default_amber14sb_library() -> ParameterLibrary:
    """Build the built-in Amber ff14SB + TIP3P constant-pH parameter library.

    Uses sidechain-only RESP partial charges derived from OpenMM's
    ``amber14/protein.ff14SB.xml`` with ``coulomb14_scale = 1.0 / 1.2``
    (``0.8333333333333334``):

    Backbone atoms (``N``, ``H``, ``CA``, ``HA``, ``C``, ``O``) stay fixed at
    their protonated ``amber14/protein.ff14SB.xml`` values (omitted from
    ``atom_names``), and the small backbone charge residual between protonated
    and deprotonated templates is absorbed into ``CB`` so ``ΔQ = -1.0000 e`` is
    strictly confined to the side chain. This preserves model-compound-to-protein
    1–4 electrostatic transferability (matching Amber ``constph.lib`` and
    Sequeira et al., *J. Chem. Theory Comput.* 2024, ``st-AMBER 14SB``).

    - ``ASP`` (2-state ``ASH`` -> ``ASP``, pKa=3.65, ΔQ = -1 e, backbone fixed)
    - ``GLU`` (2-state ``GLH`` -> ``GLU``, pKa=4.25, ΔQ = -1 e, backbone fixed)
    - ``HIS`` (3-state multisite ``HIP``/``HID``/``HIE``, pKa=[None, 6.92, 6.53],
      sidechain Q=[+0.9427, -0.0573, -0.0573] e; full Q=[+1, 0, 0] e)
    - ``LYS`` (2-state ``LYS`` -> ``LYN``, pKa=10.4, ΔQ = -1 e, backbone fixed)
    - ``TYR`` (2-state ``TYR`` -> ``TYM``, pKa=9.8, ΔQ = -1 e; ring/hydroxyl
      atoms only; protonated state uses exact ``amber14/protein.ff14SB.xml``
      RESP charges, while deprotonated ``TYR_deprot`` uses phenolate-delocalized
      charges since ``amber14/protein.ff14SB.xml`` omits ``TYM``)
    - ``CYS`` (2-state ``CYS`` -> ``CYM``, pKa=8.55, ΔQ = -1 e, backbone fixed)
    - ``BUF`` (Buslaev et al. 2022 proton buffer)

    Note:
        All ``dvdl_coefficients`` ship as ``[0.0]`` placeholders (``calibrated=False``);
        calibrate for Amber ff14SB + TIP3P using ``omm_cph.calibration`` before
        production pKa calculations.
    """
    asp_atoms = [
        "CB", "HB2", "HB3", "CG", "OD1", "OD2", "HD2",
    ]
    asp = TitratableResidueType(
        name="ASP",
        atom_names=asp_atoms,
        state0_charges={
            "CB": -0.0316, "HB2": 0.0488, "HB3": 0.0488,
            "CG": 0.6462, "OD1": -0.5554, "OD2": -0.6376, "HD2": 0.4747,
        },
        states=[
            TitratableStateSpec(
                name="ASP_deprot",
                # Backbone residual (-0.1480 e) absorbed into CB (-0.0303 - 0.1480 = -0.1783)
                charges={
                    "CB": -0.1783, "HB2": -0.0122, "HB3": -0.0122,
                    "CG": 0.7994, "OD1": -0.8014, "OD2": -0.8014, "HD2": 0.0000,
                },
                reference_pka=3.65,
                dvdl_coefficients=[0.0],
            )
        ],
        residue_names=["ASP", "ASH", "ASPP"],
        default_barrier=5.0,
        calibrated=False,
    )

    glu_atoms = [
        "CB", "HB2", "HB3", "CG", "HG2", "HG3", "CD", "OE1", "OE2", "HE2",
    ]
    glu = TitratableResidueType(
        name="GLU",
        atom_names=glu_atoms,
        state0_charges={
            "CB": -0.0071, "HB2": 0.0256, "HB3": 0.0256,
            "CG": -0.0174, "HG2": 0.0430, "HG3": 0.0430,
            "CD": 0.6801, "OE1": -0.5838, "OE2": -0.6511, "HE2": 0.4641,
        },
        states=[
            TitratableStateSpec(
                name="GLU_deprot",
                # Backbone residual (-0.0958 e) absorbed into CB (0.0560 - 0.0958 = -0.0398)
                charges={
                    "CB": -0.0398, "HB2": -0.0173, "HB3": -0.0173,
                    "CG": 0.0136, "HG2": -0.0425, "HG3": -0.0425,
                    "CD": 0.8054, "OE1": -0.8188, "OE2": -0.8188, "HE2": 0.0000,
                },
                reference_pka=4.25,
                dvdl_coefficients=[0.0],
            )
        ],
        residue_names=["GLU", "GLH", "GLUP", "GLUH"],
        default_barrier=5.0,
        calibrated=False,
    )

    his_atoms = [
        "CB", "HB2", "HB3", "CG", "ND1", "HD1",
        "CE1", "HE1", "NE2", "HE2", "CD2", "HD2",
    ]
    his = TitratableResidueType(
        name="HIS",
        atom_names=his_atoms,
        state0_charges={a: 0.0 for a in his_atoms},
        states=[
            TitratableStateSpec(
                name="HIP",
                charges={
                    "CB": -0.0414, "HB2": 0.0810, "HB3": 0.0810,
                    "CG": -0.0012, "ND1": -0.1513, "HD1": 0.3866,
                    "CE1": -0.0170, "HE1": 0.2681, "NE2": -0.1718, "HE2": 0.3911,
                    "CD2": -0.1141, "HD2": 0.2317,
                },
                reference_pka=None,
                dvdl_coefficients=[0.0],
            ),
            TitratableStateSpec(
                name="HID",
                # Backbone residual vs HIP (-0.0648 e) absorbed into CB (-0.0462 - 0.0648 = -0.1110)
                charges={
                    "CB": -0.1110, "HB2": 0.0402, "HB3": 0.0402,
                    "CG": -0.0266, "ND1": -0.3811, "HD1": 0.3649,
                    "CE1": 0.2057, "HE1": 0.1392, "NE2": -0.5727, "HE2": 0.0000,
                    "CD2": 0.1292, "HD2": 0.1147,
                },
                reference_pka=6.92,
                dvdl_coefficients=[0.0],
            ),
            TitratableStateSpec(
                name="HIE",
                # Backbone residual vs HIP (-0.0938 e) absorbed into CB (-0.0074 - 0.0938 = -0.1012)
                charges={
                    "CB": -0.1012, "HB2": 0.0367, "HB3": 0.0367,
                    "CG": 0.1868, "ND1": -0.5432, "HD1": 0.0000,
                    "CE1": 0.1635, "HE1": 0.1435, "NE2": -0.2795, "HE2": 0.3339,
                    "CD2": -0.2207, "HD2": 0.1862,
                },
                reference_pka=6.53,
                dvdl_coefficients=[0.0],
            ),
        ],
        residue_names=["HIS", "HIP", "HID", "HIE", "HSP", "HSD", "HSE"],
        default_barrier=2.5,
        calibrated=False,
    )

    lys_atoms = [
        "CB", "HB2", "HB3", "CG", "HG2", "HG3", "CD", "HD2", "HD3",
        "CE", "HE2", "HE3", "NZ", "HZ1", "HZ2", "HZ3",
    ]
    lys = TitratableResidueType(
        name="LYS",
        atom_names=lys_atoms,
        state0_charges={
            "CB": -0.0094, "HB2": 0.0362, "HB3": 0.0362,
            "CG": 0.0187, "HG2": 0.0103, "HG3": 0.0103,
            "CD": -0.0479, "HD2": 0.0621, "HD3": 0.0621,
            "CE": -0.0143, "HE2": 0.1135, "HE3": 0.1135,
            "NZ": -0.3854, "HZ1": 0.3400, "HZ2": 0.3400, "HZ3": 0.3400,
        },
        states=[
            TitratableStateSpec(
                name="LYS_deprot",
                # Backbone residual (-0.06116 e) absorbed into CB (-0.04845 - 0.06116 = -0.10961)
                charges={
                    "CB": -0.10961, "HB2": 0.0340, "HB3": 0.0340,
                    "CG": 0.06612, "HG2": 0.01041, "HG3": 0.01041,
                    "CD": -0.03768, "HD2": 0.01155, "HD3": 0.01155,
                    "CE": 0.32604, "HE2": -0.03358, "HE3": -0.03358,
                    "NZ": -1.03581, "HZ1": 0.0000, "HZ2": 0.38604, "HZ3": 0.38604,
                },
                reference_pka=10.4,
                dvdl_coefficients=[0.0],
            )
        ],
        residue_names=["LYS", "LYN", "LSN"],
        default_barrier=5.0,
        calibrated=False,
    )

    tyr_atoms = [
        "CG", "CD1", "HD1", "CE1", "HE1", "CZ", "OH", "HH",
        "CE2", "HE2", "CD2", "HD2",
    ]
    tyr = TitratableResidueType(
        name="TYR",
        atom_names=tyr_atoms,
        state0_charges={
            "CG": -0.0011, "CD1": -0.1906, "HD1": 0.1699,
            "CE1": -0.2341, "HE1": 0.1656, "CZ": 0.3226,
            "OH": -0.5579, "HH": 0.3992,
            "CE2": -0.2341, "HE2": 0.1656, "CD2": -0.1906, "HD2": 0.1699,
        },
        states=[
            TitratableStateSpec(
                name="TYR_deprot",
                # amber14/protein.ff14SB.xml omits TYM; backbone and CB/HB2/HB3 stay fixed
                # while -1.0000 e is delocalized symmetrically over the phenolate ring (HH=0.0).
                charges={
                    "CG": -0.1411, "CD1": -0.2156, "HD1": 0.1399,
                    "CE1": -0.3341, "HE1": 0.1306, "CZ": 0.5024,
                    "OH": -0.8185, "HH": 0.0000,
                    "CE2": -0.3341, "HE2": 0.1306, "CD2": -0.2156, "HD2": 0.1399,
                },
                reference_pka=9.8,
                dvdl_coefficients=[0.0],
            )
        ],
        residue_names=["TYR", "TYM", "TYD"],
        default_barrier=5.0,
        calibrated=False,
    )

    cys_atoms = [
        "CB", "HB2", "HB3", "SG", "HG",
    ]
    cys = TitratableResidueType(
        name="CYS",
        atom_names=cys_atoms,
        state0_charges={
            "CB": -0.1231, "HB2": 0.1112, "HB3": 0.1112,
            "SG": -0.3119, "HG": 0.1933,
        },
        states=[
            TitratableStateSpec(
                name="CYS_deprot",
                # Backbone residual (-0.1180 e) absorbed into CB (-0.2413 - 0.1180 = -0.3593)
                charges={
                    "CB": -0.3593, "HB2": 0.1122, "HB3": 0.1122,
                    "SG": -0.8844, "HG": 0.0000,
                },
                reference_pka=8.55,
                dvdl_coefficients=[0.0],
            )
        ],
        residue_names=["CYS", "CYM", "CYSD", "CYH"],
        default_barrier=5.0,
        calibrated=False,
    )

    return ParameterLibrary(
        residues={
            "ASP": asp,
            "GLU": glu,
            "HIS": his,
            "LYS": lys,
            "TYR": tyr,
            "CYS": cys,
        },
        buffer=BufferSpec(),
        forcefield_name="Amber14SB",
        coulomb14_scale=1.0 / 1.2,
    )


def save_parameter_library(library: ParameterLibrary, path: Union[str, Path]) -> None:
    """Save a :class:`ParameterLibrary` to a JSON file.

    Parameters
    ----------
    library : ParameterLibrary
        Parameter library to serialize.
    path : str or pathlib.Path
        Destination JSON file path.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(library.to_dict(), fh, indent=2, sort_keys=False)
        fh.write("\n")


def load_parameter_library(path: Union[str, Path]) -> ParameterLibrary:
    """Load a :class:`ParameterLibrary` from a JSON file.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a JSON parameter library file.

    Returns
    -------
    ParameterLibrary
        Deserialized parameter library.
    """
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return ParameterLibrary.from_dict(data)


def calibrated_charmm36m_library(
    path: Optional[Union[str, Path]] = None,
) -> ParameterLibrary:
    """Load the calibrated OpenMM CHARMM36m + TIP3P parameter library.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Custom JSON file path. Defaults to the bundled
        ``omm_cph/data/charmm36m_tip3p_calibrated.json`` library.

    Returns
    -------
    ParameterLibrary
        Calibrated CHARMM36m + TIP3P parameter library.
    """
    lib_path = (
        Path(path)
        if path is not None
        else Path(__file__).resolve().parent / "data" / "charmm36m_tip3p_calibrated.json"
    )
    if not lib_path.exists():
        raise FileNotFoundError(
            f"Calibrated CHARMM36m parameter library not found at {lib_path}. "
            "Run scripts/calibrate_charmm36m.py to generate it."
        )
    return load_parameter_library(lib_path)


def calibrated_amber14sb_library(
    path: Optional[Union[str, Path]] = None,
) -> ParameterLibrary:
    """Load the calibrated OpenMM Amber ff14SB + TIP3P parameter library.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Custom JSON file path. Defaults to the bundled
        ``omm_cph/data/amber14sb_tip3p_calibrated.json`` library.

    Returns
    -------
    ParameterLibrary
        Calibrated Amber ff14SB + TIP3P parameter library.
    """
    lib_path = (
        Path(path)
        if path is not None
        else Path(__file__).resolve().parent / "data" / "amber14sb_tip3p_calibrated.json"
    )
    if not lib_path.exists():
        raise FileNotFoundError(
            f"Calibrated Amber ff14SB parameter library not found at {lib_path}. "
            "Run scripts/calibrate_compound.py --forcefield amber14sb or "
            "scripts/colab_calibrate_amber14sb.sh to generate it."
        )
    return load_parameter_library(lib_path)
