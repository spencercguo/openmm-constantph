"""Model-compound and solute builders for constant-pH calibration.

Constructs solvated, geometry-relaxed capped L-amino acid model compounds
for both CHARMM36m (``ACE-X-CT3`` / ``ACE-X-CT2``) and Amber ff14SB
(``ACE-X-NME`` / ``ACE-X-NHE``) in their fully protonated forms for
``ASP`` (``ASPP``/``ASH``), ``GLU`` (``GLUP``/``GLH``), ``HIS`` (``HSP``/``HIP``),
``LYS``, ``TYR``, and ``CYS``, pure-water proton-buffer (``BUF``) boxes for
calibrating ``BufferSpec.dvdl_coefficients``, and generic solvated boxes from
user-supplied protonated solute structures and OpenMM ForceField XML files.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

_UNSET = object()

# Canonical protonated template residue name and extra protonation atoms/bonds
_CHARMM36_RESIDUE_SPECS: Dict[str, Dict[str, object]] = {
    "ASP": {
        "resname": "ASP",
        "atoms": ["N", "HN", "CA", "HA", "CB", "HB1", "HB2", "CG", "OD1", "OD2", "HD2", "C", "O"],
        "bonds": [
            ("N", "HN"), ("N", "CA"), ("CA", "HA"), ("CA", "C"), ("C", "O"),
            ("CA", "CB"), ("CB", "HB1"), ("CB", "HB2"), ("CB", "CG"),
            ("CG", "OD1"), ("CG", "OD2"), ("OD2", "HD2"),
        ],
    },
    "GLU": {
        "resname": "GLU",
        "atoms": [
            "N", "HN", "CA", "HA", "CB", "HB1", "HB2",
            "CG", "HG1", "HG2", "CD", "OE1", "OE2", "HE2", "C", "O",
        ],
        "bonds": [
            ("N", "HN"), ("N", "CA"), ("CA", "HA"), ("CA", "C"), ("C", "O"),
            ("CA", "CB"), ("CB", "HB1"), ("CB", "HB2"), ("CB", "CG"),
            ("CG", "HG1"), ("CG", "HG2"), ("CG", "CD"),
            ("CD", "OE1"), ("CD", "OE2"), ("OE2", "HE2"),
        ],
    },
    "HIS": {
        "resname": "HSP",
        "atoms": [
            "N", "HN", "CA", "HA", "CB", "HB1", "HB2",
            "CG", "ND1", "HD1", "CE1", "HE1", "NE2", "HE2", "CD2", "HD2",
            "C", "O",
        ],
        "bonds": [
            ("N", "HN"), ("N", "CA"), ("CA", "HA"), ("CA", "C"), ("C", "O"),
            ("CA", "CB"), ("CB", "HB1"), ("CB", "HB2"), ("CB", "CG"),
            ("CG", "ND1"), ("ND1", "HD1"), ("ND1", "CE1"), ("CE1", "HE1"),
            ("CE1", "NE2"), ("NE2", "HE2"), ("NE2", "CD2"), ("CD2", "HD2"),
            ("CD2", "CG"),
        ],
    },
    "LYS": {
        "resname": "LYS",
        "atoms": [
            "N", "HN", "CA", "HA", "CB", "HB1", "HB2",
            "CG", "HG1", "HG2", "CD", "HD1", "HD2",
            "CE", "HE1", "HE2", "NZ", "HZ1", "HZ2", "HZ3", "C", "O",
        ],
        "bonds": [
            ("N", "HN"), ("N", "CA"), ("CA", "HA"), ("CA", "C"), ("C", "O"),
            ("CA", "CB"), ("CB", "HB1"), ("CB", "HB2"), ("CB", "CG"),
            ("CG", "HG1"), ("CG", "HG2"), ("CG", "CD"), ("CD", "HD1"), ("CD", "HD2"),
            ("CD", "CE"), ("CE", "HE1"), ("CE", "HE2"), ("CE", "NZ"),
            ("NZ", "HZ1"), ("NZ", "HZ2"), ("NZ", "HZ3"),
        ],
    },
    "TYR": {
        "resname": "TYR",
        "atoms": [
            "N", "HN", "CA", "HA", "CB", "HB1", "HB2",
            "CG", "CD1", "HD1", "CE1", "HE1", "CZ", "OH", "HH",
            "CD2", "HD2", "CE2", "HE2", "C", "O",
        ],
        "bonds": [
            ("N", "HN"), ("N", "CA"), ("CA", "HA"), ("CA", "C"), ("C", "O"),
            ("CA", "CB"), ("CB", "HB1"), ("CB", "HB2"), ("CB", "CG"),
            ("CG", "CD1"), ("CD1", "HD1"), ("CD1", "CE1"), ("CE1", "HE1"),
            ("CE1", "CZ"), ("CZ", "OH"), ("OH", "HH"),
            ("CZ", "CE2"), ("CE2", "HE2"), ("CE2", "CD2"), ("CD2", "HD2"),
            ("CD2", "CG"),
        ],
    },
    "CYS": {
        "resname": "CYS",
        "atoms": ["N", "HN", "CA", "HA", "CB", "HB1", "HB2", "SG", "HG1", "C", "O"],
        "bonds": [
            ("N", "HN"), ("N", "CA"), ("CA", "HA"), ("CA", "C"), ("C", "O"),
            ("CA", "CB"), ("CB", "HB1"), ("CB", "HB2"), ("CB", "SG"), ("SG", "HG1"),
        ],
    },
}

_ACE_ATOMS = ["CAY", "HY1", "HY2", "HY3", "CY", "OY"]
_ACE_BONDS = [
    ("CAY", "HY1"), ("CAY", "HY2"), ("CAY", "HY3"),
    ("CAY", "CY"), ("CY", "OY"), ("CY", "N"),
]

_CT3_ATOMS = ["NT", "HNT", "CAT", "HT1", "HT2", "HT3"]
_CT3_BONDS = [
    ("C", "NT"), ("NT", "HNT"), ("NT", "CAT"),
    ("CAT", "HT1"), ("CAT", "HT2"), ("CAT", "HT3"),
]

_CT2_ATOMS = ["NT", "HT1", "HT2"]
_CT2_BONDS = [("C", "NT"), ("NT", "HT1"), ("NT", "HT2")]

# Amber ff14SB uses 3 separate residues: ACE - (ASH|GLH|HIP|LYS|TYR|CYS) - (NME|NHE)
_AMBER_ACE_ATOMS = ["HH31", "CH3", "HH32", "HH33", "C", "O"]
_AMBER_ACE_BONDS = [
    ("CH3", "HH31"), ("CH3", "HH32"), ("CH3", "HH33"),
    ("CH3", "C"), ("C", "O"),
]

_AMBER_NME_ATOMS = ["N", "H", "CH3", "HH31", "HH32", "HH33"]
_AMBER_NME_BONDS = [
    ("N", "H"), ("N", "CH3"),
    ("CH3", "HH31"), ("CH3", "HH32"), ("CH3", "HH33"),
]

_AMBER_NHE_ATOMS = ["N", "HN1", "HN2"]
_AMBER_NHE_BONDS = [("N", "HN1"), ("N", "HN2")]

_AMBER14SB_RESIDUE_SPECS: Dict[str, Dict[str, object]] = {
    "ASP": {
        "resname": "ASH",
        "atoms": ["N", "H", "CA", "HA", "CB", "HB2", "HB3", "CG", "OD1", "OD2", "HD2", "C", "O"],
        "bonds": [
            ("N", "H"), ("N", "CA"), ("CA", "HA"), ("CA", "C"), ("C", "O"),
            ("CA", "CB"), ("CB", "HB2"), ("CB", "HB3"), ("CB", "CG"),
            ("CG", "OD1"), ("CG", "OD2"), ("OD2", "HD2"),
        ],
    },
    "GLU": {
        "resname": "GLH",
        "atoms": [
            "N", "H", "CA", "HA", "CB", "HB2", "HB3",
            "CG", "HG2", "HG3", "CD", "OE1", "OE2", "HE2", "C", "O",
        ],
        "bonds": [
            ("N", "H"), ("N", "CA"), ("CA", "HA"), ("CA", "C"), ("C", "O"),
            ("CA", "CB"), ("CB", "HB2"), ("CB", "HB3"), ("CB", "CG"),
            ("CG", "HG2"), ("CG", "HG3"), ("CG", "CD"),
            ("CD", "OE1"), ("CD", "OE2"), ("OE2", "HE2"),
        ],
    },
    "HIS": {
        "resname": "HIP",
        "atoms": [
            "N", "H", "CA", "HA", "CB", "HB2", "HB3",
            "CG", "ND1", "HD1", "CE1", "HE1", "NE2", "HE2", "CD2", "HD2",
            "C", "O",
        ],
        "bonds": [
            ("N", "H"), ("N", "CA"), ("CA", "HA"), ("CA", "C"), ("C", "O"),
            ("CA", "CB"), ("CB", "HB2"), ("CB", "HB3"), ("CB", "CG"),
            ("CG", "ND1"), ("ND1", "HD1"), ("ND1", "CE1"), ("CE1", "HE1"),
            ("CE1", "NE2"), ("NE2", "HE2"), ("NE2", "CD2"), ("CD2", "HD2"),
            ("CD2", "CG"),
        ],
    },
    "LYS": {
        "resname": "LYS",
        "atoms": [
            "N", "H", "CA", "HA", "CB", "HB2", "HB3",
            "CG", "HG2", "HG3", "CD", "HD2", "HD3",
            "CE", "HE2", "HE3", "NZ", "HZ1", "HZ2", "HZ3", "C", "O",
        ],
        "bonds": [
            ("N", "H"), ("N", "CA"), ("CA", "HA"), ("CA", "C"), ("C", "O"),
            ("CA", "CB"), ("CB", "HB2"), ("CB", "HB3"), ("CB", "CG"),
            ("CG", "HG2"), ("CG", "HG3"), ("CG", "CD"), ("CD", "HD2"), ("CD", "HD3"),
            ("CD", "CE"), ("CE", "HE2"), ("CE", "HE3"), ("CE", "NZ"),
            ("NZ", "HZ1"), ("NZ", "HZ2"), ("NZ", "HZ3"),
        ],
    },
    "TYR": {
        "resname": "TYR",
        "atoms": [
            "N", "H", "CA", "HA", "CB", "HB2", "HB3",
            "CG", "CD1", "HD1", "CE1", "HE1", "CZ", "OH", "HH",
            "CE2", "HE2", "CD2", "HD2", "C", "O",
        ],
        "bonds": [
            ("N", "H"), ("N", "CA"), ("CA", "HA"), ("CA", "C"), ("C", "O"),
            ("CA", "CB"), ("CB", "HB2"), ("CB", "HB3"), ("CB", "CG"),
            ("CG", "CD1"), ("CD1", "HD1"), ("CD1", "CE1"), ("CE1", "HE1"),
            ("CE1", "CZ"), ("CZ", "OH"), ("OH", "HH"),
            ("CZ", "CE2"), ("CE2", "HE2"), ("CE2", "CD2"), ("CD2", "HD2"),
            ("CD2", "CG"),
        ],
    },
    "CYS": {
        "resname": "CYS",
        "atoms": ["N", "H", "CA", "HA", "CB", "HB2", "HB3", "SG", "HG", "C", "O"],
        "bonds": [
            ("N", "H"), ("N", "CA"), ("CA", "HA"), ("CA", "C"), ("C", "O"),
            ("CA", "CB"), ("CB", "HB2"), ("CB", "HB3"), ("CB", "SG"), ("SG", "HG"),
        ],
    },
}


def _normalize_forcefield_name(forcefield: str) -> str:
    key = forcefield.strip().lower()
    if key in ("charmm36m", "charmm36", "charmm"):
        return "charmm36m"
    if key in ("amber14sb", "amber14", "amber", "ff14sb"):
        return "amber14sb"
    raise ValueError(
        f"Unsupported forcefield '{forcefield}'. Supported: 'charmm36m', 'amber14sb'."
    )


def _canonical_residue_key(name: str) -> str:
    upper = name.strip().upper()
    aliases = {
        "ASPP": "ASP", "ASH": "ASP",
        "GLUP": "GLU", "GLUH": "GLU", "GLH": "GLU",
        "HSP": "HIS", "HSD": "HIS", "HSE": "HIS", "HIP": "HIS", "HID": "HIS", "HIE": "HIS",
        "LSN": "LYS", "LYN": "LYS",
        "TYM": "TYR", "TYD": "TYR",
        "CYM": "CYS", "CYSD": "CYS", "CYH": "CYS",
    }
    key = aliases.get(upper, upper)
    if key not in _CHARMM36_RESIDUE_SPECS:
        raise ValueError(
            f"Unsupported model-compound residue '{name}'. "
            f"Supported: {sorted(_CHARMM36_RESIDUE_SPECS.keys())}"
        )
    return key


def _initial_3d_coords_nm(res_key: str, cap: str) -> Dict[str, np.ndarray]:
    """Generate clean, non-overlapping L-amino-acid 3D coordinates (nm) before vacuum minimization."""
    # Extended trans-peptide backbone with L-stereochemistry at CA:
    # Looking down HA -> CA, N -> C -> CB goes clockwise.
    c: Dict[str, np.ndarray] = {
        # ACE cap
        "CAY": np.array([-0.375, -0.055, 0.000]),
        "HY1": np.array([-0.460, -0.005, 0.045]),
        "HY2": np.array([-0.370, -0.155, 0.045]),
        "HY3": np.array([-0.385, -0.060, -0.108]),
        "CY":  np.array([-0.245,  0.015, 0.000]),
        "OY":  np.array([-0.245,  0.138, 0.000]),
        # Backbone (N - CA - C = O)
        "N":   np.array([-0.130, -0.055, 0.000]),
        "HN":  np.array([-0.130, -0.156, 0.000]),
        "CA":  np.array([ 0.000,  0.015, 0.000]),
        "HA":  np.array([ 0.000,  0.065, -0.097]),
        "C":   np.array([ 0.120, -0.078, 0.000]),
        "O":   np.array([ 0.115, -0.200, 0.000]),
        # Sidechain start (CB in +y, +z for L-chirality)
        "CB":  np.array([ 0.010,  0.118,  0.112]),
        "HB1": np.array([ 0.105,  0.170,  0.105]),
        "HB2": np.array([-0.070,  0.190,  0.100]),
    }

    if cap == "CT3":
        c.update({
            "NT":  np.array([0.238, -0.018, 0.000]),
            "HNT": np.array([0.242,  0.083, 0.000]),
            "CAT": np.array([0.362, -0.092, 0.000]),
            "HT1": np.array([0.448, -0.025, 0.000]),
            "HT2": np.array([0.365, -0.154, 0.090]),
            "HT3": np.array([0.365, -0.154, -0.090]),
        })
    elif cap == "CT2":
        c.update({
            "NT":  np.array([0.238, -0.018, 0.000]),
            "HT1": np.array([0.242,  0.083, 0.000]),
            "HT2": np.array([0.325, -0.069, 0.000]),
        })

    if res_key == "ASP":
        c.update({
            "CG":  np.array([ 0.005,  0.055,  0.248]),
            "OD1": np.array([-0.095,  0.005,  0.298]),
            "OD2": np.array([ 0.115,  0.058,  0.322]),
            "HD2": np.array([ 0.105,  0.015,  0.408]),
        })
    elif res_key == "GLU":
        c.update({
            "CG":  np.array([ 0.005,  0.055,  0.250]),
            "HG1": np.array([-0.088,  0.000,  0.265]),
            "HG2": np.array([ 0.088, -0.015,  0.260]),
            "CD":  np.array([ 0.015,  0.160,  0.358]),
            "OE1": np.array([-0.085,  0.215,  0.402]),
            "OE2": np.array([ 0.132,  0.185,  0.415]),
            "HE2": np.array([ 0.135,  0.250,  0.485]),
        })
    elif res_key == "HIS":
        # Planar regular pentagon (radius ~0.118 nm) attached to CB->CG along +z
        r = 0.118
        center = np.array([0.010, 0.118, 0.260 + r])
        # Angles in (x, z) plane: CG at -90 deg (closest to CB), then ND1, CE1, NE2, CD2
        ring_names = ["CG", "ND1", "CE1", "NE2", "CD2"]
        ring_angles = [math.radians(-90 + 72 * i) for i in range(5)]
        for nm, ang in zip(ring_names, ring_angles):
            c[nm] = center + np.array([r * math.cos(ang), 0.0, r * math.sin(ang)])
        for heavy, hname in [("ND1", "HD1"), ("CE1", "HE1"), ("NE2", "HE2"), ("CD2", "HD2")]:
            out = c[heavy] - center
            out /= np.linalg.norm(out)
            c[hname] = c[heavy] + 0.104 * out
    elif res_key == "LYS":
        c.update({
            "CG":  np.array([ 0.005,  0.055,  0.250]),
            "HG1": np.array([-0.088,  0.000,  0.265]),
            "HG2": np.array([ 0.088, -0.015,  0.260]),
            "CD":  np.array([ 0.015,  0.158,  0.362]),
            "HD1": np.array([ 0.108,  0.212,  0.350]),
            "HD2": np.array([-0.068,  0.228,  0.355]),
            "CE":  np.array([ 0.010,  0.095,  0.500]),
            "HE1": np.array([-0.082,  0.040,  0.515]),
            "HE2": np.array([ 0.095,  0.025,  0.510]),
            "NZ":  np.array([ 0.020,  0.195,  0.608]),
            "HZ1": np.array([ 0.105,  0.250,  0.600]),
            "HZ2": np.array([-0.062,  0.255,  0.605]),
            "HZ3": np.array([ 0.022,  0.150,  0.698]),
        })
    elif res_key == "TYR":
        # Planar regular hexagon (radius 0.140 nm) attached to CB->CG along +z
        r = 0.140
        center = np.array([0.010, 0.118, 0.260 + r])
        ring_names = ["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]
        ring_angles = [math.radians(-90 + 60 * i) for i in range(6)]
        for nm, ang in zip(ring_names, ring_angles):
            c[nm] = center + np.array([r * math.cos(ang), 0.0, r * math.sin(ang)])
        for heavy, hname in [("CD1", "HD1"), ("CE1", "HE1"), ("CE2", "HE2"), ("CD2", "HD2")]:
            out = c[heavy] - center
            out /= np.linalg.norm(out)
            c[hname] = c[heavy] + 0.108 * out
        c["OH"] = c["CZ"] + np.array([0.0, 0.0, 0.137])
        c["HH"] = c["OH"] + np.array([0.088, 0.0, 0.040])
    elif res_key == "CYS":
        c.update({
            "SG":  np.array([0.005, 0.045, 0.278]),
            "HG1": np.array([0.118, 0.085, 0.335]),
        })

    return c


def _amber_coords_by_residue(res_key: str, cap: str) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Return per-residue 3D coordinate dicts (nm) for Amber ACE - X - (NME|NHE)."""
    geom_cap = "CT3" if cap == "NME" else "CT2"
    base = _initial_3d_coords_nm(res_key, geom_cap)

    ace_coords = {
        "HH31": base["HY1"],
        "CH3": base["CAY"],
        "HH32": base["HY2"],
        "HH33": base["HY3"],
        "C": base["CY"],
        "O": base["OY"],
    }

    charmm_to_amber = {
        "HN": "H",
        "HB1": "HB2", "HB2": "HB3",
        "HG1": "HG2", "HG2": "HG3",
        "HD1": "HD2", "HD2": "HD3",
        "HE1": "HE2", "HE2": "HE3",
    }
    if res_key == "CYS":
        charmm_to_amber["HG1"] = "HG"
    if res_key in ("ASP", "HIS"):
        # Keep HD2 / HD1 / HE1 / HE2 aromatic or carboxyl H names untouched
        for nm in ("HD1", "HD2", "HE1", "HE2"):
            charmm_to_amber.pop(nm, None)
    if res_key == "GLU":
        charmm_to_amber.pop("HE2", None)
    if res_key == "TYR":
        for nm in ("HD1", "HD2", "HE1", "HE2"):
            charmm_to_amber.pop(nm, None)

    spec = _AMBER14SB_RESIDUE_SPECS[res_key]
    mid_atoms: List[str] = list(spec["atoms"])  # type: ignore[arg-type]
    inv_map = {v: k for k, v in charmm_to_amber.items()}
    mid_coords: Dict[str, np.ndarray] = {}
    for aname in mid_atoms:
        src = aname if aname in base else inv_map[aname]
        mid_coords[aname] = base[src]

    if cap == "NME":
        cap_coords = {
            "N": base["NT"],
            "H": base["HNT"],
            "CH3": base["CAT"],
            "HH31": base["HT1"],
            "HH32": base["HT2"],
            "HH33": base["HT3"],
        }
    else:
        cap_coords = {
            "N": base["NT"],
            "HN1": base["HT1"],
            "HN2": base["HT2"],
        }
    return ace_coords, mid_coords, cap_coords


def _create_pme_system(
    ff: Any,
    topology: Any,
    nonbonded_cutoff_nm: float,
    switch_distance_nm: Optional[float],
    ewald_error_tolerance: float,
) -> Tuple[Any, Any]:
    import openmm
    import openmm.app as app
    import openmm.unit as unit

    sys_kwargs: Dict[str, Any] = {
        "nonbondedMethod": app.PME,
        "nonbondedCutoff": float(nonbonded_cutoff_nm) * unit.nanometer,
        "constraints": app.HBonds,
        "ewaldErrorTolerance": float(ewald_error_tolerance),
    }
    if switch_distance_nm is not None:
        sys_kwargs["switchDistance"] = float(switch_distance_nm) * unit.nanometer
    system = ff.createSystem(topology, **sys_kwargs)
    nb_force = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    return system, nb_force


def _relax_and_center_solute(
    ff: Any,
    top: Any,
    initial_pos: List[Any],
    center_shift: np.ndarray,
    max_iterations: int = 500,
) -> Any:
    import openmm
    import openmm.app as app
    import openmm.unit as unit

    pos_nm = initial_pos
    if max_iterations > 0:
        sys_vac = ff.createSystem(top, nonbondedMethod=app.NoCutoff)
        sim_vac = app.Simulation(
            top,
            sys_vac,
            openmm.VerletIntegrator(0.001),
            openmm.Platform.getPlatformByName("Reference"),
        )
        sim_vac.context.setPositions(initial_pos)
        sim_vac.minimizeEnergy(maxIterations=int(max_iterations))
        pos_nm = sim_vac.context.getState(getPositions=True).getPositions()

    pts = np.asarray(
        [[p[0], p[1], p[2]] for p in pos_nm.value_in_unit(unit.nanometer)],
        dtype=np.float64,
    )
    pts = pts - np.mean(pts, axis=0) + center_shift
    return [
        openmm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in pts
    ] * unit.nanometer


def build_capped_amino_acid(
    residue_name: str,
    cap: Optional[str] = None,
    box_nm: float = 3.2,
    nonbonded_cutoff_nm: Optional[float] = None,
    switch_distance_nm: Any = _UNSET,
    ewald_error_tolerance: float = 5e-4,
    ionic_strength_molar: float = 0.0,
    water_model: str = "tip3p",
    forcefield_files: Optional[Sequence[str]] = None,
    forcefield: str = "charmm36m",
) -> Tuple[object, object, object]:
    """Build a solvated capped L-amino acid model compound for CHARMM36m or Amber ff14SB.

    Parameters
    ----------
    residue_name : str
        Titratable residue name (``ASP``, ``GLU``, ``HIS``, ``LYS``, ``TYR``, or
        ``CYS``; common aliases such as ``ASPP``, ``ASH``, ``HSP``, and ``HIP``
        are accepted).
    cap : str, optional
        C-terminal capping group. For ``"charmm36m"``, ``"CT3"`` (default) or
        ``"CT2"``. For ``"amber14sb"``, ``"NME"`` (default) or ``"NHE"``.
    box_nm : float, optional
        Cubic periodic water box edge length in nm (default ``3.2``).
    nonbonded_cutoff_nm : float, optional
        Particle mesh Ewald (PME) and Lennard-Jones cutoff distance in nm
        (default ``1.2`` for ``"charmm36m"``, ``1.0`` for ``"amber14sb"``).
    switch_distance_nm : float or None, optional
        Lennard-Jones switching distance in nm (default ``1.0`` for
        ``"charmm36m"``, ``None`` for ``"amber14sb"``).
    ewald_error_tolerance : float, optional
        PME error tolerance (default ``5e-4``).
    ionic_strength_molar : float, optional
        Optional NaCl ionic strength in mol/L (default ``0.0``).
    water_model : str, optional
        OpenMM ``Modeller.addSolvent`` water model (default ``"tip3p"``).
    forcefield_files : sequence of str, optional
        Override list of OpenMM ForceField XML files.
    forcefield : {'charmm36m', 'amber14sb'}, optional
        Preset force-field convention (default ``"charmm36m"``).

    Returns
    -------
    tuple of (openmm.app.Modeller, openmm.System, openmm.NonbondedForce)
        Solvated model compound ready for :class:`~omm_cph.builder.ConstantPHBuilder`.
    """
    import openmm
    import openmm.app as app
    import openmm.unit as unit

    ff_key = _normalize_forcefield_name(forcefield)
    res_key = _canonical_residue_key(residue_name)

    if ff_key == "charmm36m":
        eff_files = tuple(forcefield_files) if forcefield_files is not None else ("charmm36.xml", "charmm36/water.xml")
        eff_cutoff = 1.2 if nonbonded_cutoff_nm is None else float(nonbonded_cutoff_nm)
        eff_switch: Optional[float] = 1.0 if switch_distance_nm is _UNSET else (
            None if switch_distance_nm is None else float(switch_distance_nm)
        )
        raw_cap = "CT3" if cap is None else cap.strip().upper()
        cap_alias = {"CT3": "CT3", "NME": "CT3", "CT2": "CT2", "NH2": "CT2", "NHE": "CT2"}
        if raw_cap not in cap_alias:
            raise ValueError(f"Unsupported C-terminal cap '{cap}' for charmm36m; expected 'CT3' or 'CT2'")
        cap_u = cap_alias[raw_cap]

        spec = _CHARMM36_RESIDUE_SPECS[res_key]
        resname = str(spec["resname"])
        core_atoms: List[str] = list(spec["atoms"])  # type: ignore[arg-type]
        core_bonds: List[Tuple[str, str]] = list(spec["bonds"])  # type: ignore[arg-type]

        cap_atoms = _CT3_ATOMS if cap_u == "CT3" else _CT2_ATOMS
        cap_bonds = _CT3_BONDS if cap_u == "CT3" else _CT2_BONDS

        all_atoms = _ACE_ATOMS + core_atoms + cap_atoms
        all_bonds = _ACE_BONDS + core_bonds + cap_bonds

        top = app.Topology()
        chain = top.addChain("A")
        res = top.addResidue(resname, chain)
        atom_map = {}
        for aname in all_atoms:
            elem = app.Element.getBySymbol(aname[0])
            atom_map[aname] = top.addAtom(aname, elem, res)
        for a, b in all_bonds:
            top.addBond(atom_map[a], atom_map[b])

        coords_map = _initial_3d_coords_nm(res_key, cap_u)
        center_shift = np.array([0.5 * box_nm, 0.5 * box_nm, 0.5 * box_nm], dtype=np.float64)
        vac_pos = [
            openmm.Vec3(
                float(coords_map[aname][0] + center_shift[0]),
                float(coords_map[aname][1] + center_shift[1]),
                float(coords_map[aname][2] + center_shift[2]),
            )
            for aname in all_atoms
        ] * unit.nanometer
    else:
        eff_files = tuple(forcefield_files) if forcefield_files is not None else (
            "amber14/protein.ff14SB.xml",
            "amber14/tip3p.xml",
        )
        eff_cutoff = 1.0 if nonbonded_cutoff_nm is None else float(nonbonded_cutoff_nm)
        eff_switch = None if switch_distance_nm is _UNSET else (
            None if switch_distance_nm is None else float(switch_distance_nm)
        )
        raw_cap = "NME" if cap is None else cap.strip().upper()
        cap_alias = {"NME": "NME", "CT3": "NME", "NHE": "NHE", "CT2": "NHE", "NH2": "NHE"}
        if raw_cap not in cap_alias:
            raise ValueError(f"Unsupported C-terminal cap '{cap}' for amber14sb; expected 'NME' or 'NHE'")
        cap_u = cap_alias[raw_cap]

        spec = _AMBER14SB_RESIDUE_SPECS[res_key]
        resname = str(spec["resname"])
        mid_atoms: List[str] = list(spec["atoms"])  # type: ignore[arg-type]
        mid_bonds: List[Tuple[str, str]] = list(spec["bonds"])  # type: ignore[arg-type]
        cap_atoms = _AMBER_NME_ATOMS if cap_u == "NME" else _AMBER_NHE_ATOMS
        cap_bonds = _AMBER_NME_BONDS if cap_u == "NME" else _AMBER_NHE_BONDS

        ace_coords, mid_coords, cap_coords = _amber_coords_by_residue(res_key, cap_u)
        center_shift = np.array([0.5 * box_nm, 0.5 * box_nm, 0.5 * box_nm], dtype=np.float64)

        top = app.Topology()
        chain = top.addChain("A")
        pos_list: List[openmm.Vec3] = []

        def _append_res(rname: str, atoms: Sequence[str], bonds: Sequence[Tuple[str, str]], cdict: Dict[str, np.ndarray]):
            r = top.addResidue(rname, chain)
            amap = {}
            for aname in atoms:
                amap[aname] = top.addAtom(aname, app.Element.getBySymbol(aname[0]), r)
                pt = cdict[aname] + center_shift
                pos_list.append(openmm.Vec3(float(pt[0]), float(pt[1]), float(pt[2])))
            for a, b in bonds:
                top.addBond(amap[a], amap[b])
            return amap

        ace_map = _append_res("ACE", _AMBER_ACE_ATOMS, _AMBER_ACE_BONDS, ace_coords)
        mid_map = _append_res(resname, mid_atoms, mid_bonds, mid_coords)
        cap_map = _append_res(cap_u, cap_atoms, cap_bonds, cap_coords)
        top.addBond(ace_map["C"], mid_map["N"])
        top.addBond(mid_map["C"], cap_map["N"])
        vac_pos = pos_list * unit.nanometer

    ff = app.ForceField(*eff_files)
    centered_pos = _relax_and_center_solute(ff, top, vac_pos, center_shift, max_iterations=500)

    modeller = app.Modeller(top, centered_pos)
    solvent_kwargs: Dict[str, Any] = {
        "model": water_model,
        "boxSize": openmm.Vec3(box_nm, box_nm, box_nm) * unit.nanometer,
        "neutralize": False,
    }
    if ionic_strength_molar > 0.0:
        solvent_kwargs["ionicStrength"] = float(ionic_strength_molar) * unit.molar
    modeller.addSolvent(ff, **solvent_kwargs)

    system, nb_force = _create_pme_system(
        ff, modeller.topology, eff_cutoff, eff_switch, ewald_error_tolerance
    )
    return modeller, system, nb_force


def build_buffer_calibration_box(
    box_nm: float = 3.2,
    nonbonded_cutoff_nm: Optional[float] = None,
    switch_distance_nm: Any = _UNSET,
    ewald_error_tolerance: float = 5e-4,
    water_model: str = "tip3p",
    forcefield_files: Optional[Sequence[str]] = None,
    forcefield: str = "charmm36m",
) -> Tuple[object, object, object]:
    """Build a pure water box ready for proton-buffer (``BUF``) calibration.

    Parameters
    ----------
    box_nm : float, optional
        Cubic periodic water box edge length in nm (default ``3.2``).
    nonbonded_cutoff_nm : float, optional
        Nonbonded cutoff distance in nm (default ``1.2`` for ``"charmm36m"``,
        ``1.0`` for ``"amber14sb"``).
    switch_distance_nm : float or None, optional
        Lennard-Jones switching distance in nm.
    ewald_error_tolerance : float, optional
        PME error tolerance (default ``5e-4``).
    water_model : str, optional
        OpenMM water model name (default ``"tip3p"``).
    forcefield_files : sequence of str, optional
        Override list of OpenMM ForceField XML files.
    forcefield : {'charmm36m', 'amber14sb'}, optional
        Preset force-field convention (default ``"charmm36m"``).

    Returns
    -------
    tuple of (openmm.app.Modeller, openmm.System, openmm.NonbondedForce)
        Solvated pure water box ready for ``BUF`` calibration.
    """
    import openmm
    import openmm.app as app
    import openmm.unit as unit

    ff_key = _normalize_forcefield_name(forcefield)
    if ff_key == "charmm36m":
        eff_files = tuple(forcefield_files) if forcefield_files is not None else ("charmm36.xml", "charmm36/water.xml")
        eff_cutoff = 1.2 if nonbonded_cutoff_nm is None else float(nonbonded_cutoff_nm)
        eff_switch: Optional[float] = 1.0 if switch_distance_nm is _UNSET else (
            None if switch_distance_nm is None else float(switch_distance_nm)
        )
    else:
        eff_files = tuple(forcefield_files) if forcefield_files is not None else ("amber14/tip3p.xml",)
        eff_cutoff = 1.0 if nonbonded_cutoff_nm is None else float(nonbonded_cutoff_nm)
        eff_switch = None if switch_distance_nm is _UNSET else (
            None if switch_distance_nm is None else float(switch_distance_nm)
        )

    ff = app.ForceField(*eff_files)
    modeller = app.Modeller(app.Topology(), [] * unit.nanometer)
    modeller.addSolvent(
        ff,
        model=water_model,
        boxSize=openmm.Vec3(box_nm, box_nm, box_nm) * unit.nanometer,
        neutralize=False,
    )
    system, nb_force = _create_pme_system(
        ff, modeller.topology, eff_cutoff, eff_switch, ewald_error_tolerance
    )
    return modeller, system, nb_force


def build_solvated_solute_box(
    forcefield_files: Sequence[str],
    solute_path: Optional[Union[str, Path]] = None,
    topology: Optional[object] = None,
    positions: Optional[object] = None,
    box_nm: Optional[float] = 3.2,
    padding_nm: Optional[float] = None,
    nonbonded_cutoff_nm: float = 1.0,
    switch_distance_nm: Optional[float] = None,
    ewald_error_tolerance: float = 5e-4,
    ionic_strength_molar: float = 0.0,
    water_model: str = "tip3p",
    vacuum_minimize_iterations: int = 500,
) -> Tuple[object, object, object]:
    """Build a solvated PME calibration box from a user-supplied protonated solute.

    Provide either ``solute_path`` (PDB or PDBx/mmCIF) or both ``topology`` and
    ``positions``—not both.

    Parameters
    ----------
    forcefield_files : sequence of str
        OpenMM ForceField XML files describing the solute and solvent.
    solute_path : str or pathlib.Path, optional
        Path to a protonated PDB or mmCIF structure file.
    topology : openmm.app.Topology, optional
        In-memory solute topology (must be paired with ``positions``).
    positions : openmm.unit.Quantity, optional
        In-memory solute coordinates (must be paired with ``topology``).
    box_nm : float, optional
        Cubic periodic box edge length in nm (default ``3.2``).
    padding_nm : float, optional
        Alternative solvent padding distance in nm.
    nonbonded_cutoff_nm : float, optional
        Nonbonded cutoff distance in nm (default ``1.0``).
    switch_distance_nm : float or None, optional
        Optional Lennard-Jones switching distance in nm.
    ewald_error_tolerance : float, optional
        PME error tolerance (default ``5e-4``).
    ionic_strength_molar : float, optional
        Optional NaCl ionic strength in mol/L (default ``0.0``).
    water_model : str, optional
        OpenMM water model name (default ``"tip3p"``).
    vacuum_minimize_iterations : int, optional
        Number of vacuum minimization iterations before solvation (default ``500``).

    Returns
    -------
    tuple of (openmm.app.Modeller, openmm.System, openmm.NonbondedForce)
        Solvated solute box ready for :class:`~omm_cph.builder.ConstantPHBuilder`.
    """
    import openmm
    import openmm.app as app
    import openmm.unit as unit

    has_path = solute_path is not None
    has_top_pos = topology is not None or positions is not None
    if has_path == has_top_pos:
        raise ValueError(
            "Provide either solute_path OR (topology, positions), but not both."
        )
    if has_top_pos and (topology is None or positions is None):
        raise ValueError("Both topology and positions must be provided when solute_path is None.")

    if has_path:
        path = Path(solute_path)  # type: ignore[arg-type]
        if path.suffix.lower() in (".cif", ".mmcif"):
            loaded = app.PDBxFile(str(path))
        else:
            loaded = app.PDBFile(str(path))
        top = loaded.topology
        init_pos = loaded.positions
    else:
        top = topology
        init_pos = positions

    if box_nm is None and padding_nm is None:
        raise ValueError("At least one of box_nm or padding_nm must be specified.")

    ff = app.ForceField(*forcefield_files)
    if vacuum_minimize_iterations > 0:
        sys_vac = ff.createSystem(top, nonbondedMethod=app.NoCutoff)
        sim_vac = app.Simulation(
            top,
            sys_vac,
            openmm.VerletIntegrator(0.001),
            openmm.Platform.getPlatformByName("Reference"),
        )
        sim_vac.context.setPositions(init_pos)
        sim_vac.minimizeEnergy(maxIterations=int(vacuum_minimize_iterations))
        relaxed_pos = sim_vac.context.getState(getPositions=True).getPositions()
    else:
        relaxed_pos = init_pos

    solvent_kwargs: Dict[str, Any] = {
        "model": water_model,
        "neutralize": False,
    }
    if ionic_strength_molar > 0.0:
        solvent_kwargs["ionicStrength"] = float(ionic_strength_molar) * unit.molar

    if padding_nm is not None:
        modeller = app.Modeller(top, relaxed_pos)
        solvent_kwargs["padding"] = float(padding_nm) * unit.nanometer
    else:
        assert box_nm is not None
        center_shift = np.array([0.5 * box_nm, 0.5 * box_nm, 0.5 * box_nm], dtype=np.float64)
        pts = np.asarray(
            [[p[0], p[1], p[2]] for p in relaxed_pos.value_in_unit(unit.nanometer)],
            dtype=np.float64,
        )
        pts = pts - np.mean(pts, axis=0) + center_shift
        centered_pos = [
            openmm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in pts
        ] * unit.nanometer
        modeller = app.Modeller(top, centered_pos)
        solvent_kwargs["boxSize"] = openmm.Vec3(box_nm, box_nm, box_nm) * unit.nanometer

    modeller.addSolvent(ff, **solvent_kwargs)
    system, nb_force = _create_pme_system(
        ff, modeller.topology, nonbonded_cutoff_nm, switch_distance_nm, ewald_error_tolerance
    )
    return modeller, system, nb_force
