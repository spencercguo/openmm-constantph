"""Model-compound builders for CHARMM36m + TIP3P constant-pH calibration.

Constructs solvated, geometry-relaxed capped L-amino acid model compounds
(``ACE-X-CT3`` or ``ACE-X-CT2``) in their fully protonated forms for
``ASP`` (``ASPP``), ``GLU`` (``GLUP``), ``HIS`` (``HSP``), ``LYS``, ``TYR``,
and ``CYS``, as well as pure-water proton-buffer (``BUF``) boxes for calibrating
``BufferSpec.dvdl_coefficients``.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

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


def build_capped_amino_acid(
    residue_name: str,
    cap: str = "CT3",
    box_nm: float = 3.2,
    nonbonded_cutoff_nm: float = 1.2,
    switch_distance_nm: Optional[float] = 1.0,
    ewald_error_tolerance: float = 5e-4,
    ionic_strength_molar: float = 0.0,
    water_model: str = "tip3p",
    forcefield_files: Sequence[str] = ("charmm36.xml", "charmm36/water.xml"),
) -> Tuple[object, object, object]:
    """Build a solvated CHARMM36m capped L-amino acid model compound.

    Args:
        residue_name: Titratable residue name (``ASP``, ``GLU``, ``HIS``,
            ``LYS``, ``TYR``, or ``CYS``; aliases like ``ASPP``/``HSP`` accepted).
        cap: C-terminal capping patch: ``"CT3"`` (N-methylamide, ``ACE-X-NME``,
            default) or ``"CT2"`` (amide, ``ACE-X-NH2``).
        box_nm: Cubic periodic water box edge length in nm (default ``3.2`` nm).
        nonbonded_cutoff_nm: PME/LJ cutoff distance in nm (default ``1.2`` nm).
        switch_distance_nm: CHARMM36 LJ switching distance in nm (default ``1.0`` nm;
            set to ``None`` to disable switching).
        ewald_error_tolerance: PME Ewald error tolerance (default ``5e-4``).
        ionic_strength_molar: Optional NaCl ionic strength in mol/L (default ``0.0``).
        water_model: OpenMM ``Modeller.addSolvent`` water model (default ``"tip3p"``).
        forcefield_files: OpenMM ForceField XML files.

    Returns:
        Tuple ``(modeller, system, nonbonded_force)`` ready for ``ConstantPHBuilder``.
    """
    import openmm
    import openmm.app as app
    import openmm.unit as unit

    res_key = _canonical_residue_key(residue_name)
    cap_u = cap.strip().upper()
    if cap_u not in ("CT3", "CT2"):
        raise ValueError(f"Unsupported C-terminal cap '{cap}'; expected 'CT3' or 'CT2'")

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

    ff = app.ForceField(*forcefield_files)
    sys_vac = ff.createSystem(top, nonbondedMethod=app.NoCutoff)
    sim_vac = app.Simulation(
        top,
        sys_vac,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    sim_vac.context.setPositions(vac_pos)
    sim_vac.minimizeEnergy(maxIterations=500)
    relaxed_pos = sim_vac.context.getState(getPositions=True).getPositions()

    # Re-center solute at box midpoint
    pts = np.asarray(
        [[p[0], p[1], p[2]] for p in relaxed_pos.value_in_unit(unit.nanometer)],
        dtype=np.float64,
    )
    pts = pts - np.mean(pts, axis=0) + center_shift
    centered_pos = [
        openmm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in pts
    ] * unit.nanometer

    modeller = app.Modeller(top, centered_pos)
    solvent_kwargs = {
        "model": water_model,
        "boxSize": openmm.Vec3(box_nm, box_nm, box_nm) * unit.nanometer,
        "neutralize": False,
    }
    if ionic_strength_molar > 0.0:
        solvent_kwargs["ionicStrength"] = float(ionic_strength_molar) * unit.molar
    modeller.addSolvent(ff, **solvent_kwargs)

    sys_kwargs = {
        "nonbondedMethod": app.PME,
        "nonbondedCutoff": float(nonbonded_cutoff_nm) * unit.nanometer,
        "constraints": app.HBonds,
        "ewaldErrorTolerance": float(ewald_error_tolerance),
    }
    if switch_distance_nm is not None:
        sys_kwargs["switchDistance"] = float(switch_distance_nm) * unit.nanometer

    system = ff.createSystem(modeller.topology, **sys_kwargs)
    nb_force = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    return modeller, system, nb_force


def build_buffer_calibration_box(
    box_nm: float = 3.2,
    nonbonded_cutoff_nm: float = 1.2,
    switch_distance_nm: Optional[float] = 1.0,
    ewald_error_tolerance: float = 5e-4,
    water_model: str = "tip3p",
    forcefield_files: Sequence[str] = ("charmm36.xml", "charmm36/water.xml"),
) -> Tuple[object, object, object]:
    """Build a pure TIP3P water box ready for ``BUF`` calibration."""
    import openmm
    import openmm.app as app
    import openmm.unit as unit

    ff = app.ForceField(*forcefield_files)
    modeller = app.Modeller(app.Topology(), [] * unit.nanometer)
    modeller.addSolvent(
        ff,
        model=water_model,
        boxSize=openmm.Vec3(box_nm, box_nm, box_nm) * unit.nanometer,
        neutralize=False,
    )
    sys_kwargs = {
        "nonbondedMethod": app.PME,
        "nonbondedCutoff": float(nonbonded_cutoff_nm) * unit.nanometer,
        "constraints": app.HBonds,
        "ewaldErrorTolerance": float(ewald_error_tolerance),
    }
    if switch_distance_nm is not None:
        sys_kwargs["switchDistance"] = float(switch_distance_nm) * unit.nanometer

    system = ff.createSystem(modeller.topology, **sys_kwargs)
    nb_force = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    return modeller, system, nb_force
