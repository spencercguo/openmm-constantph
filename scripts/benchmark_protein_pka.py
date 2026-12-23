#!/usr/bin/env python3
"""Protein pKa validation benchmark driver for OpenMM constant-pH molecular dynamics.

Prepares a protonated, solvated protein (default benchmarks: Cardiotoxin V
``1CVO``, BBL ``1W4H``, or HEWL ``2LZT``, or any user-supplied PDB file) with
CHARMM36m or Amber ff14SB + TIP3P, registers titratable residues and collective
``BUF`` particles via ``ConstantPHBuilder``, runs either pH replica-exchange
molecular dynamics (``PHReplicaExchange``) or an independent pH titration series
(``ConstantPHSimulation.run_ph_series``), fits per-residue Henderson--Hasselbalch
or Hill pKa curves, and reports RMSE and MAE against experimental pKa values.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit

from omm_cph import (
    ConstantPHBuilder,
    ConstantPHSimulation,
    PHReplicaExchange,
    calibrated_amber14sb_library,
    calibrated_charmm36m_library,
    compute_multisite_populations,
    compute_protonation_fraction,
    default_amber14sb_library,
    default_charmm36m_library,
    fit_titration_curve,
    load_parameter_library,
)

# Experimental NMR pKa reference tables (Aho et al., JCTC 2022; Buslaev et al., JCTC 2022; PKAD)
BENCHMARK_PROTEINS: Dict[str, Dict[str, Any]] = {
    "cardiotoxinv": {
        "pdb_id": "1CVO",
        "description": "Cardiotoxin V (62 residues; Aho et al. JCTC 2022)",
        "default_ph": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "titratable_types": ["ASP", "GLU", "HIS"],
        "experimental_pka": {
            "HIS4": 5.4,
            "GLU17": 4.0,
            "ASP42": 3.2,
            "ASP59": 2.3,  # experimental <= 2.3 (salt bridge with LYS2)
        },
    },
    "bbl": {
        "pdb_id": "1W4H",
        "description": "BBL peripheral subunit-binding domain (45 residues; Buslaev et al. JCTC 2022)",
        "default_ph": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "titratable_types": ["ASP", "GLU", "HIS"],
        "experimental_pka": {
            "ASP129": 3.9,
            "GLU141": 4.5,
            "HIS142": 6.5,
            "ASP145": 3.7,
            "GLU161": 3.7,
            "ASP162": 3.2,
            "GLU164": 4.5,
            "HIS166": 5.4,
        },
    },
    "hewl": {
        "pdb_id": "2LZT",
        "description": "Hen Egg White Lysozyme (129 residues; classic CpHMD benchmark)",
        "default_ph": [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5],
        "titratable_types": ["ASP", "GLU", "HIS"],
        "experimental_pka": {
            "GLU7": 2.6,
            "HIS15": 5.5,
            "ASP18": 2.8,
            "GLU35": 6.1,
            "ASP48": 1.4,
            "ASP52": 3.6,
            "ASP66": 1.2,
            "ASP87": 2.2,
            "ASP101": 4.5,
            "ASP119": 3.5,
        },
    },
}


def _select_platform(name: str) -> openmm.Platform:
    if name.lower() != "auto":
        return openmm.Platform.getPlatformByName(name)
    available = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    for pref in ("CUDA", "Metal", "OpenCL", "CPU", "Reference"):
        if pref in available:
            return openmm.Platform.getPlatformByName(pref)
    return openmm.Platform.getPlatform(0)


def _fetch_pdb(pdb_id: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    print(f"Downloading {url} -> {dest}...", flush=True)
    urllib.request.urlretrieve(url, dest)
    return dest


def _add_missing_terminal_oxt(modeller: app.Modeller) -> Tuple[app.Modeller, int]:
    """Add missing C-terminal ``OXT`` carboxylate oxygen on uncapped protein chains.

    Some PDB structures (notably NMR structures such as Cardiotoxin V ``1CVO``)
    omit the C-terminal ``OXT`` heavy atom. OpenMM's ``Modeller.addHydrogens``
    only adds hydrogens, so CHARMM36's ``CTER`` patch fails to match a terminal
    residue that has only ``(C, O)`` and no external peptide bond on ``C``.
    """
    cap_resnames = {"ACE", "NME", "NH2", "NHE", "CT1", "CT2", "CT3"}
    cterm_atom_names = {"OXT", "OT2", "OC2", "O2", "NT", "NXT"}

    ext_bonded: set[int] = set()
    for bond in modeller.topology.bonds():
        if bond.atom1.residue != bond.atom2.residue:
            ext_bonded.add(bond.atom1.index)
            ext_bonded.add(bond.atom2.index)

    # Identify chains needing OXT before copying topology
    targets: Dict[int, Tuple[int, int, int]] = {}
    for chain in modeller.topology.chains():
        residues = list(chain.residues())
        if not residues:
            continue
        last_res = residues[-1]
        if last_res.name.strip().upper() in cap_resnames:
            continue
        by_name = {a.name.strip(): a for a in last_res.atoms()}
        if set(by_name.keys()) & cterm_atom_names:
            continue
        ca_atom = by_name.get("CA")
        c_atom = by_name.get("C")
        o_atom = by_name.get("O") or by_name.get("OT1") or by_name.get("OC1")
        if ca_atom is None or c_atom is None or o_atom is None:
            continue
        if c_atom.index in ext_bonded:
            continue
        targets[last_res.index] = (ca_atom.index, c_atom.index, o_atom.index)

    if not targets:
        return modeller, 0

    pos_nm = np.asarray(modeller.positions.value_in_unit(unit.nanometer), dtype=np.float64)
    new_top = app.Topology()
    new_top.setPeriodicBoxVectors(modeller.topology.getPeriodicBoxVectors())
    new_pos: List[openmm.Vec3] = []
    atom_map: Dict[app.Atom, app.Atom] = {}
    extra_bonds: List[Tuple[app.Atom, app.Atom]] = []

    for chain in modeller.topology.chains():
        new_chain = new_top.addChain(chain.id)
        for res in chain.residues():
            new_res = new_top.addResidue(res.name, new_chain, res.id, res.insertionCode)
            c_new_atom: Optional[app.Atom] = None
            target_info = targets.get(res.index)
            for atom in res.atoms():
                new_atom = new_top.addAtom(atom.name, atom.element, new_res, atom.id)
                atom_map[atom] = new_atom
                p = pos_nm[atom.index]
                new_pos.append(openmm.Vec3(float(p[0]), float(p[1]), float(p[2])))
                if target_info is not None and atom.index == target_info[1]:
                    c_new_atom = new_atom
            if target_info is not None and c_new_atom is not None:
                ca_idx, c_idx, o_idx = target_info
                p_ca = pos_nm[ca_idx]
                p_c = pos_nm[c_idx]
                p_o = pos_nm[o_idx]
                v_ca = p_ca - p_c
                v_o = p_o - p_c
                u_ca = v_ca / max(float(np.linalg.norm(v_ca)), 1e-12)
                u_o = v_o / max(float(np.linalg.norm(v_o)), 1e-12)
                d = -(u_ca + u_o)
                d_norm = float(np.linalg.norm(d))
                if d_norm < 1e-6:
                    ref = np.array([1.0, 0.0, 0.0]) if abs(u_ca[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                    d = np.cross(u_ca, ref)
                    d /= float(np.linalg.norm(d))
                else:
                    d /= d_norm
                # Ideal sp2 carboxylate C-O bond length (0.125 nm = 1.25 A)
                p_oxt = p_c + 0.125 * d
                oxt_atom = new_top.addAtom("OXT", app.Element.getBySymbol("O"), new_res)
                new_pos.append(openmm.Vec3(float(p_oxt[0]), float(p_oxt[1]), float(p_oxt[2])))
                extra_bonds.append((c_new_atom, oxt_atom))

    for bond in modeller.topology.bonds():
        new_top.addBond(atom_map[bond.atom1], atom_map[bond.atom2], type=bond.type, order=bond.order)
    for a1, a2 in extra_bonds:
        new_top.addBond(a1, a2)

    return app.Modeller(new_top, new_pos * unit.nanometer), len(targets)


def _prepare_protonated_protein(
    pdb_path: Path,
    titratable_types: Sequence[str],
    padding_nm: float,
    ionic_strength_molar: float,
    cutoff_nm: float,
    switch_nm: Optional[float],
    forcefield_files: Sequence[str] = ("charmm36.xml", "charmm36/water.xml"),
) -> Tuple[app.Modeller, openmm.System, openmm.NonbondedForce]:
    """Strip waters/heterogens, protonate titratable residues, solvate, and build System."""
    pdb = app.PDBFile(str(pdb_path))
    ff = app.ForceField(*forcefield_files)
    modeller = app.Modeller(pdb.topology, pdb.positions)

    # Remove crystallographic waters and non-protein heterogens
    standard_aa = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        "ASH", "ASPP", "GLH", "GLUP", "HIP", "HID", "HIE", "HSP", "HSD", "HSE",
        "CYX", "LYN", "LSN", "ACE", "NME",
    }
    to_remove = [r for r in modeller.topology.residues() if r.name.strip().upper() not in standard_aa]
    if to_remove:
        modeller.delete(to_remove)

    # Strip existing hydrogens so Modeller rebuilds clean protonated titratable hydrogens
    existing_h = [a for a in modeller.topology.atoms() if a.element is not None and a.element.symbol == "H"]
    if existing_h:
        modeller.delete(existing_h)

    # Add missing C-terminal OXT oxygen if omitted by the input PDB (e.g. NMR 1CVO)
    modeller, n_oxt_added = _add_missing_terminal_oxt(modeller)
    if n_oxt_added:
        print(f"Added missing C-terminal OXT atom on {n_oxt_added} chain(s).", flush=True)

    # Build disulfide set so CYX disulfides stay intact
    disulfide_res = set()
    for b0, b1 in modeller.topology.bonds():
        if b0.name == "SG" and b1.name == "SG" and b0.residue != b1.residue:
            disulfide_res.add(b0.residue.index)
            disulfide_res.add(b1.residue.index)

    tit_set = {t.strip().upper() for t in titratable_types}
    variants: List[Optional[str]] = []
    for res in modeller.topology.residues():
        rname = res.name.strip().upper()
        if rname in ("ASP", "ASH", "ASPP") and "ASP" in tit_set:
            variants.append("ASH")
        elif rname in ("GLU", "GLH", "GLUP") and "GLU" in tit_set:
            variants.append("GLH")
        elif rname in ("HIS", "HIP", "HID", "HIE", "HSP", "HSD", "HSE") and "HIS" in tit_set:
            variants.append("HIP")
        elif rname in ("LYS", "LYN", "LSN") and "LYS" in tit_set:
            variants.append("LYS")
        elif rname == "CYS" and res.index not in disulfide_res and "CYS" in tit_set:
            variants.append("CYS")
        else:
            variants.append(None)

    modeller.addHydrogens(ff, pH=7.0, variants=variants)
    modeller.addSolvent(
        ff,
        model="tip3p",
        padding=float(padding_nm) * unit.nanometer,
        ionicStrength=float(ionic_strength_molar) * unit.molar,
        neutralize=True,
    )
    sys_kwargs: Dict[str, Any] = {
        "nonbondedMethod": app.PME,
        "nonbondedCutoff": float(cutoff_nm) * unit.nanometer,
        "constraints": app.HBonds,
        "ewaldErrorTolerance": 5e-4,
    }
    if switch_nm is not None:
        sys_kwargs["switchDistance"] = float(switch_nm) * unit.nanometer
    system = ff.createSystem(modeller.topology, **sys_kwargs)
    nb_force = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    return modeller, system, nb_force


def _build_protein_cph_sim(
    modeller: app.Modeller,
    base_system_xml: str,
    lib: Any,
    titratable_types: Sequence[str],
    pH: float,
    temperature: float,
    dt_ps: float,
    barrier_kj: float,
    carboxyl_barrier_kj: float,
    n_buffers: Optional[int],
    platform: openmm.Platform,
    use_barostat: bool,
) -> Tuple[ConstantPHSimulation, ConstantPHBuilder, List[Any]]:
    """Construct one independent ConstantPHSimulation replica from serialized base System."""
    system = openmm.XmlSerializer.deserialize(base_system_xml)
    if use_barostat:
        system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, float(temperature) * unit.kelvin, 25))
    nb_force = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))

    # Build a fresh topology copy only if buffer insertion needs to append atoms;
    # for solvated proteins there are always plenty of bulk waters to repurpose in place.
    builder = ConstantPHBuilder(
        library=lib,
        pH=pH,
        temperature=temperature,
        lambda_mass=5.0,
        thermostat_tau=2.0,
        use_charge_constraints=True,
        use_multisite_constraints=True,
    )
    tit_set = {t.strip().upper() for t in titratable_types}
    alias_to_canon = {
        "ASP": "ASP", "ASPP": "ASP", "ASH": "ASP",
        "GLU": "GLU", "GLUP": "GLU", "GLH": "GLU", "GLUH": "GLU",
        "HIS": "HIS", "HSP": "HIS", "HSD": "HIS", "HSE": "HIS", "HIP": "HIS", "HID": "HIS", "HIE": "HIS",
        "LYS": "LYS", "LSN": "LYS", "LYN": "LYS",
        "TYR": "TYR", "TYM": "TYR", "TYD": "TYR",
        "CYS": "CYS", "CYM": "CYS", "CYSD": "CYS",
    }
    disulfide_res = set()
    for b0, b1 in modeller.topology.bonds():
        if b0.name == "SG" and b1.name == "SG" and b0.residue != b1.residue:
            disulfide_res.add(b0.residue.index)
            disulfide_res.add(b1.residue.index)

    for res in modeller.topology.residues():
        canon = alias_to_canon.get(res.name.strip().upper())
        if canon is None or canon not in tit_set:
            continue
        if canon == "CYS" and res.index in disulfide_res:
            continue
        res_type = lib.resolve_residue_type(canon)
        eff_barrier = (0.5 * barrier_kj) if res_type.is_multisite else barrier_kj
        builder.register_site_from_residue(
            modeller.topology, res, type_name=canon, barrier=eff_barrier
        )

    builder.lower_carboxyl_dihedral_barriers(
        system, modeller.topology, target_barrier_kj=carboxyl_barrier_kj
    )
    builder.add_buffer_particles(
        modeller.topology,
        modeller.positions,
        system,
        nb_force,
        n_buffers=n_buffers,
        use_buslaev_water_lj=True,
    )
    cph_force, sites = builder.build_constant_ph_force(system, modeller.topology, nb_force)

    integrator = openmm.LangevinMiddleIntegrator(
        float(temperature) * unit.kelvin,
        1.0 / unit.picosecond,
        float(dt_ps) * unit.picosecond,
    )
    cph_sim = ConstantPHSimulation(
        modeller.topology,
        system,
        integrator,
        cph_force,
        platform=platform,
        positions=modeller.positions,
        multisite_ph_tracking_states=builder.ph_tracking_states,
    )
    return cph_sim, builder, sites


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Protein pKa validation benchmark for OpenMM CpHMD.")
    parser.add_argument(
        "--benchmark",
        type=str,
        default="cardiotoxinv",
        choices=sorted(BENCHMARK_PROTEINS.keys()),
        help="Built-in experimental benchmark protein (default: cardiotoxinv).",
    )
    parser.add_argument("--pdb", type=Path, default=None, help="Optional custom PDB file (overrides --benchmark download).")
    parser.add_argument(
        "--forcefield",
        type=str,
        default="charmm36m",
        choices=["charmm36m", "amber14sb"],
        help="Force-field preset (default: charmm36m).",
    )
    parser.add_argument(
        "--ff-xml",
        nargs="+",
        default=None,
        help="Optional override for OpenMM ForceField XML files.",
    )
    parser.add_argument("--library", type=Path, default=None, help="Parameter library JSON (defaults to calibrated library for --forcefield if available).")
    parser.add_argument("--platform", type=str, default="auto", help="OpenMM platform (auto, CUDA, Metal, CPU).")
    parser.add_argument("--mode", type=str, default="remd", choices=["remd", "series"], help="Sampling mode: pH-REMD or pH series (default: remd).")
    parser.add_argument("--ph-values", type=float, nargs="+", default=None, help="pH ladder (defaults to benchmark preset).")
    parser.add_argument("--titratable-types", type=str, nargs="+", default=None, help="Titratable residue types (e.g. ASP GLU HIS).")
    parser.add_argument("--padding-nm", type=float, default=1.0, help="Solvent padding around protein in nm (default: 1.0).")
    parser.add_argument("--ionic-strength", type=float, default=0.15, help="NaCl ionic strength in M (default: 0.15).")
    parser.add_argument("--cutoff-nm", type=float, default=None, help="PME/LJ cutoff in nm (default: 1.2 charmm36m, 1.0 amber14sb).")
    parser.add_argument("--switch-nm", type=str, default="auto", help="LJ switching distance in nm, 'none', or 'auto' (default: auto).")
    parser.add_argument("--temperature", type=float, default=300.0, help="Temperature in K (default: 300.0).")
    parser.add_argument("--dt-ps", type=float, default=0.002, help="Timestep in ps (default: 0.002).")
    parser.add_argument("--barrier-kj", type=float, default=5.0, help="Double-well barrier in kJ/mol (default: 5.0).")
    parser.add_argument("--carboxyl-barrier-kj", type=float, default=2.0, help="Per-torsion carboxyl C-O-H barrier (default: 2.0 kJ/mol).")
    parser.add_argument("--n-buffers", type=int, default=None, help="Override BUF particle count (default: recommended_buffer_count).")
    parser.add_argument("--equil-steps", type=int, default=25000, help="Frozen-lambda equilibration steps per replica (default: 25000 = 50 ps).")
    parser.add_argument("--remd-cycles", type=int, default=2000, help="pH-REMD production cycles (default: 2000).")
    parser.add_argument("--remd-equil-cycles", type=int, default=200, help="pH-REMD equilibration cycles (default: 200).")
    parser.add_argument("--steps-per-cycle", type=int, default=500, help="MD steps per pH-REMD cycle (default: 500 = 1 ps).")
    parser.add_argument("--series-steps", type=int, default=1000000, help="Production steps per pH in series mode (default: 1e6 = 2 ns).")
    parser.add_argument("--no-barostat", action="store_true", help="Disable MonteCarloBarostat.")
    parser.add_argument("--output-dir", type=Path, default=Path("protein_pka_out"), help="Output directory for trajectories and report JSON.")
    args = parser.parse_args(argv)

    spec = BENCHMARK_PROTEINS[args.benchmark]
    ph_values = list(args.ph_values) if args.ph_values is not None else list(spec["default_ph"])
    tit_types = list(args.titratable_types) if args.titratable_types is not None else list(spec["titratable_types"])
    exp_pka: Dict[str, float] = dict(spec["experimental_pka"]) if args.pdb is None else {}

    if args.forcefield == "amber14sb":
        ff_files: Tuple[str, ...] = tuple(args.ff_xml) if args.ff_xml else ("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")
        cutoff_nm = 1.0 if args.cutoff_nm is None else float(args.cutoff_nm)
    else:
        ff_files = tuple(args.ff_xml) if args.ff_xml else ("charmm36.xml", "charmm36/water.xml")
        cutoff_nm = 1.2 if args.cutoff_nm is None else float(args.cutoff_nm)

    sw_raw = args.switch_nm.strip().lower()
    if sw_raw == "auto":
        switch_nm: Optional[float] = 1.0 if args.forcefield == "charmm36m" else None
    elif sw_raw in ("none", "off", "null"):
        switch_nm = None
    else:
        switch_nm = float(args.switch_nm)

    if args.library is not None:
        lib = load_parameter_library(args.library)
    elif args.forcefield == "amber14sb":
        try:
            lib = calibrated_amber14sb_library()
        except FileNotFoundError:
            print("WARNING: Calibrated Amber ff14SB library not found; falling back to default_amber14sb_library().", flush=True)
            lib = default_amber14sb_library()
    else:
        try:
            lib = calibrated_charmm36m_library()
        except FileNotFoundError:
            print("WARNING: Calibrated library not found; falling back to default_charmm36m_library().", flush=True)
            lib = default_charmm36m_library()

    platform = _select_platform(args.platform)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pdb_path = args.pdb if args.pdb is not None else _fetch_pdb(spec["pdb_id"], args.output_dir / f"{spec['pdb_id']}.pdb")

    print(f"=== Protein pKa Benchmark: {spec['description']} ===", flush=True)
    print(f"Platform: {platform.getName()} | Forcefield: {args.forcefield} | Mode: {args.mode} | pH: {ph_values}", flush=True)

    modeller, base_system, _ = _prepare_protonated_protein(
        pdb_path=pdb_path,
        titratable_types=tit_types,
        padding_nm=args.padding_nm,
        ionic_strength_molar=args.ionic_strength,
        cutoff_nm=cutoff_nm,
        switch_nm=switch_nm,
        forcefield_files=ff_files,
    )
    base_system_xml = openmm.XmlSerializer.serialize(base_system)
    print(f"Prepared solvated system: {base_system.getNumParticles()} atoms", flush=True)

    t0 = time.perf_counter()
    if args.mode == "remd":
        replicas: List[ConstantPHSimulation] = []
        sites_ref: List[Any] = []
        for idx, ph in enumerate(ph_values):
            sim, _, sites = _build_protein_cph_sim(
                modeller=modeller,
                base_system_xml=base_system_xml,
                lib=lib,
                titratable_types=tit_types,
                pH=ph,
                temperature=args.temperature,
                dt_ps=args.dt_ps,
                barrier_kj=args.barrier_kj,
                carboxyl_barrier_kj=args.carboxyl_barrier_kj,
                n_buffers=args.n_buffers,
                platform=platform,
                use_barostat=not args.no_barostat,
            )
            if idx == 0:
                sites_ref = sites
                n_tit = sum(1 for s in sites if not s.is_buffer)
                n_buf = sum(s.buffer_multiplier for s in sites if s.is_buffer)
                print(
                    f"Registered {n_tit} titratable sites + {n_buf} BUF particles; "
                    f"equilibrating {len(ph_values)} replicas...",
                    flush=True,
                )
            sim.minimize(maxIterations=500)
            sim.equilibrate(steps=args.equil_steps, freeze_lambda=True, temperature=args.temperature)
            print(f"  Replica {idx + 1}/{len(ph_values)} (pH={ph:.2f}) equilibrated.", flush=True)
            replicas.append(sim)

        remd = PHReplicaExchange(replicas=replicas, pH_values=ph_values, temperature=args.temperature, seed=42)
        remd_res = remd.run(
            n_cycles=args.remd_cycles,
            steps_per_cycle=args.steps_per_cycle,
            equilibration_cycles=args.remd_equil_cycles,
            output_dir=args.output_dir,
            progress_interval=max(1, min(100, args.remd_cycles // 10)),
            save_interval=max(1, min(200, args.remd_cycles // 5)),
        )
        trajs_by_ph = remd_res.trajectories_by_ph
        print(f"pH-REMD acceptance rates: {np.round(remd_res.acceptance_rates, 3).tolist()}", flush=True)
    else:
        sim, _, sites_ref = _build_protein_cph_sim(
            modeller=modeller,
            base_system_xml=base_system_xml,
            lib=lib,
            titratable_types=tit_types,
            pH=ph_values[0],
            temperature=args.temperature,
            dt_ps=args.dt_ps,
            barrier_kj=args.barrier_kj,
            carboxyl_barrier_kj=args.carboxyl_barrier_kj,
            n_buffers=args.n_buffers,
            platform=platform,
            use_barostat=not args.no_barostat,
        )
        sim.minimize(maxIterations=500)
        sim.equilibrate(steps=args.equil_steps, freeze_lambda=True, temperature=args.temperature)
        trajs_by_ph = sim.run_ph_series(
            pH_values=ph_values,
            steps_per_ph=args.series_steps,
            equilibration_steps_per_ph=args.equil_steps,
            report_interval=args.steps_per_cycle,
            output_dir=args.output_dir,
        )

    # Analyze per-residue titration curves
    res_by_index = {r.index: r for r in modeller.topology.residues()}
    coord_offset = 0
    site_reports: Dict[str, Any] = {}
    errors: List[float] = []

    print("\n| Residue | Type | Pred pKa | StdErr | Hill n | Exp pKa | Error |", flush=True)
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |", flush=True)
    for site in sites_ref:
        n_coords = len(site.initial_lambdas)
        if site.is_buffer:
            coord_offset += n_coords
            continue
        res = res_by_index[site.residue_index]
        label = f"{site.type_name}{str(res.id).strip()}"

        s_list, err_list = [], []
        for ph in ph_values:
            arr = trajs_by_ph[float(ph)][:, coord_offset : coord_offset + n_coords]
            if n_coords == 1:
                pr = compute_protonation_fraction(arr[:, 0])
                s_list.append(float(pr.deprot_fraction))
                err_list.append(float(pr.deprot_stderr))
            else:
                mp = compute_multisite_populations(arr)
                s_list.append(float(1.0 - mp.populations[0]))
                err_list.append(float(mp.stderrs[0]))

        # Use unweighted HH/Hill fits so zero-transition endpoints (stderr=0) do not dominate
        fit = None
        try:
            fit = fit_titration_curve(ph_values, s_list, stderrs=None, fix_hill_n=False)
        except Exception:
            try:
                fit = fit_titration_curve(ph_values, s_list, stderrs=None, fix_hill_n=True)
            except Exception:
                fit = None

        exp_val = exp_pka.get(label)
        if fit is not None and math.isfinite(fit.pka):
            pka_val = float(fit.pka)
            pka_se = float(fit.pka_stderr)
            hill_n = float(fit.hill_n)
            r_sq = float(fit.r_squared)
            err_val = (pka_val - exp_val) if exp_val is not None else None
            if err_val is not None:
                errors.append(err_val)
            pka_str = f"{pka_val:.2f}"
            se_str = f"{pka_se:.2f}"
            hill_str = f"{hill_n:.2f}"
            err_str = f"{err_val:+.2f}" if err_val is not None else "—"
        else:
            pka_val = float("nan")
            pka_se = float("nan")
            hill_n = float("nan")
            r_sq = float("nan")
            err_val = None
            pka_str = "N/A"
            se_str = "N/A"
            hill_str = "N/A"
            err_str = "—"

        exp_str = f"{exp_val:.2f}" if exp_val is not None else "—"
        print(
            f"| {label} | {site.type_name} | {pka_str} | {se_str} | "
            f"{hill_str} | {exp_str} | {err_str} |",
            flush=True,
        )
        site_reports[label] = {
            "type": site.type_name,
            "pka": pka_val if math.isfinite(pka_val) else None,
            "pka_stderr": pka_se if math.isfinite(pka_se) else None,
            "hill_n": hill_n if math.isfinite(hill_n) else None,
            "r_squared": r_sq if math.isfinite(r_sq) else None,
            "deprot_by_ph": {f"{ph:.2f}": s for ph, s in zip(ph_values, s_list)},
            "stderr_by_ph": {f"{ph:.2f}": e for ph, e in zip(ph_values, err_list)},
            "exp_pka": exp_val,
            "error": err_val,
        }
        coord_offset += n_coords

    summary: Dict[str, Any] = {
        "benchmark": args.benchmark,
        "forcefield": args.forcefield,
        "forcefield_files": list(ff_files),
        "elapsed_s": time.perf_counter() - t0,
        "pH_values": ph_values,
        "sites": site_reports,
    }
    if errors:
        rmse = float(math.sqrt(np.mean(np.square(errors))))
        mae = float(np.mean(np.abs(errors)))
        summary["rmse_pka"] = rmse
        summary["mae_pka"] = mae
        print(f"\nBenchmark Summary vs Experiment ({len(errors)} residues): RMSE = {rmse:.2f}, MAE = {mae:.2f} pH units", flush=True)

    report_path = args.output_dir / f"pka_report_{args.benchmark}.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report to {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
