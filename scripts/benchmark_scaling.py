#!/usr/bin/env python3
"""O(1) scaling benchmark for scalable Constant-pH MD (Aho et al., JCTC 2022).

Measures wall-clock throughput (ns/day) and relative overhead vs fixed-charge MD
on a periodic explicit-water PME system as the number of titratable sites scales
across ``1, 10, 50, 100`` (plus collective ``BUF`` proton-buffer particles).

Example usage:
    python scripts/benchmark_scaling.py --platform CUDA --n-waters 3000 --steps 2000
    python scripts/benchmark_scaling.py --platform Reference --n-waters 1000 --steps 100
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit

from omm_cph.parameters import BufferSpec


def _select_platform(name: str) -> openmm.Platform:
    if name.lower() != "auto":
        return openmm.Platform.getPlatformByName(name)
    available = {
        openmm.Platform.getPlatform(i).getName()
        for i in range(openmm.Platform.getNumPlatforms())
    }
    for candidate in ("CUDA", "Metal", "OpenCL", "CPU", "Reference"):
        if candidate in available:
            return openmm.Platform.getPlatformByName(candidate)
    return openmm.Platform.getPlatform(0)


def _build_benchmark_system(
    n_waters: int,
    max_sites: int,
    n_buffers: int,
    cutoff_nm: float,
) -> Tuple[openmm.System, List[openmm.Vec3], List[List[int]], List[int], List[Tuple[int, int, float]]]:
    """Build a deterministic periodic TIP3P + solute-site + BUF PME benchmark box.

    Keeping ``max_sites`` 7-atom solute groups and ``n_buffers`` buffer particles
    in the box for both the fixed-charge baseline and all titratable-site counts
    ensures identical particle counts, PME grids, and nonbonded workloads.
    """
    # Water density ~33.3 molecules / nm^3 -> reserve extra volume for 7-atom sites
    vol_nm3 = max(16.0, (n_waters + 8 * max_sites + n_buffers) / 30.0)
    box_nm = vol_nm3 ** (1.0 / 3.0)
    box_vec = [
        openmm.Vec3(box_nm, 0.0, 0.0) * unit.nanometer,
        openmm.Vec3(0.0, box_nm, 0.0) * unit.nanometer,
        openmm.Vec3(0.0, 0.0, box_nm) * unit.nanometer,
    ]

    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(*box_vec)

    bonds = openmm.HarmonicBondForce()
    angles = openmm.HarmonicAngleForce()
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb.setCutoffDistance(cutoff_nm * unit.nanometer)

    positions: List[openmm.Vec3] = []
    site_atom_groups: List[List[int]] = []
    exc_14_pairs: List[Tuple[int, int, float]] = []

    # Place max_sites 7-atom titratable residues + n_buffers BUF + n_waters TIP3P on a 3D lattice
    n_slots = max_sites + n_buffers + n_waters
    grid_n = math.ceil(n_slots ** (1.0 / 3.0))
    spacing = box_nm / grid_n

    slot_centers: List[np.ndarray] = []
    for ix in range(grid_n):
        for iy in range(grid_n):
            for iz in range(grid_n):
                if len(slot_centers) >= n_slots:
                    break
                slot_centers.append(
                    np.array(
                        [(ix + 0.5) * spacing, (iy + 0.5) * spacing, (iz + 0.5) * spacing],
                        dtype=np.float64,
                    )
                )
            if len(slot_centers) >= n_slots:
                break
        if len(slot_centers) >= n_slots:
            break

    # 1. Add max_sites 7-atom linear/branched solute residues (charges initially zeroed)
    # Local offsets within +/- 0.12 nm of slot center
    local_offsets = [
        np.array([-0.10, 0.00, 0.00]),
        np.array([-0.14, 0.08, 0.05]),
        np.array([-0.14, -0.08, 0.05]),
        np.array([0.00, 0.00, 0.00]),
        np.array([0.07, 0.08, 0.00]),
        np.array([0.07, -0.08, 0.00]),
        np.array([0.13, -0.08, 0.05]),
    ]
    masses_7 = [12.011, 1.008, 1.008, 12.011, 15.999, 15.999, 1.008]
    sigmas_7 = [0.34, 0.24, 0.24, 0.34, 0.30, 0.30, 0.04]
    eps_7 = [0.40, 0.10, 0.10, 0.40, 0.50, 0.50, 0.192464]

    for s_idx in range(max_sites):
        ctr = slot_centers[s_idx]
        base = system.getNumParticles()
        group = []
        for k in range(7):
            pidx = system.addParticle(masses_7[k])
            nb.addParticle(0.0, sigmas_7[k], eps_7[k])
            pt = ctr + local_offsets[k]
            positions.append(openmm.Vec3(float(pt[0]), float(pt[1]), float(pt[2])))
            group.append(pidx)
        site_atom_groups.append(group)

        # Bonds (0-1, 0-2, 0-3, 3-4, 3-5, 5-6) with HBonds constraints on H atoms
        system.addConstraint(base + 0, base + 1, 0.109)
        system.addConstraint(base + 0, base + 2, 0.109)
        system.addConstraint(base + 5, base + 6, 0.096)
        bonds.addBond(base + 0, base + 3, 0.152, 200000.0)
        bonds.addBond(base + 3, base + 4, 0.125, 400000.0)
        bonds.addBond(base + 3, base + 5, 0.134, 350000.0)
        angles.addAngle(base + 0, base + 3, base + 4, 2.1, 400.0)
        angles.addAngle(base + 0, base + 3, base + 5, 2.0, 400.0)
        angles.addAngle(base + 3, base + 5, base + 6, 1.9, 300.0)
        angles.addAngle(base + 1, base + 0, base + 2, 1.91, 300.0)
        angles.addAngle(base + 1, base + 0, base + 3, 1.91, 300.0)
        angles.addAngle(base + 2, base + 0, base + 3, 1.91, 300.0)
        angles.addAngle(base + 4, base + 3, base + 5, 2.15, 600.0)

        # Exclusions for 1-2/1-3 and scaled 1-4 exceptions
        bonded_12_13 = [
            (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3),
            (3, 4), (3, 5), (4, 5), (3, 6), (5, 6), (0, 4), (0, 5),
        ]
        for a, b in bonded_12_13:
            nb.addException(base + a, base + b, 0.0, 0.1, 0.0)
        pairs_14 = [(1, 4), (1, 5), (2, 4), (2, 5), (0, 6), (4, 6)]
        for a, b in pairs_14:
            nb.addException(base + a, base + b, 0.0, 0.25, 0.05)
            exc_14_pairs.append((base + a, base + b, 1.0))

    # 2. Add n_buffers BUF particles
    buf_spec = BufferSpec()
    buffer_indices: List[int] = []
    for b_idx in range(n_buffers):
        ctr = slot_centers[max_sites + b_idx]
        pidx = system.addParticle(buf_spec.mass)
        nb.addParticle(0.0, buf_spec.sigma_nonwater, buf_spec.epsilon_nonwater)
        positions.append(openmm.Vec3(float(ctr[0]), float(ctr[1]), float(ctr[2])))
        buffer_indices.append(pidx)

    # 3. Add n_waters TIP3P water molecules (constrained rigid TIP3P)
    # O-H = 0.09572 nm, H-H = 0.15139 nm (angle 104.52 deg)
    r_oh = 0.09572
    half_ang = math.radians(104.52 * 0.5)
    h1_off = np.array([r_oh * math.sin(half_ang), r_oh * math.cos(half_ang), 0.0])
    h2_off = np.array([-r_oh * math.sin(half_ang), r_oh * math.cos(half_ang), 0.0])

    for w_idx in range(n_waters):
        ctr = slot_centers[max_sites + n_buffers + w_idx]
        o_idx = system.addParticle(15.9994)
        h1_idx = system.addParticle(1.008)
        h2_idx = system.addParticle(1.008)

        nb.addParticle(-0.834, 0.315075, 0.636386)
        nb.addParticle(0.417, 0.04, 0.0)
        nb.addParticle(0.417, 0.04, 0.0)

        system.addConstraint(o_idx, h1_idx, r_oh)
        system.addConstraint(o_idx, h2_idx, r_oh)
        system.addConstraint(h1_idx, h2_idx, 0.15139)

        nb.addException(o_idx, h1_idx, 0.0, 0.1, 0.0)
        nb.addException(o_idx, h2_idx, 0.0, 0.1, 0.0)
        nb.addException(h1_idx, h2_idx, 0.0, 0.1, 0.0)

        positions.append(openmm.Vec3(float(ctr[0]), float(ctr[1]), float(ctr[2])))
        p1 = ctr + h1_off
        p2 = ctr + h2_off
        positions.append(openmm.Vec3(float(p1[0]), float(p1[1]), float(p1[2])))
        positions.append(openmm.Vec3(float(p2[0]), float(p2[1]), float(p2[2])))

    system.addForce(bonds)
    system.addForce(angles)
    system.addForce(nb)
    return system, positions, site_atom_groups, buffer_indices, exc_14_pairs


def _attach_constant_ph_force(
    system: openmm.System,
    site_atom_groups: Sequence[Sequence[int]],
    buffer_indices: Sequence[int],
    exc_14_pairs: Sequence[Tuple[int, int, float]],
    n_sites: int,
) -> openmm.ConstantPHForce:
    """Attach a ConstantPHForce with ``n_sites`` titratable sites + collective BUF."""
    cph = openmm.ConstantPHForce()
    cph.setPH(4.25)
    cph.setTemperature(300.0)
    cph.setLambdaMass(5.0)
    cph.setThermostatTau(2.0)
    cph.setUseChargeConstraints(True)
    cph.setUseMultiStateConstraints(False)
    cph.setRandomNumberSeed(2025)

    # ASP-like 7-atom charges: state0 neutral (0.0), state1 has net -0.1 e
    # so even 100 sites remain safely neutralized within [-0.5, +0.5] * n_buffers
    q0 = [-0.21, 0.09, 0.09, 0.75, -0.55, -0.61, 0.44]
    q1 = [-0.21, 0.09, 0.09, 0.75, -0.56, -0.66, 0.40]  # sum = -0.10 e
    coeffs = [0.0]

    g_res = cph.addGroupType("SITE", 1, q0)
    cph.setGroupTypeStateParameters(g_res, 0, q1, 4.25, coeffs)

    buf_spec = BufferSpec()
    g_buf = cph.addGroupType("BUF", 1, [buf_spec.q_min])
    cph.setGroupTypeStateParameters(g_buf, 0, [buf_spec.q_max], 4.25, [0.0])

    active_atoms = set()
    for s_idx in range(n_sites):
        atoms = list(site_atom_groups[s_idx])
        cph.addSite(g_res, atoms, [0.0], barrier=5.0, chargeConstraintGroup=0)
        active_atoms.update(atoms)

    # Collective buffer starts at lambda_buf = 0.5 (q_buf = 0.0) since Q_nonbuf == 0
    cph.addSite(
        g_buf,
        list(buffer_indices),
        [0.5],
        barrier=0.0,
        chargeConstraintGroup=0,
        isBuffer=True,
        bufferMultiplier=len(buffer_indices),
    )

    for p1, p2, scale in exc_14_pairs:
        if p1 in active_atoms or p2 in active_atoms:
            cph.addScaled14Exception(p1, p2, scale)

    system.addForce(cph)
    return cph


def _benchmark_one(
    n_sites: Optional[int],
    n_waters: int,
    max_sites: int,
    n_buffers: int,
    cutoff_nm: float,
    dt_ps: float,
    warmup_steps: int,
    steps: int,
    platform: openmm.Platform,
) -> Dict[str, Any]:
    """Run warmup + timed MD steps for baseline (n_sites=None) or CpHMD (n_sites >= 1)."""
    system, positions, site_groups, buf_indices, exc_pairs = _build_benchmark_system(
        n_waters=n_waters,
        max_sites=max_sites,
        n_buffers=n_buffers,
        cutoff_nm=cutoff_nm,
    )

    cph: Optional[openmm.ConstantPHForce] = None
    if n_sites is not None:
        cph = _attach_constant_ph_force(system, site_groups, buf_indices, exc_pairs, n_sites)
        nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
        q0 = [-0.21, 0.09, 0.09, 0.75, -0.55, -0.61, 0.44]
        for s_idx in range(n_sites):
            for atom_idx, q in zip(site_groups[s_idx], q0):
                _, sig, eps = nb.getParticleParameters(atom_idx)
                nb.setParticleParameters(atom_idx, q, sig, eps)

    integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, dt_ps)
    integrator.setRandomNumberSeed(1234)
    context = openmm.Context(system, integrator, platform)
    context.setPositions(positions * unit.nanometer)

    if cph is not None:
        cph.setCalibrationMode(True)
        cph.updateParametersInContext(context)
    openmm.LocalEnergyMinimizer.minimize(context, 10.0, 50)
    if cph is not None:
        cph.setCalibrationMode(False)
        cph.updateParametersInContext(context)

    context.setVelocitiesToTemperature(300.0, 1234)

    # Warmup (JIT / PME plan / GPU kernel compilation)
    if warmup_steps > 0:
        integrator.step(warmup_steps)
    # Force device synchronization
    context.getState(getPositions=True)

    t0 = time.perf_counter()
    integrator.step(steps)
    context.getState(getPositions=True)
    elapsed = time.perf_counter() - t0

    sim_ns = steps * dt_ps * 1e-3
    ns_per_day = sim_ns / (elapsed / 86400.0)

    n_coords = cph.getNumLambdaCoordinates() if cph is not None else 0
    return {
        "mode": "Fixed-charge MD" if n_sites is None else "Constant-pH MD",
        "n_sites": 0 if n_sites is None else n_sites,
        "n_lambda_coords": n_coords,
        "total_atoms": system.getNumParticles(),
        "elapsed_s": elapsed,
        "ns_per_day": ns_per_day,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark O(1) scaling of ConstantPHForce vs fixed-charge MD."
    )
    parser.add_argument("--n-waters", type=int, default=1500, help="Number of TIP3P water molecules (default: 1500).")
    parser.add_argument("--steps", type=int, default=1000, help="Timed MD steps per benchmark run (default: 1000).")
    parser.add_argument("--warmup-steps", type=int, default=200, help="Warmup steps before timing (default: 200).")
    parser.add_argument("--platform", type=str, default="auto", help="OpenMM Platform name or 'auto' (default: auto).")
    parser.add_argument(
        "--site-counts",
        type=int,
        nargs="+",
        default=[1, 10, 50, 100],
        help="Titratable site counts to benchmark (default: 1 10 50 100).",
    )
    parser.add_argument("--n-buffers", type=int, default=20, help="Number of collective BUF particles (default: 20).")
    parser.add_argument("--dt-ps", type=float, default=0.002, help="Timestep in ps (default: 0.002).")
    parser.add_argument("--cutoff-nm", type=float, default=0.9, help="PME/nonbonded cutoff in nm (default: 0.9).")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    platform = _select_platform(args.platform)
    max_sites = max(args.site_counts)

    print(f"Platform: {platform.getName()} | Waters: {args.n_waters} | Steps: {args.steps} (+{args.warmup_steps} warmup)")

    results: List[Dict[str, Any]] = []
    baseline = _benchmark_one(
        n_sites=None,
        n_waters=args.n_waters,
        max_sites=max_sites,
        n_buffers=args.n_buffers,
        cutoff_nm=args.cutoff_nm,
        dt_ps=args.dt_ps,
        warmup_steps=args.warmup_steps,
        steps=args.steps,
        platform=platform,
    )
    baseline["overhead_pct"] = 0.0
    results.append(baseline)

    base_time = baseline["elapsed_s"]
    for n_sites in args.site_counts:
        row = _benchmark_one(
            n_sites=n_sites,
            n_waters=args.n_waters,
            max_sites=max_sites,
            n_buffers=args.n_buffers,
            cutoff_nm=args.cutoff_nm,
            dt_ps=args.dt_ps,
            warmup_steps=args.warmup_steps,
            steps=args.steps,
            platform=platform,
        )
        row["overhead_pct"] = 100.0 * (row["elapsed_s"] - base_time) / base_time
        results.append(row)

    print()
    print("| Mode | Sites | Lambda Coords | Total Atoms | Elapsed (s) | Throughput (ns/day) | Overhead (%) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in results:
        print(
            f"| {r['mode']} | {r['n_sites']} | {r['n_lambda_coords']} | {r['total_atoms']} | "
            f"{r['elapsed_s']:.4f} | {r['ns_per_day']:.3f} | {r['overhead_pct']:+.2f}% |"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "platform": platform.getName(),
            "n_waters": args.n_waters,
            "steps": args.steps,
            "warmup_steps": args.warmup_steps,
            "dt_ps": args.dt_ps,
            "cutoff_nm": args.cutoff_nm,
            "n_buffers": args.n_buffers,
            "results": results,
        }
        with args.json_out.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
