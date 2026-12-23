#!/usr/bin/env python3
"""CUDA/GPU kernel ablation and Nsight Systems profiling script for ConstantPHForce.

Decomposes Constant-pH MD step latency (us/step) into:
  1. Fixed-charge PME MD baseline
  2. Electrostatic potential (phi_i) gather overhead (calibrationMode=True)
  3. postStepUpdate lambda-dynamics + titratable charge/exclusion scatter overhead
  4. Charge-constraint / buffer overhead and marginal per-site scaling (1 -> 100 sites)

Optionally invokes ``nsys profile --stats=true`` (when ``--nsys`` is passed and
Nsight Systems is installed) to capture exact per-kernel GPU time and CUDA API
call/sync counts for fixed-charge vs. 1-site vs. 50-site CpHMD.

Example usage:
    pixi run profile-cuda -- --platform CUDA --n-waters 3000 6000 --steps 2000 --nsys \\
        --json-out benchmarks/cuda_profile_report.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import openmm
import openmm.unit as unit

from benchmark_scaling import _build_benchmark_system, _select_platform


def _attach_cph_force(
    system: openmm.System,
    site_atom_groups: Sequence[Sequence[int]],
    buffer_indices: Sequence[int],
    exc_14_pairs: Sequence[tuple],
    n_sites: int,
    *,
    calibration_mode: bool = False,
    use_charge_constraints: bool = True,
) -> openmm.ConstantPHForce:
    """Attach a ConstantPHForce with ``n_sites`` titratable sites (+ collective BUF)."""
    cph = openmm.ConstantPHForce()
    cph.setPH(4.0)
    cph.setTemperature(300.0)
    cph.setLambdaMass(5.0)
    cph.setThermostatTau(2.0)
    cph.setUseChargeConstraints(use_charge_constraints)
    cph.setUseMultiStateConstraints(True)
    cph.setCalibrationMode(calibration_mode)
    cph.setRandomNumberSeed(42)

    # Generic ASP-like 7-atom 2-state group type (calibrated CHARMM36m coefficients)
    q0 = [-0.21, 0.09, 0.09, 0.75, -0.55, -0.61, 0.44]
    q1 = [-0.28, 0.09, 0.09, 0.62, -0.76, -0.76, 0.00]
    coeffs = [
        185.59477315983162,
        -745.9505923412594,
        815.6593426242634,
        -348.7767730235044,
        -524.197769259578,
        41.586992570945384,
    ]
    gt_site = cph.addGroupType("ASP_BENCH", 1, q0)
    cph.setGroupTypeStateParameters(gt_site, 0, q1, 3.65, coeffs)

    active_atoms = set()
    for s_idx in range(n_sites):
        atoms = list(site_atom_groups[s_idx])
        active_atoms.update(atoms)
        cph.addSite(gt_site, atoms, [0.5], 5.0)

    if use_charge_constraints and buffer_indices:
        gt_buf = cph.addGroupType("BUF_BENCH", 1, [-0.5])
        buf_coeffs = [
            -237.80208212307454,
            185.78099225525986,
            384.5454738405894,
            -1111.5865551346765,
            491.43138524725373,
        ]
        cph.setGroupTypeStateParameters(gt_buf, 0, [0.5], 0.0, buf_coeffs)
        n_buf = len(buffer_indices)
        # Charge-neutral initial buffer lambda for n_sites at lam=0.5 (net -0.5*n_sites)
        q_buf_init = 0.5 * n_sites / float(n_buf)
        lam_buf_init = max(0.05, min(0.95, q_buf_init + 0.5))
        cph.addSite(
            gt_buf,
            list(buffer_indices),
            [lam_buf_init],
            barrier=0.0,
            chargeConstraintGroup=0,
            isBuffer=True,
            bufferMultiplier=n_buf,
        )

    for a, b, scale in exc_14_pairs:
        if a in active_atoms or b in active_atoms:
            cph.addScaled14Exception(a, b, scale)

    system.addForce(cph)
    return cph


def _run_case(
    mode: str,
    platform: openmm.Platform,
    n_waters: int,
    max_sites: int,
    n_buffers: int,
    cutoff_nm: float,
    warmup_steps: int,
    prod_steps: int,
    dt_ps: float,
) -> Dict[str, Any]:
    """Build and time one specific ablation mode."""
    system, positions, site_groups, buf_indices, exc_14 = _build_benchmark_system(
        n_waters=n_waters,
        max_sites=max_sites,
        n_buffers=n_buffers,
        cutoff_nm=cutoff_nm,
    )
    n_atoms = system.getNumParticles()

    cph: Optional[openmm.ConstantPHForce] = None
    if mode == "fixed_charge":
        n_sites = 0
        calib = False
        cc = False
    elif mode == "cph_calib_1site":
        n_sites = 1
        calib = True
        cc = True
        cph = _attach_cph_force(system, site_groups, buf_indices, exc_14, n_sites, calibration_mode=True, use_charge_constraints=True)
    elif mode == "cph_calib_50sites":
        n_sites = min(50, max_sites)
        calib = True
        cc = True
        cph = _attach_cph_force(system, site_groups, buf_indices, exc_14, n_sites, calibration_mode=True, use_charge_constraints=True)
    elif mode == "cph_noconstraint_1site":
        n_sites = 1
        calib = False
        cc = False
        cph = _attach_cph_force(system, site_groups, buf_indices, exc_14, n_sites, calibration_mode=False, use_charge_constraints=False)
    elif mode.startswith("cph_full_"):
        n_sites = min(int(mode.replace("cph_full_", "").replace("sites", "").replace("site", "")), max_sites)
        calib = False
        cc = True
        cph = _attach_cph_force(system, site_groups, buf_indices, exc_14, n_sites, calibration_mode=False, use_charge_constraints=True)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    integrator = openmm.LangevinMiddleIntegrator(
        300.0 * unit.kelvin,
        1.0 / unit.picosecond,
        dt_ps * unit.picosecond,
    )
    integrator.setRandomNumberSeed(42)
    ctx = openmm.Context(system, integrator, platform)
    ctx.setPositions(positions)
    if cph is not None and not calib:
        cph.setCalibrationMode(True)
        cph.updateParametersInContext(ctx)
    openmm.LocalEnergyMinimizer.minimize(ctx, maxIterations=250)
    if cph is not None and not calib:
        cph.setCalibrationMode(False)
        cph.updateParametersInContext(ctx)
    ctx.setVelocitiesToTemperature(300.0 * unit.kelvin, 42)

    if warmup_steps > 0:
        integrator.step(warmup_steps)
    # Synchronize device before timing
    ctx.getState(getPositions=True)

    t0 = time.perf_counter()
    integrator.step(prod_steps)
    ctx.getState(getPositions=True)
    elapsed_s = time.perf_counter() - t0

    ns_simulated = prod_steps * dt_ps * 1e-3
    ns_per_day = ns_simulated / (elapsed_s / 86400.0) if elapsed_s > 0 else 0.0
    us_per_step = (elapsed_s / prod_steps) * 1e6

    del ctx, integrator
    return {
        "mode": mode,
        "n_waters": n_waters,
        "n_atoms": n_atoms,
        "n_sites": n_sites,
        "calibration_mode": calib,
        "use_charge_constraints": cc,
        "prod_steps": prod_steps,
        "elapsed_s": elapsed_s,
        "us_per_step": us_per_step,
        "ns_per_day": ns_per_day,
    }


def _parse_nsys_top_kernels(stdout: str, limit: int = 20) -> List[Dict[str, Any]]:
    """Extract the top GPU kernel rows from nsys ``cuda_gpu_kern_sum`` output."""
    idx = stdout.find("cuda_gpu_kern_sum")
    if idx < 0:
        return []
    section = stdout[idx:]
    next_sec = section.find("\n[6/7]")
    if next_sec > 0:
        section = section[:next_sec]
    row_re = re.compile(
        r"^\s*(\d+(?:\.\d+)?)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+(?:\.\d+)?)\s+"
        r"[\d,]+(?:\.\d+)?\s+[\d,]+(?:\.\d+)?\s+[\d,]+(?:\.\d+)?\s+[\d,]+(?:\.\d+)?\s+(\S.*?)\s*$"
    )
    kernels: List[Dict[str, Any]] = []
    for line in section.splitlines():
        m = row_re.match(line)
        if not m:
            continue
        kernels.append(
            {
                "name": m.group(5),
                "time_pct": float(m.group(1)),
                "total_ns": int(m.group(2).replace(",", "")),
                "instances": int(m.group(3).replace(",", "")),
                "avg_ns": float(m.group(4).replace(",", "")),
            }
        )
        if len(kernels) >= limit:
            break
    return kernels


def _run_nsys_capture(
    script_path: Path,
    mode: str,
    platform_name: str,
    n_waters: int,
    steps: int,
    warmup_steps: int,
) -> Dict[str, Any]:
    """Run ``nsys profile --stats=true`` on a single mode and capture kernel/API summary."""
    nsys_bin = shutil.which("nsys")
    if nsys_bin is None:
        return {"available": False, "error": "nsys not found in PATH"}

    with tempfile.TemporaryDirectory(prefix="cph_nsys_") as tmpdir:
        out_prefix = str(Path(tmpdir) / f"prof_{mode}")
        cmd = [
            nsys_bin,
            "profile",
            "--force-overwrite=true",
            "--stats=true",
            "--trace=cuda,nvtx",
            "-o",
            out_prefix,
            sys.executable,
            str(script_path),
            "--platform",
            platform_name,
            "--n-waters",
            str(n_waters),
            "--steps",
            str(steps),
            "--warmup-steps",
            str(warmup_steps),
            "--single-mode",
            mode,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        kern_idx = proc.stdout.find("[5/7]")
        if kern_idx < 0:
            kern_idx = proc.stdout.find("cuda_gpu_kern_sum")
        stdout_tail = proc.stdout[kern_idx:] if kern_idx >= 0 else proc.stdout[-32000:]
        return {
            "available": True,
            "mode": mode,
            "returncode": proc.returncode,
            "top_kernels": _parse_nsys_top_kernels(proc.stdout, limit=20),
            "stdout_tail": stdout_tail,
            "stderr_tail": proc.stderr[-2000:],
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CUDA/GPU kernel ablation & Nsight profiling for ConstantPHForce.")
    parser.add_argument("--platform", type=str, default="auto", help="OpenMM platform (auto, CUDA, Metal, CPU).")
    parser.add_argument("--n-waters", type=int, nargs="+", default=[3000, 6000], help="Water box sizes to profile.")
    parser.add_argument("--max-sites", type=int, default=100, help="Total 7-atom solute slots in box (default 100).")
    parser.add_argument("--n-buffers", type=int, default=120, help="Collective BUF count (default 120).")
    parser.add_argument("--cutoff-nm", type=float, default=1.2, help="PME/LJ cutoff in nm (default 1.2).")
    parser.add_argument("--dt-ps", type=float, default=0.002, help="Timestep in ps (default 0.002).")
    parser.add_argument("--warmup-steps", type=int, default=200, help="Warmup steps before timing (default 200).")
    parser.add_argument("--steps", type=int, default=2000, help="Timed MD steps per mode (default 2000).")
    parser.add_argument("--single-mode", type=str, default=None, help="Run a single mode (used internally by --nsys).")
    parser.add_argument("--nsys", action="store_true", help="Run nsys profile --stats=true on fixed, 1-site, and 50-site modes.")
    parser.add_argument("--nsys-steps", type=int, default=500, help="Timed steps per nsys capture (default 500).")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path.")
    args = parser.parse_args(argv)

    platform = _select_platform(args.platform)
    platform_name = platform.getName()

    if args.single_mode is not None:
        res = _run_case(
            mode=args.single_mode,
            platform=platform,
            n_waters=args.n_waters[0],
            max_sites=args.max_sites,
            n_buffers=args.n_buffers,
            cutoff_nm=args.cutoff_nm,
            warmup_steps=args.warmup_steps,
            prod_steps=args.steps,
            dt_ps=args.dt_ps,
        )
        print(
            f"[single-mode] {res['mode']} ({res['n_atoms']} atoms): "
            f"{res['us_per_step']:.1f} us/step ({res['ns_per_day']:.1f} ns/day)",
            flush=True,
        )
        return 0

    modes = [
        "fixed_charge",
        "cph_calib_1site",
        "cph_calib_50sites",
        "cph_noconstraint_1site",
        "cph_full_1site",
        "cph_full_10sites",
        "cph_full_50sites",
        "cph_full_100sites",
    ]

    report: Dict[str, Any] = {
        "platform": platform_name,
        "dt_ps": args.dt_ps,
        "cutoff_nm": args.cutoff_nm,
        "warmup_steps": args.warmup_steps,
        "prod_steps": args.steps,
        "boxes": {},
    }

    print(f"=== ConstantPHForce GPU/CUDA Ablation Profiler (Platform: {platform_name}) ===", flush=True)
    for nw in args.n_waters:
        print(f"\n--- Box: {nw} waters ---", flush=True)
        print("| Mode | Atoms | Sites | us/step | ns/day | Delta vs Fixed (us) | Overhead |", flush=True)
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
        results: Dict[str, Dict[str, Any]] = {}
        fixed_us = None
        for m in modes:
            res = _run_case(
                mode=m,
                platform=platform,
                n_waters=nw,
                max_sites=args.max_sites,
                n_buffers=args.n_buffers,
                cutoff_nm=args.cutoff_nm,
                warmup_steps=args.warmup_steps,
                prod_steps=args.steps,
                dt_ps=args.dt_ps,
            )
            results[m] = res
            if m == "fixed_charge":
                fixed_us = res["us_per_step"]
            delta_us = res["us_per_step"] - fixed_us
            overhead_pct = (delta_us / fixed_us) * 100.0 if fixed_us > 0 else 0.0
            res["delta_us_per_step"] = delta_us
            res["overhead_pct"] = overhead_pct
            print(
                f"| {m:<22s} | {res['n_atoms']:6d} | {res['n_sites']:5d} | "
                f"{res['us_per_step']:7.1f} | {res['ns_per_day']:6.1f} | "
                f"{delta_us:+19.1f} | {overhead_pct:+7.1f}% |",
                flush=True,
            )

        phi_gather_1 = results["cph_calib_1site"]["us_per_step"] - fixed_us
        update_scatter_1 = results["cph_full_1site"]["us_per_step"] - results["cph_calib_1site"]["us_per_step"]
        cc_overhead_1 = results["cph_full_1site"]["us_per_step"] - results["cph_noconstraint_1site"]["us_per_step"]
        marginal_per_site = (results["cph_full_100sites"]["us_per_step"] - results["cph_full_1site"]["us_per_step"]) / max(
            1, results["cph_full_100sites"]["n_sites"] - 1
        )
        decomp = {
            "fixed_us_per_step": fixed_us,
            "phi_gather_1site_us": phi_gather_1,
            "lambda_update_and_scatter_1site_us": update_scatter_1,
            "charge_constraint_1site_us": cc_overhead_1,
            "marginal_per_site_us": marginal_per_site,
        }
        print(
            f"\nDecomposition ({nw} waters): "
            f"fixed={fixed_us:.1f} us | "
            f"phi_gather(1)={phi_gather_1:+.1f} us ({100.0*phi_gather_1/fixed_us:+.1f}%) | "
            f"postStep+scatter(1)={update_scatter_1:+.1f} us ({100.0*update_scatter_1/fixed_us:+.1f}%) | "
            f"charge_constraint(1)={cc_overhead_1:+.1f} us | "
            f"marginal/site={marginal_per_site:+.3f} us/site",
            flush=True,
        )
        report["boxes"][str(nw)] = {"results": results, "decomposition": decomp}

    if args.nsys:
        print("\n=== Nsight Systems (nsys) Kernel Breakdown ===", flush=True)
        nsys_results: Dict[str, Any] = {}
        nsys_waters = args.n_waters[0]
        for m in ("fixed_charge", "cph_calib_1site", "cph_full_1site", "cph_full_50sites"):
            print(f"Capturing nsys profile for {m} ({nsys_waters} waters, {args.nsys_steps} steps)...", flush=True)
            cap = _run_nsys_capture(
                script_path=Path(__file__).resolve(),
                mode=m,
                platform_name=platform_name,
                n_waters=nsys_waters,
                steps=args.nsys_steps,
                warmup_steps=min(args.warmup_steps, 100),
            )
            nsys_results[m] = cap
            if not cap.get("available"):
                print(f"  {cap.get('error')}", flush=True)
                break
            if cap["returncode"] != 0:
                print(f"  nsys failed (rc={cap['returncode']}): {cap['stderr_tail'][:300]}", flush=True)
            else:
                print(f"  nsys capture succeeded for {m}.", flush=True)
        report["nsys"] = nsys_results

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved CUDA profiling report to {args.json_out}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
