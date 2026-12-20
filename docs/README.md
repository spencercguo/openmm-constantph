# OpenMM Scalable Constant-pH Molecular Dynamics (`omm_cph`) — Documentation

> **Resuming work?** Start with [../HANDOFF.md](../HANDOFF.md) for the complete self-contained onboarding brief, build/test commands, engineering invariants, and prioritized next workstreams.

Native core-fork implementation of **scalable constant-pH molecular dynamics ($\lambda$-dynamics)** from **Aho et al. (JCTC 2022)**, **Buslaev et al. (JCTC 2022)**, and **Jansen et al. (JCIM 2024, `phbuilder`)** inside **OpenMM 8.7.0**, paired with an end-to-end Python workflow package (`omm_cph`).

---

## Status Summary (Steps 1–8 Complete)

- **Test Suite** (`pixi run test`):
  - **Apple Silicon macOS (`Reference`, `CPU`, `OpenCL`, `Metal`)**: **95/95 tests passing** (`54` core + `20` end-to-end + `21` unit tests)
  - **Google Colab NVIDIA GPU (`Reference`, `CPU`, `CUDA`)**: **all CUDA tests passing** (initial 67/67 run; Opt 3 CUDA verification passed full suite on Colab; Opt 4 CUDA profile completed alongside [cuda_profile_report_opt4.json](cuda_profile_report_opt4.json))
- **CHARMM36m Calibration & Protein Benchmark**:
  - Multi-ns CUDA calibration ([calibration_charmm36m_report.json](calibration_charmm36m_report.json)): `ASP` `3.58` vs `3.65`, `LYS` `10.51` vs `10.40`, 3-state `HIS` `6.60` vs `6.38` (`65.7%` `HSE`), `GLU` `3.96` vs `4.25`, `CYS` `9.11` vs `8.55`, `TYR` TI RMSD `0.73 kJ/mol`.
  - Cardiotoxin V (`1CVO`) 6-replica pH-REMD ([pka_report_cardiotoxinv.json](pka_report_cardiotoxinv.json)): **`RMSE = 0.52`**, **`MAE = 0.51`** pH units.
- **$O(1)$ Scaling Benchmarks** (`pixi run profile-cuda` / `pixi run benchmark`):
  - **NVIDIA CUDA Opt 4** ([cuda_profile_report_opt4.json](cuda_profile_report_opt4.json), `openmm` `5278ce7`, 2,000 steps + 120 `BUF`): 3,000 waters (9,820 atoms) `776.0 ns/day` fixed vs. `692.6 ns/day` (`1` site, **`+12.0%`**), `681.5 ns/day` (`50` sites, **`+13.9%`**), to `628.0 ns/day` (`100` sites, **`+23.6%`**) — **`-75%` to `-78%` delta vs. baseline** ([cuda_profile_report.json](cuda_profile_report.json)); 6,000 waters (18,820 atoms) `634.3 ns/day` fixed vs. `574.6 ns/day` (`1` site, **`+10.4%`**), `552.1 ns/day` (`50` sites, **`+14.9%`**), to `520.0 ns/day` (`100` sites, **`+22.0%`**). Single-digit **`+7.1%`–`+8.7%`** overhead in calibration and no-constraint modes. *(Previous Opt 3 profile archived in [cuda_profile_report_opt3.json](cuda_profile_report_opt3.json).)*
  - **Apple Silicon Metal** ([benchmark_metal.json](benchmark_metal.json), 9,720 atoms, 1,000 steps): `154.2 ns/day` fixed-charge MD vs. `135.8 ns/day` (`1` site, `+13.6%`) to `123.2 ns/day` (`100` sites, `+25.2%`), and `+1.8%` / `+6.9%` (`1` / `10` sites) on 18,090 atoms. *(Post-Opt-4 Metal 3k-water ablation: `cph_full_1site` `+10.7%` vs `+12.7%` Opt 3.)*
  - **Apple Silicon CPU** ([benchmark_cpu.json](benchmark_cpu.json), 3,720 atoms, 200 steps): `59.6 ns/day` fixed-charge MD vs. `55.2 ns/day` (`1` site) to `52.3 ns/day` (`100` sites).
- **HIP**: Implemented symmetrically in `platforms/{common,hip}` and awaits AMD GPU hardware testing.

---

## Documentation Index

| Document | Audience | Contents |
| :--- | :--- | :--- |
| [../README.md](../README.md) | Users & Contributors | Project overview, support matrix, quickstart installation, minimal example, and benchmark summary. |
| [00_USER_GUIDE.md](00_USER_GUIDE.md) | End Users | Installation (macOS Apple Silicon and Linux/CUDA), worked Python examples, feature support/limitations, and troubleshooting. |
| [../HANDOFF.md](../HANDOFF.md) | Fresh Agents & Maintainers | Self-contained handoff brief: dual-repo layout, build/test commands, 10 critical invariants, and next workstreams. |
| [PROGRESS.md](PROGRESS.md) | Developers & Orchestrators | Milestone tracker (Steps 1–8), commit SHAs, verified test counts, and measured $O(1)$ scaling tables. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | C++ Core Developers | Public C++ API (`ConstantPHForce.h`), mathematical summary, and added/modified OpenMM core files. |
| [01_THEORY_AND_GROMACS_EQUATIONS.md](01_THEORY_AND_GROMACS_EQUATIONS.md) | Physicists & Core Devs | Complete mathematical derivation, PME potential $\phi_i$ decomposition, `initLambdaDwp` solver, multisite polynomials, constraints, and GROMACS audit fixes. |
| [02_OPENMM_ARCHITECTURE.md](02_OPENMM_ARCHITECTURE.md) | C++ & GPU Engineers | MD step lifecycle, Barostat/Minimizer/`forceGroups`, `Reference`/`CPU`/`Common` GPU kernels (`cph_df`, `pme.cc`, `useCpuPme`), SWIG, and 1-4 pruning prevention. |
| [03_IMPLEMENTATION_ROADMAP.md](03_IMPLEMENTATION_ROADMAP.md) | Maintainers & Agents | Completed Step 1–8 engineering breakdown, CMake/Ninja build & pytest gates, commit SHAs, and next workstreams. |
| [04_PYTHON_WORKFLOW_GUIDE.md](04_PYTHON_WORKFLOW_GUIDE.md) | Computational Chemists | Practical `omm_cph` guide: `ConstantPHBuilder`, `BufferSpec` LJ constants, 1D/multisite TI + IBR calibration, `ConstantPHSimulation`, and $\text{p}K_a$ analysis. |
| [05_GPU_AND_COLAB_TESTING.md](05_GPU_AND_COLAB_TESTING.md) | Platform & CI Engineers | macOS testing (`Reference`/`CPU`/`OpenCL`/`Metal`), fork workflow, Colab CUDA verification (`scripts/colab_cuda_verify.sh`), and `scripts/benchmark_scaling.py` results. |
| [06_CUDA_OPTIMIZATION_PLAN.md](06_CUDA_OPTIMIZATION_PLAN.md) | GPU Performance Engineers & Agents | Workstream 5 tracker: `nsys`/ablation reports (`cuda_profile_report*.json`), completed Optimizations 1–4 (`d736ff7`, `ae13b7a`, `e58abd5`, `0950088`, `5278ce7`), `upstream/master` sync (`fa13852`), verified Opt 4 profile ([cuda_profile_report_opt4.json](cuda_profile_report_opt4.json)), and `NVIDIA/cuPotential` study. |
| [07_PARAMETERIZING_NEW_COMPOUNDS.md](07_PARAMETERIZING_NEW_COMPOUNDS.md) | Computational Chemists & Developers | End-to-end guide for parameterizing new titratable residues, small-molecule ligands, and force fields (including Amber ff14SB + TIP3P calibration via `scripts/calibrate_compound.py`). |
