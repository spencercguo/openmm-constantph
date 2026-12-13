# OpenMM Scalable Constant-pH Molecular Dynamics (`omm_cph`) — Documentation

> **Resuming work?** Start with [../HANDOFF.md](../HANDOFF.md) for the complete self-contained onboarding brief, build/test commands, engineering invariants, and prioritized next workstreams.

Native core-fork implementation of **scalable constant-pH molecular dynamics ($\lambda$-dynamics)** from **Aho et al. (JCTC 2022)**, **Buslaev et al. (JCTC 2022)**, and **Jansen et al. (JCIM 2024, `phbuilder`)** inside **OpenMM 8.7.0**, paired with an end-to-end Python workflow package (`omm_cph`).

---

## Status Summary (Steps 1–8 Complete)

- **Test Suite** (`pixi run test`): **84/84 tests passing** across `Reference`, `CPU`, `OpenCL`, and `Metal`:
  - `tests/test_cphmd_core.py`: **54/54** passed (`Reference`, `CPU`, `OpenCL`, `Metal`)
  - `tests/test_end_to_end_workflow.py`: **16/16** passed (`Reference`, `CPU`, `OpenCL`, `Metal`)
  - `tests/test_workflow_units.py`: **14/14** passed
- **$O(1)$ Scaling Benchmarks** (`pixi run benchmark` / `scripts/benchmark_scaling.py`):
  - **Apple Silicon Metal** (`docs/benchmark_metal.json`, 9,720 atoms, 1,000 steps): `154.2 ns/day` fixed-charge MD vs. `135.8 ns/day` (`1` site, `+13.6%`) to `123.2 ns/day` (`100` sites, `+25.2%`), and `+1.8%` / `+6.9%` (`1` / `10` sites) on 18,090 atoms.
  - **Apple Silicon CPU** (`docs/benchmark_cpu.json`, 3,720 atoms, 200 steps): `59.6 ns/day` fixed-charge MD vs. `55.2 ns/day` (`1` site) to `52.3 ns/day` (`100` sites).
- **CUDA / HIP**: `CUDA` compiled on Google Colab and passed **64/67** on first run; both remaining precision/FD issues were fixed (`openmm` `24810a5`, `main` `49ef21f`) and are ready for final 67/67 verification + scaling benchmark via the Pixi-powered `scripts/colab_cuda_verify.sh`. `HIP` is code-complete and awaits AMD hardware testing.

---

## Documentation Index

| Document | Audience | Contents |
| :--- | :--- | :--- |
| [../README.md](../README.md) | Users & Contributors | Project overview, support matrix, quickstart installation, minimal example, and benchmark summary. |
| [00_USER_GUIDE.md](00_USER_GUIDE.md) | End Users | Installation (macOS Apple Silicon and Linux/CUDA), worked Python examples, feature support/limitations, and troubleshooting. |
| [../HANDOFF.md](../HANDOFF.md) | Fresh Agents & Maintainers | Self-contained handoff brief: dual-repo layout, build/test commands, 9 critical invariants, and next workstreams. |
| [PROGRESS.md](PROGRESS.md) | Developers & Orchestrators | Milestone tracker (Steps 1–8), commit SHAs, verified test counts, and measured $O(1)$ scaling tables. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | C++ Core Developers | Public C++ API (`ConstantPHForce.h`), mathematical summary, and added/modified OpenMM core files. |
| [01_THEORY_AND_GROMACS_EQUATIONS.md](01_THEORY_AND_GROMACS_EQUATIONS.md) | Physicists & Core Devs | Complete mathematical derivation, PME potential $\phi_i$ decomposition, `initLambdaDwp` solver, multisite polynomials, constraints, and GROMACS audit fixes. |
| [02_OPENMM_ARCHITECTURE.md](02_OPENMM_ARCHITECTURE.md) | C++ & GPU Engineers | MD step lifecycle, Barostat/Minimizer/`forceGroups`, `Reference`/`CPU`/`Common` GPU kernels (`cph_df`, `pme.cc`, `useCpuPme`), SWIG, and 1-4 pruning prevention. |
| [03_IMPLEMENTATION_ROADMAP.md](03_IMPLEMENTATION_ROADMAP.md) | Maintainers & Agents | Completed Step 1–8 engineering breakdown, CMake/Ninja build & pytest gates, commit SHAs, and next workstreams. |
| [04_PYTHON_WORKFLOW_GUIDE.md](04_PYTHON_WORKFLOW_GUIDE.md) | Computational Chemists | Practical `omm_cph` guide: `ConstantPHBuilder`, `BufferSpec` LJ constants, 1D/multisite TI + IBR calibration, `ConstantPHSimulation`, and $\text{p}K_a$ analysis. |
| [05_GPU_AND_COLAB_TESTING.md](05_GPU_AND_COLAB_TESTING.md) | Platform & CI Engineers | macOS testing (`Reference`/`CPU`/`OpenCL`/`Metal`), fork workflow, Colab CUDA verification (`scripts/colab_cuda_verify.sh`), and `scripts/benchmark_scaling.py` results. |
