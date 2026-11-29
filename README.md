# OpenMM Scalable Constant-pH Molecular Dynamics (`omm_cph`)

Native core-fork implementation of **scalable constant-pH molecular dynamics ($\lambda$-dynamics)** from **Aho et al. (JCTC 2022)**, **Buslaev et al. (JCTC 2022)**, and **Jansen et al. (JCIM 2024, `phbuilder`)** inside **OpenMM 8.7.0**, paired with an end-to-end Python workflow package (`omm_cph`).

---

## Project Overview

This repository integrates continuous extended-Lagrangian $\lambda$-dynamics directly into OpenMM's nonbonded and PME pipelines so that:

- **$\mathcal{O}(1)$ scaling in titratable sites**: electrostatic potentials $\phi_i = \partial V_{\text{elec}} / \partial q_i$ are accumulated inside the existing LJ + Coulomb direct-space pass and PME reciprocal B-spline gather pass, with zero extra nonbonded passes and zero per-step host–device PCIe synchronization on GPU.
- **Zero overhead for standard MD**: all potential-accumulation hooks in CPU SIMD (`CpuNonbondedForceFvec`) and Common GPU (`coulombLennardJones.cc`, `pme.cc`, `pmeExclusions.cc`) are compile-time / template guarded when no `ConstantPHForce` is present in the `System`.
- **Cross-platform parity**: supports **Reference**, **CPU** (with `cpupme`), and **Common GPU** (**OpenCL**, **Apple Silicon Metal**, **CUDA**, and **HIP**).
- **Drop-in OpenMM compatibility**: works natively with all standard integrators (`VerletIntegrator`, `LangevinMiddleIntegrator`, `BrownianIntegrator`, `NoseHooverIntegrator`, `CustomIntegrator`, etc.), `MonteCarloBarostat`, `LocalEnergyMinimizer`, `forceGroups`, and `XmlSerializer`.
- **Full end-to-end workflow (`omm_cph`)**: residue setup (`ConstantPHBuilder`), `BUF` proton-buffer neutralization, 1D & multisite TI calibration + iterative inverse-Boltzmann refinement, CpHMD production simulations with `LambdaReporter`, and Hill / Henderson–Hasselbalch $\text{p}K_a$ analysis.

---

## Architecture Summary

```
User / Python (omm_cph + openmm)
   │
   ▼
ConstantPHForce  (openmmapi)
   │  • Group types, sites, buffers (multiplier M), scaled 1-4 exceptions
   │  • ConstantPHMath: DWP solver, 1D/multisite V^MM, V^pH, leap-frog, Bussi V-rescale, Gram constraints
   ▼
ContextImpl MD Step Lifecycle
   ├── 1. updateContextState()       ──► MonteCarloBarostat, etc.
   ├── 2. calcForcesAndEnergy()      ──► NonbondedForce (direct + PME + exclusions + 1-4) accumulates φ_i
   │                                     ConstantPHForce::execute() reduces dV_elec/dλ + V^MM + V^pH + V^dwp
   ├── 3. Integrator::stepKernel()   ──► Advances Cartesian positions & velocities
   └── 4. postStepUpdate()           ──► Advances λ & v_λ, applies constraints, scatters q(λ) & s14*q_i*q_j
```

---

## Documentation Index

| Document | Audience | Contents |
| :--- | :--- | :--- |
| [PROGRESS.md](PROGRESS.md) | Developers & Orchestrators | Live milestone tracker (Steps 1–8), locked-in architectural decisions, workspace layout, and key audited GROMACS equations. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | C++ Core Developers | Concise C++ API specification, mathematical summary, and complete list of added/modified OpenMM core files. |
| [01_THEORY_AND_GROMACS_EQUATIONS.md](01_THEORY_AND_GROMACS_EQUATIONS.md) | Physicists & Core Devs | Complete step-by-step mathematical derivation, PME potential $\phi_i$ decomposition, `init_lambda_dwp` solver, multisite polynomials, constraints, and exact GROMACS bug fixes. |
| [02_OPENMM_ARCHITECTURE.md](02_OPENMM_ARCHITECTURE.md) | C++ & GPU Engineers | MD step lifecycle, Barostat/Minimizer/`getState()`/`forceGroups` interaction, Reference/CPU/Common GPU kernel architecture, atom reordering, and 1-4 pruning prevention. |
| [03_IMPLEMENTATION_ROADMAP.md](03_IMPLEMENTATION_ROADMAP.md) | Maintainers & Agents | Step-by-step breakdown of Steps 1–8: build commands (CMake/Ninja), pytest verification gates, git workflow, and orchestrator handoff checklist. |
| [04_PYTHON_WORKFLOW_GUIDE.md](04_PYTHON_WORKFLOW_GUIDE.md) | Computational Chemists | Practical guide to `omm_cph`: topology preparation (`ConstantPHBuilder`), TI + inverse-Boltzmann calibration, CpHMD production runs, and $\text{p}K_a$ analysis. |
| [05_GPU_AND_COLAB_TESTING.md](05_GPU_AND_COLAB_TESTING.md) | Platform & CI Engineers | Testing locally on macOS (`Reference`, `CPU`, `OpenCL`, `Metal`), personal GitHub fork management (`spencercguo/openmm`), and CUDA verification + scaling benchmarks on Google Colab / GCP. |

---

## Workspace Layout

- `/Users/Spencer/Documents/scratch/omm_cph/openmm/` — OpenMM 8.7.0 core fork (`build/` and `install/` live here; branch `cphmd-aho2022`).
- `/Users/Spencer/Documents/scratch/omm_cph/reference/gromacs-constantph/` — Read-only reference clone of `gromacs-constantph`.
- `/Users/Spencer/Documents/scratch/omm_cph/.venv/` — Python 3.13 virtual environment (`swig`, `cython`, `numpy`, `scipy`, `pytest`, `setuptools`, `wheel`).
- `/Users/Spencer/Documents/scratch/omm_cph/tests/` — Core verification test suite (`test_cphmd_core.py`).
- `/Users/Spencer/Documents/scratch/omm_cph/omm_cph/` — End-to-end Python workflow package (Step 7).
- `/Users/Spencer/Documents/scratch/omm_cph/docs/` — Design specs, mathematical reference, and user/developer guides.
