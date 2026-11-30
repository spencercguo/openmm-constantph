# 03 — Implementation Roadmap (Steps 1–8) & Handoff Guide

This document breaks down the end-to-end engineering plan for OpenMM scalable constant-pH MD across Steps 1 through 8, including exact CMake/Ninja build commands, pytest verification gates, git conventions, and instructions for resuming work seamlessly from `PROGRESS.md` and `git status`.

---

## Build & Python Install Commands (macOS / Local Dev)

All builds run inside `/Users/Spencer/Documents/scratch/omm_cph/openmm/build/` using Ninja and the self-contained `.venv` Python 3.13 environment.

### Initial CMake Configure
```bash
cmake -S /Users/Spencer/Documents/scratch/omm_cph/openmm \
      -B /Users/Spencer/Documents/scratch/omm_cph/openmm/build \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/Users/Spencer/Documents/scratch/omm_cph/openmm/install \
      -DPYTHON_EXECUTABLE=/Users/Spencer/Documents/scratch/omm_cph/.venv/bin/python \
      -DSWIG_EXECUTABLE=/Users/Spencer/Documents/scratch/omm_cph/.venv/bin/swig \
      -DOPENMM_BUILD_CPU_LIB=ON \
      -DOPENMM_BUILD_OPENCL_LIB=ON \
      -DOPENMM_BUILD_METAL_LIB=ON \
      -DOPENMM_BUILD_PME_PLUGIN=ON \
      -DOPENMM_BUILD_PYTHON_WRAPPERS=ON
```

### Incremental Build, C++ Install, and Python SWIG Install
Whenever C++ headers, sources, or `swigInputConfig.py` change:
```bash
cmake --build /Users/Spencer/Documents/scratch/omm_cph/openmm/build --target install
cmake --build /Users/Spencer/Documents/scratch/omm_cph/openmm/build --target PythonInstall
```
*(Wait: if `ConstantPHForce.h` or `swigInputConfig.py` changes, `PythonInstall` regenerates SWIG wrappers via `swig` + `doxygen`, compiles `_openmm.*.so`, and installs `openmm` into `/Users/Spencer/Documents/scratch/omm_cph/.venv/`.)*

### Running Core & End-to-End Verification Tests
```bash
# Run across all local Apple Silicon platforms (run outside macOS sandbox for OpenCL/Metal)
OMM_CPH_PLATFORMS=Reference,CPU,OpenCL,Metal \
  /Users/Spencer/Documents/scratch/omm_cph/.venv/bin/pytest \
  /Users/Spencer/Documents/scratch/omm_cph/tests/ -v
```

---

## Step-by-Step Engineering Breakdown (Steps 1–8 Complete)

### [x] Step 1 — Dev Environment & OpenMM 8.7.0 Baseline Fork
- **Objective**: Establish reproducible workspace, build baseline OpenMM 8.7.0 with Python 3.13 SWIG wrappers, and preserve read-only `gromacs-constantph` reference.
- **Artifacts**:
  - `/Users/Spencer/Documents/scratch/omm_cph/openmm/` (branch `cphmd-aho2022`)
  - `/Users/Spencer/Documents/scratch/omm_cph/reference/gromacs-constantph/`
  - `/Users/Spencer/Documents/scratch/omm_cph/.venv/` (`swig`, `cython`, `numpy`, `scipy`, `pytest`, `setuptools`, `wheel`)
  - `/Users/Spencer/Documents/scratch/omm_cph/openmm/build/` & `install/`
- **Verified**: `openmm 8.7.0` with `['Reference', 'CPU', 'OpenCL', 'Metal']` (`5788d48`).

### [x] Step 2 — Design OpenMM CpHMD C++ Architecture
- **Objective**: Audit `gromacs-constantph` (`constant_ph.cpp`, `nbnxm`, `pme_gather.cu`, `pairs.cpp`) and OpenMM `NonbondedForce`/`PME` pipelines; lock in C++ API and multi-platform design.
- **Artifacts**: `docs/PROGRESS.md`, `docs/ARCHITECTURE.md`, `docs/01`–`05` (`5788d48`, `db34cf4`).

### [x] Step 3 — Core C++ API, Math Engine, Serialization, SWIG, & Reference Platform (`openmm` commit `89e5dfd`)
- **Objective**: Implement `ConstantPHForce`, `ConstantPHForceImpl`, `ConstantPHMath`, `ConstantPHForceProxy`, SWIG unit mappings, integrator `postStepUpdate()` hooks, and `Reference` platform electrostatic potential accumulation + dynamic 1-4 exception support.
- **Files Added/Modified (`89e5dfd`)**:
  - Core API: `openmmapi/include/openmm/ConstantPHForce.h`, `internal/ConstantPHForceImpl.h`, `internal/ConstantPHMath.h`, `src/ConstantPHForce.cpp`, `src/ConstantPHForceImpl.cpp`, `src/ConstantPHMath.cpp`, `include/OpenMM.h`
  - Lifecycle: `internal/ForceImpl.h`, `internal/ContextImpl.h`, `src/ContextImpl.cpp`, `src/{Brownian,Custom,LangevinMiddle,NoseHoover,Verlet}Integrator.cpp`
  - Kernel ABI: `olla/include/openmm/kernels.h`
  - Serialization: `serialization/include/openmm/serialization/ConstantPHForceProxy.h`, `serialization/src/ConstantPHForceProxy.cpp`, `serialization/src/SerializationProxyRegistration.cpp`
  - Python SWIG: `wrappers/python/src/swig_doxygen/{swigInputConfig.py, swigInputBuilder.py}`
  - Reference Platform: `platforms/reference/include/{ReferencePlatform.h, ReferenceKernels.h, ReferenceLJCoulombIxn.h, ReferencePME.h}`, `platforms/reference/src/{ReferencePlatform.cpp, ReferenceKernelFactory.cpp, ReferenceKernels.cpp}`, `platforms/reference/src/SimTKReference/{ReferenceLJCoulombIxn.cpp, ReferencePME.cpp}`

### [x] Step 4 — Verify Reference Physics & Finite-Difference Gradients (outer commit `07f711f`)
- **Verified Gate (`tests/test_cphmd_core.py`)**: **15/15 passed** on `Reference` (`dwp` GROMACS parity, 1D & 3-state multisite FD, electrostatic FD across `NoCutoff`/`CutoffPeriodic`/`PME` $\times$ `nb_first={True,False}`, $q_i=0$ crossover, dummy-H 1-4, multisite + buffer charge neutrality, calibration freeze, NVE + Bussi thermostat, XML roundtrip, `updateParametersInContext`).

### [x] Step 5 — CPU Platform Kernels (`openmm` commit `3e35bda`)
- **Objective**: Implement `CpuCalcConstantPHForceKernel` and zero-overhead templated $\phi_i$ accumulation in `CpuNonbondedForceFvec` + `plugins/cpupme` (`includeChargeDerivatives`), plus dynamic 1-4 non-pruning.
- **Files (`3e35bda`)**:
  - `platforms/cpu/include/{CpuKernels.h, CpuNonbondedForce.h, CpuNonbondedForceFvec.h}`
  - `platforms/cpu/src/{CpuKernelFactory.cpp, CpuKernels.cpp, CpuNonbondedForce.cpp}`
  - `plugins/cpupme/src/CpuPmeKernels.cpp`

### [x] Step 6 — Common GPU Kernels (`OpenCL`, `Metal`, `CUDA`, `HIP`) (`openmm` commit `3e35bda`)
- **Objective**: Implement unified GPU support in `platforms/common/` with single-pass direct Coulomb + $\phi_i$, single-pass PME B-spline gather (including $q_i = 0$), and zero-PCIe-sync GPU $\lambda$-dynamics kernels (`constantPH.cc` using portable double-float `cph_df`).
- **Files (`3e35bda`)**:
  - `platforms/common/include/openmm/common/{ComputeContext.h, CommonCalcNonbondedForce.h, CommonCalcConstantPHForce.h}`
  - `platforms/common/src/{ComputeContext.cpp, CommonCalcNonbondedForce.cpp, CommonCalcConstantPHForce.cpp}`
  - `platforms/common/src/kernels/{constantPH.cc, coulombLennardJones.cc, ewald.cc, nonbondedParameters.cc, pme.cc, pmeExclusions.cc}`
  - `platforms/{cuda,opencl,hip,metal}/src/{*Platform.cpp, *KernelFactory.cpp, *Kernels.cpp, *NonbondedUtilities.cpp}`
  - `platforms/{cuda,opencl,hip,metal}/src/kernels/nonbonded.{cu,cl,hip,metal}` (+ `nonbonded_cpu.cl`)
- **Verified**: `OMM_CPH_PLATFORMS=Reference,CPU,OpenCL,Metal pytest tests/test_cphmd_core.py -v` passes **54/54** (`29e5abd`, `6268a1a`). `CUDA`/`HIP` await hardware build/test via `scripts/colab_cuda_verify.sh`.

### [x] Step 7 — End-to-End Python Workflow Package (`omm_cph`) (outer commits `648f15d`, `6268a1a`)
- **Implemented Modules**:
  - `omm_cph/parameters.py`: CHARMM36m titratable residue templates (`ASP`, `GLU`, `HIS` 3-state, `LYS`, `TYR`, `CYS`), Buslaev `BUF` LJ & mass parameters (`BufferSpec`), JSON `load_parameter_library` / `save_parameter_library`.
  - `omm_cph/builder.py`: `ConstantPHBuilder` (residue registration, 1-4 exception discovery, `BUF` insertion/repurposing, `CustomNonbondedForce` exclusion sync, Buslaev carboxyl dihedral barrier lowering, charge-neutral `ConstantPHForce` assembly).
  - `omm_cph/calibration.py`: 1D TI (`run_ti_calibration_1d`, `fit_1d_calibration_polynomial`), conservative multisite polynomial fitting (`fit_multisite_calibration_polynomial`), and iterative inverse-Boltzmann refinement (`inverse_boltzmann_refinement_1d`).
  - `omm_cph/simulation.py`: `ConstantPHSimulation` & `LambdaReporter` (CSV/NPZ reporting, equilibration, production, pH titration series, ZIP checkpointing).
  - `omm_cph/analysis.py`: protonation fractions (`compute_protonation_fraction`), multisite populations (`compute_multisite_populations`), and Henderson–Hasselbalch / Hill $\text{p}K_a$ fitting (`fit_titration_curve`).
- **Verified**: **14/14** unit tests (`tests/test_workflow_units.py`) + **16/16** end-to-end explicit-solvent workflow tests (`tests/test_end_to_end_workflow.py` across `Reference`, `CPU`, `OpenCL`, `Metal`).

### [x] Step 8 — End-to-End Validation & $\mathcal{O}(1)$ Scaling Benchmarks (outer commits `09d69ab`, `6268a1a`)
- **Verified**: **84/84 tests passing** across `Reference`, `CPU`, `OpenCL`, and `Metal`; $O(1)$ scaling measured from `1` to `100` sites on `Metal` (`docs/benchmark_metal.json`, 9,720 atoms, `135.8–123.2 ns/day`, `+13.2–25.2%` overhead; and `+1.8–6.9%` for `1–10` sites on 18,090 atoms) and `CPU` (`docs/benchmark_cpu.json`, 3,720 atoms, `55.2–52.3 ns/day`); `scripts/colab_cuda_verify.sh` prepared for CUDA validation.

---

## Prioritized Next Workstreams

See [../HANDOFF.md](../HANDOFF.md#5-prioritized-next-workstreams) for exact commands:
1. **CUDA Verification**: Push `main` (and verify `origin/cphmd-aho2022`), then run `scripts/colab_cuda_verify.sh` on Google Colab / GCP.
2. **GPU Overhead Optimization (Completed in `openmm` `04556c7`)**: Guarded `phiBuffer` computation and `ATOMIC_ADD` with `isTitratable` / `tileHasTitratable` across direct-space, PME, Ewald, exclusions, and 1-4 kernels, registered `electrostaticPotential` with `addAutoclearBuffer`, and switched to incremental titratable-only charge/exclusion/Ewald energy updates.
3. **Production CHARMM36m + TIP3P Calibration**: Run model-compound TI + IBR for `ASP`, `GLU`, 3-state `HIS`, `LYS`, `TYR`, `CYS`, and `BUF` and save calibrated JSON parameters.
4. **Full Protein $\text{p}K_a$ Benchmark**: Validate Cardiotoxin V / HEWL / BBL against experimental $\text{p}K_a$s.
5. **Optional Extensions**: pH-REMD driver, Amber parameter library, C/Fortran wrapper compatibility.

---

## Git Commit Conventions & Orchestrator Handoff Checklist

### Git Conventions
- **Outer repo** (`/Users/Spencer/Documents/scratch/omm_cph`): tracks `docs/`, `tests/`, `omm_cph/`, scripts, and `.gitignore` (never commits `openmm/build/`, `openmm/install/`, or `.venv/`).
- **OpenMM fork** (`/Users/Spencer/Documents/scratch/omm_cph/openmm`): branch `cphmd-aho2022`, `origin` $\to$ personal GitHub fork, `upstream` $\to$ `openmm/openmm.git` (`no_push`).
- Commit per completed milestone with clear prefixes:
  - `feat(cphmd): ...` for C++ API / platform kernels / `omm_cph` modules
  - `fix(cphmd): ...` for physics / precision / compiler fixes
  - `test(cphmd): ...` for verification tests
  - `docs: ...` for documentation updates

### Orchestrator Handoff Checklist
When a fresh agent or developer resumes work on this project:
1. **Read current state**:
   - Read `/Users/Spencer/Documents/scratch/omm_cph/docs/PROGRESS.md` to see which steps are `[x]`, `[~]`, or `[ ]`.
   - Check git status in both repos:
     ```bash
     git -C /Users/Spencer/Documents/scratch/omm_cph status
     git -C /Users/Spencer/Documents/scratch/omm_cph/openmm status
     git -C /Users/Spencer/Documents/scratch/omm_cph/openmm log -n 5 --oneline
     ```
2. **Verify active build**:
   - Confirm `openmm/build/` has `build.ninja` and `.venv/bin/python` imports the locally installed `openmm` (`python -c "import openmm; print(openmm.__file__)"`).
3. **Run the current verification gate** before making new edits:
   ```bash
   OMM_CPH_PLATFORMS=Reference \
     /Users/Spencer/Documents/scratch/omm_cph/.venv/bin/pytest \
     /Users/Spencer/Documents/scratch/omm_cph/tests/test_cphmd_core.py -v
   ```
   (Expand `OMM_CPH_PLATFORMS` to include `CPU`, `OpenCL`, `Metal` as Steps 5–6 complete.)
4. **Update `PROGRESS.md`** as each step or sub-task finishes, and commit clean logical milestones.
