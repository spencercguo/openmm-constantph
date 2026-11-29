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

### Running Core Verification Tests
```bash
OMM_CPH_PLATFORMS=Reference \
  /Users/Spencer/Documents/scratch/omm_cph/.venv/bin/pytest \
  /Users/Spencer/Documents/scratch/omm_cph/tests/test_cphmd_core.py -v
```

---

## Step-by-Step Engineering Breakdown

### Step 1 — Dev Environment & OpenMM 8.7.0 Baseline Fork
- **Objective**: Establish reproducible workspace, build baseline OpenMM 8.7.0 with Python 3.13 SWIG wrappers, and preserve read-only `gromacs-constantph` reference.
- **Artifacts**:
  - `/Users/Spencer/Documents/scratch/omm_cph/openmm/` (branch `cphmd-aho2022`)
  - `/Users/Spencer/Documents/scratch/omm_cph/reference/gromacs-constantph/`
  - `/Users/Spencer/Documents/scratch/omm_cph/.venv/` (`swig`, `cython`, `numpy`, `scipy`, `pytest`, `setuptools`, `wheel`)
  - `/Users/Spencer/Documents/scratch/omm_cph/openmm/build/` & `install/`
- **Gate**: `python -c "import openmm; print(openmm.__version__, [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())])"` prints `8.7.0` with `Reference`, `CPU`, `OpenCL`, `Metal`.

### Step 2 — Design OpenMM CpHMD C++ Architecture
- **Objective**: Audit `gromacs-constantph` (`constant_ph.cpp`, `nbnxm`, `pme_gather.cu`, `pairs.cpp`) and OpenMM `NonbondedForce`/`PME` pipelines; lock in C++ API and multi-platform design.
- **Artifacts**:
  - `docs/PROGRESS.md`
  - `docs/ARCHITECTURE.md`
- **Gate**: Complete sign/unit/edge-case audit documented before platform kernel implementation.

### Step 3 — Core C++ API, Math Engine, Serialization, SWIG, & Reference Platform
- **Objective**: Implement `ConstantPHForce`, `ConstantPHForceImpl`, `ConstantPHMath`, `ConstantPHForceProxy`, SWIG unit mappings, integrator `postStepUpdate()` hooks, and `Reference` platform electrostatic potential accumulation + dynamic 1-4 exception support.
- **Files Added/Modified**:
  - Core API: `openmmapi/include/openmm/ConstantPHForce.h`, `internal/ConstantPHForceImpl.h`, `internal/ConstantPHMath.h`, `src/ConstantPHForce.cpp`, `src/ConstantPHForceImpl.cpp`, `src/ConstantPHMath.cpp`, `include/OpenMM.h`
  - Lifecycle: `internal/ForceImpl.h`, `internal/ContextImpl.h`, `src/ContextImpl.cpp`, `src/{Verlet,Langevin,LangevinMiddle,Brownian,NoseHoover,Custom,MTS}Integrator.cpp`
  - Kernel ABI: `olla/include/openmm/kernels.h`
  - Serialization: `serialization/include/openmm/serialization/ConstantPHForceProxy.h`, `serialization/src/ConstantPHForceProxy.cpp`, `serialization/src/SerializationProxyRegistration.cpp`
  - Python SWIG: `wrappers/python/src/swig_doxygen/swigInputConfig.py`
  - Reference Platform: `platforms/reference/include/ReferencePlatform.h`, `ReferenceKernels.h`, `SimTKReference/ReferenceLJCoulombIxn.{h,cpp}`, `SimTKReference/ReferencePME.{h,cpp}`, `src/ReferencePlatform.cpp`, `ReferenceKernelFactory.cpp`, `ReferenceKernels.cpp`
- **Gate**: Clean `install` + `PythonInstall` build; `ConstantPHForce` importable in Python with proper `openmm.unit` conversions.

### Step 4 — Verify Reference Physics & Finite-Difference Gradients
- **Objective**: Verify every mathematical component and dynamic invariant on `Reference`.
- **Verification Gate (`tests/test_cphmd_core.py`)**:
  1. `test_dwp_parameters_match_gromacs`: exact match with GROMACS `barrier=0` and `barrier=5` parameters.
  2. `test_lambda_potential_finite_differences_1d`: central FD of $V^{\text{MM}}, V^{\text{pH}}, V^{\text{dwp}}$.
  3. `test_lambda_potential_finite_differences_multisite_3state`: directional & unconstrained FD for 3-state 2D polynomial.
  4. `test_electrostatic_dvdl_finite_differences_methods`: central FD across `NoCutoff`, `CutoffPeriodic`, `PME` $\times$ `nb_first={True,False}`, including $q_i=0$ crossover, dummy H ($q=0,\epsilon=0$) 1-4 exception, and 1-2/1-3 exclusions.
  5. `test_multisite_and_buffer_charge_neutrality`: constrained manifold FD + 50 MD steps verifying $\sum\lambda_k = 1$, $Q_{\text{tot}} = 0$, identical buffer charges, and bounds $(-0.15, 1.15)$ under `VerletIntegrator` and `LangevinMiddleIntegrator`.
  6. `test_calibration_mode_freezes_lambda`: `calibrationMode=True` freezes $\lambda$ and sets `dvdl == dvdlElec`.
  7. `test_thermostat_and_nve_energy_conservation`: $\tau=0$ NVE extended-Lagrangian energy conservation + $\tau>0$ Bussi heating.
  8. `test_xml_serialization_roundtrip` & `test_update_parameters_in_context_ph_switch`.
- **Command**: `OMM_CPH_PLATFORMS=Reference pytest tests/test_cphmd_core.py -v`

### Step 5 — CPU Platform Kernels
- **Objective**: Implement `CpuCalcConstantPHForceKernel` and zero-overhead templated $\phi_i$ accumulation in `CpuNonbondedForceFvec` + `plugins/cpupme` (`includeChargeDerivatives`), plus dynamic 1-4 non-pruning.
- **Files**:
  - `platforms/cpu/include/{CpuPlatform.h, CpuKernels.h, CpuNonbondedForce.h, CpuNonbondedForceFvec.h}`
  - `platforms/cpu/src/{CpuPlatform.cpp, CpuKernelFactory.cpp, CpuKernels.cpp, CpuNonbondedForce.cpp}`
- **Gate**:
  - `OMM_CPH_PLATFORMS=Reference,CPU pytest tests/test_cphmd_core.py -v` passes.
  - Existing OpenMM CTest `TestCpuNonbondedForce` passes with zero performance regression when `ConstantPHForce` is absent.

### Step 6 — Common GPU Kernels (`OpenCL`, `Metal`, `CUDA`, `HIP`)
- **Objective**: Implement unified GPU support in `platforms/common/` with single-pass direct Coulomb + $\phi_i$, single-pass PME B-spline gather (including $q_i = 0$), and zero-PCIe-sync GPU $\lambda$-dynamics kernels (`constantPH.cc`).
- **Files**:
  - `platforms/common/include/openmm/common/{ComputeContext.h, CommonCalcNonbondedForce.h, CommonCalcConstantPHForce.h}`
  - `platforms/common/src/{ComputeContext.cpp, CommonCalcNonbondedForce.cpp, CommonCalcConstantPHForce.cpp}`
  - `platforms/common/src/kernels/{constantPH.cc, coulombLennardJones.cc, pme.cc, pmeExclusions.cc, nonbondedExceptions.cc, nonbondedParameters.cc}`
  - `platforms/{cuda,opencl,hip,metal}/src/{*Platform.cpp, *KernelFactory.cpp, *NonbondedUtilities.cpp}`
  - `platforms/{cuda,opencl,hip,metal}/src/kernels/nonbonded.{cu,cl,hip,metal}` (+ `nonbonded_cpu.cl`)
- **Gate**:
  - `OMM_CPH_PLATFORMS=Reference,CPU,OpenCL,Metal pytest tests/test_cphmd_core.py -v` passes on macOS.
  - `OMM_CPH_PLATFORMS=CUDA pytest tests/test_cphmd_core.py -v` passes on Colab/GCP (see `05_GPU_AND_COLAB_TESTING.md`).

### Step 7 — End-to-End Python Workflow Package (`omm_cph`)
- **Objective**: Build `omm_cph/` implementing `phbuilder`-equivalent workflows natively on OpenMM:
  - `omm_cph/forcefield.py`: CHARMM36m titratable residue templates (ASP, GLU, HIS 3-state, LYS, TYR, CYS, N-/C-termini), Buslaev carboxyl dihedral barrier lowering, Buslaev `BUF` particle definition.
  - `omm_cph/builder.py`: `ConstantPHBuilder` (topology prep, 1-4 exception discovery, `BUF` insertion, `ConstantPHForce` construction).
  - `omm_cph/calibration.py`: 1D TI (`run_ti_calibration_1d`), multisite polynomial fitting (`fit_multisite_calibration_polynomial`), and iterative inverse-Boltzmann refinement (`inverse_boltzmann_refinement_1d`).
  - `omm_cph/simulation.py`: `ConstantPHSimulation` & `LambdaReporter` (equilibration, production, pH titration series, checkpointing).
  - `omm_cph/analysis.py`: protonation fractions ($\lambda < 0.2$, $\lambda > 0.8$), multisite tautomer populations, transition counts, Henderson–Hasselbalch / Hill $\text{p}K_a$ fitting.
- **Gate**: Workflow unit & integration tests under `tests/test_omm_cph_workflow.py` pass across platforms.

### Step 8 — End-to-End Physics Validation & $\mathcal{O}(1)$ Scaling Benchmarks
- **Objective**: Validate blocked-residue reference $\text{p}K_a$ recovery (e.g., Ac-ASP-NH2, Ac-GLU-NH2, Ac-HIS-NH2, Ac-LYS-NH2), multi-site peptide/protein titration (e.g., BBL or HEWL), and measure ns/day scaling from $1 \to 100$ titratable sites vs. fixed-charge MD.
- **Gate**: Calibrated model compounds reproduce target $\text{p}K_a$ within statistical uncertainty ($\pm 0.1$ pH units); runtime overhead remains $\mathcal{O}(1)$ (~1–3% at 100 sites on GPU).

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
