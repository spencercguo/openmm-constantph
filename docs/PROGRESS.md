# OpenMM Scalable Constant pH (Aho et al., JCTC 2022) — Progress & Handoff

## Project Goal
Implement the scalable constant-pH molecular dynamics ($\lambda$-dynamics) workflow from **Aho et al., JCTC 2022**, **Buslaev et al., JCTC 2022**, and **Jansen et al., JCIM 2024** (`phbuilder`), faithfully matching `https://gitlab.com/gromacs-constantph/constantph`, into an **OpenMM 8.7.0 core fork** (`spencercguo/openmm`, branch `cphmd-aho2022`, `upstream` push-disabled) plus an end-to-end Python workflow package (`omm_cph`).

## Git Repositories
- Outer repo `/Users/Spencer/Documents/scratch/omm_cph` (`main`): tracks `docs/`, `omm_cph/`, `tests/`, `pyproject.toml`, `scripts/`.
- OpenMM fork `/Users/Spencer/Documents/scratch/omm_cph/openmm` (`cphmd-aho2022`): `origin` -> `https://github.com/spencercguo/openmm.git`, `upstream` -> `https://github.com/openmm/openmm.git` (`pushurl = no_push`).

## Roadmap & Current Status
- [x] **Step 1: Set up dev environment and OpenMM fork**
  - OpenMM 8.7.0 built & installed in `.venv` across `Reference`, `CPU`, `Metal`, `OpenCL`.
  - GitHub fork `spencercguo/openmm` created & configured.
- [x] **Step 2: Design OpenMM CpHMD C++ architecture**
  - Comprehensive step-by-step docs written in `docs/README.md`, `docs/01`–`05`, `docs/ARCHITECTURE.md`.
- [x] **Step 3: Implement core CpHMD API and Reference platform**
  - `ConstantPHForce`, `ConstantPHMath`, `ConstantPHForceImpl`, `ConstantPHForceProxy`, `CalcConstantPHForceKernel`, `ForceImpl::postStepUpdate()` + `ContextImpl::postStepUpdate()` across integrators, SWIG Python bindings, and full `Reference` platform (`ReferencePlatform`, `ReferenceKernels`, `ReferenceLJCoulombIxn`, `ReferencePME`).
- [x] **Step 4: Verify Reference physics and finite-difference gradients**
  - **15/15 pytest tests passing in 3.22s** (`tests/test_cphmd_core.py` on `Reference`): GROMACS `init_lambda_dwp(0/5)` exact match, 1D & 3-state multisite $V^{\text{MM}}/V^{\text{pH}}/V^{\text{dwp}}$ finite differences (`< 1e-6`), NoCutoff/CutoffPeriodic/PME electrostatic $\partial V_{\text{elec}}/\partial \lambda$ finite differences in both `addForce` orders (including $q_i=0$ atoms, exclusions, scaled 1-4 exceptions, dummy H), multisite+buffer charge neutrality MD (`LangevinMiddle` & `Verlet`), calibration mode, NVE energy conservation + Bussi V-rescale thermostat, XML serialization, live pH switching.
- [~] **Step 5: Implement CPU platform kernels** (in progress via `flash` subagent)
  - Target files: `openmm/platforms/cpu/` (`CpuPlatform`, `CpuKernelFactory`, `CpuKernels`, `CpuNonbondedForce`, `CpuNonbondedForceFvec`) + `plugins/cpupme` (`includeChargeDerivatives=true`).
- [~] **Step 6: Implement Common GPU kernels (OpenCL, Metal, CUDA, HIP)** (in progress via parallel `flash` subagent)
  - Target files: `openmm/platforms/common/` (`ComputeContext`, `CommonCalcNonbondedForce`, `CommonCalcConstantPHForce`, `kernels/constantPH.cc`, `kernels/coulombLennardJones.cc`, `kernels/pme.cc`, `kernels/pmeExclusions.cc`, `kernels/nonbondedParameters.cc`) + `openmm/platforms/{cuda,opencl,hip,metal}/` (`*Platform.cpp`, `*KernelFactory.cpp`, `*NonbondedUtilities.cpp`, `kernels/nonbonded.{cu,cl,hip,metal}`).
- [x] **Step 7: Build end-to-end Python workflow package (`omm_cph`)**
  - Completed `pyproject.toml`, `omm_cph/{parameters,builder,calibration,simulation,analysis,__init__}.py`, and `tests/test_workflow_units.py` (**14/14 unit tests passing**).
- [ ] **Step 8: Run end-to-end validation and scaling benchmarks**
  - Validate CPU/OpenCL/Metal on `test_cphmd_core.py`, run end-to-end `omm_cph` TI calibration + titration + multi-site protein CpHMD tests, run $O(1)$ scaling benchmark (1 vs 10 vs 50 vs 100 titratable sites vs fixed-charge MD), and generate a ready-to-run Google Colab / GCP CUDA verification & benchmark script.

## Next Commands for Any Resuming Agent
```bash
# Build & install OpenMM + Python bindings
cmake --build /Users/Spencer/Documents/scratch/omm_cph/openmm/build --target install
cmake --build /Users/Spencer/Documents/scratch/omm_cph/openmm/build --target PythonInstall

# Run full test suite across platforms
OMM_CPH_PLATFORMS=Reference,CPU,OpenCL,Metal /Users/Spencer/Documents/scratch/omm_cph/.venv/bin/pytest -v /Users/Spencer/Documents/scratch/omm_cph/tests/
```
