# OpenMM Scalable Constant-pH MD (`omm_cph`) — Agent Handoff

> **Start here** if you are a fresh agent or developer resuming work with zero prior conversation context. Everything below was verified directly against the live workspace at `/Users/Spencer/Documents/scratch/omm_cph`.

---

## 1. Executive Summary

We have implemented **scalable constant-pH molecular dynamics ($\lambda$-dynamics)** following **Aho et al. (JCTC 2022)**, **Buslaev et al. (JCTC 2022)**, and **Jansen et al. (JCIM 2024, `phbuilder`)** natively inside an **OpenMM 8.7.0** core fork (`ConstantPHForce`, `ConstantPHMath`, `Serialization`, Python SWIG bindings, `Reference`, `CPU`/`cpupme`, and `Common` GPU for `OpenCL`/`Metal`/`CUDA`/`HIP`), paired with an end-to-end Python workflow package (`omm_cph`).

### Current Verified Status
- **All 84/84 tests pass** across `Reference`, `CPU`, `OpenCL`, and `Metal` on Apple Silicon macOS:
  - `tests/test_cphmd_core.py`: **54/54** passed (`Reference`, `CPU`, `OpenCL`, `Metal`)
  - `tests/test_end_to_end_workflow.py`: **16/16** passed (`Reference`, `CPU`, `OpenCL`, `Metal`)
  - `tests/test_workflow_units.py`: **14/14** passed (pure-Python parameter, fitting, builder, reporter, and analysis units)
- **$O(1)$ scaling in titratable site count verified** on explicit TIP3P PME boxes (`scripts/benchmark_scaling.py`):
  - **Metal GPU** (9,720 atoms, 1,000 steps + 100 warmup, `docs/benchmark_metal.json`): `135.8 ns/day` (`+13.6%`) at `1` site and `136.2 ns/day` (`+13.2%`) at `10` sites, to `123.5 ns/day` (`+24.9%`) at `50` sites and `123.2 ns/day` (`+25.2%`) at `100` sites vs. fixed-charge MD (`154.2 ns/day`). On a larger 6,000-water box (18,090 atoms, 500 steps + 100 warmup), overhead is `+1.8%` (`102.5 ns/day` at `1` site) and `+6.9%` (`97.6 ns/day` at `10` sites) vs. fixed-charge MD (`104.3 ns/day`).
  - **CPU** (3,720 atoms, 200 steps + 20 warmup, `docs/benchmark_cpu.json`): `55.2 ns/day` (`+8.1%`) at `1` site to `52.3 ns/day` (`+14.1%`) at `100` sites vs. fixed-charge MD (`59.6 ns/day`).
- **CUDA & HIP status**:
  - **CUDA**: Compiled and tested on Google Colab NVIDIA GPU — **64/67 tests passed** on the initial run (all end-to-end explicit-solvent, multisite, charge neutrality, NVE energy conservation, and checkpoint tests passed). The 3 remaining failures were diagnosed and fixed (`openmm` `24810a5`: native `double` arithmetic in `cph_df` under `__CUDA_ARCH__`/`USE_HIP` to avoid `--use_fast_math` precision loss; `main` `49ef21f`: `h = 0.1` for single-precision quadratic PME FD). Awaiting final re-run via the Pixi-powered `scripts/colab_cuda_verify.sh` to confirm **67/67 passed** and record `CUDA` $O(1)$ scaling.
  - **HIP**: Implemented symmetrically in `platforms/common/` and `platforms/hip/` (`3e35bda`, `04556c7`, `24810a5`), not yet compiled or tested on AMD hardware.

---

## 2. Dual-Git-Repo Layout

| Repo | Path | Branch | Tracking / Remotes | Current HEAD |
| :--- | :--- | :--- | :--- | :--- |
| **Outer workspace** | `/Users/Spencer/Documents/scratch/omm_cph` | `main` | `origin` $\to$ `https://github.com/spencercguo/openmm-constantph.git` (synced with `origin/main`) | `b0fbe2c`+ |
| **OpenMM 8.7.0 fork** | `/Users/Spencer/Documents/scratch/omm_cph/openmm` | `cphmd-aho2022` | `origin` $\to$ `https://github.com/spencercguo/openmm.git` (synced with `origin/cphmd-aho2022`)<br>`upstream` $\to$ `https://github.com/openmm/openmm.git` (`pushurl = no_push`) | `24810a5` |

Key recent commits:
- **Outer `main`**:
  - `b0fbe2c`: Migrate build, test, and Colab verification workflow to Pixi (`pyproject.toml`, `pixi.lock`, `scripts/build_openmm.sh`, Pixi-powered `scripts/colab_cuda_verify.sh`, and updated docs; 84/84 verified via `pixi run test`)
  - `49ef21f`: Increase single-precision quadratic FD step `h` from `2e-2` to `1e-1` in PME `dvdlElec` test (`tests/test_cphmd_core.py`)
  - `b8f1599`: Harden Colab CUDA verification script
  - `db3f327`: Record GPU base overhead optimizations and updated Metal scaling benchmarks
  - `dada1a9`: Add `HANDOFF.md`, `README.md`, and `docs/00_USER_GUIDE.md`
  - `6268a1a`: Sync `CustomNonbondedForce` exclusions, verify 84/84 tests across `Reference`/`CPU`/`OpenCL`/`Metal`, and record $O(1)$ scaling benchmarks
- **OpenMM `cphmd-aho2022`**:
  - `24810a5`: Use native IEEE-754 `double` arithmetic inside `cph_df` under `__CUDA_ARCH__`/`USE_HIP` to avoid CUDA `--use_fast_math` precision loss while keeping `float2` buffer layout
  - `49d5f01`: Skip `ConstantPHForce::computeDwpParameters` in C/Fortran wrapper generator (`wrappers/generateWrappers.py`), fixing `OPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=ON`
  - `04556c7`: Optimize GPU `ConstantPHForce` overhead (`isTitratable` / warp-uniform `tileHasTitratable` guards across direct-space nonbonded, PME, Ewald, exclusions, and 1-4 kernels; `addAutoclearBuffer` for `electrostaticPotential`; incremental titratable-only charge/exclusion/Ewald energy updates)
  - `3e35bda`: Add `CPU`, `cpupme`, and `Common` GPU (`OpenCL`, `Metal`, `CUDA`, `HIP`) `ConstantPHForce` kernels
  - `89e5dfd`: Add `ConstantPHForce` core API, math, serialization, SWIG bindings, and `Reference` platform

> [!CAUTION]
> **NEVER** submit a pull request or push to `upstream` (`openmm/openmm.git`). Keep `upstream` push disabled (`no_push`). Always push `openmm` fork changes only to `origin` (`spencercguo/openmm.git`).

---

## 3. Local Dev Environment & Exact Build / Test Commands

### Pixi Workspace & Tooling
- **Workspace definition**: `pyproject.toml` (`[tool.pixi.workspace]`) with `pixi.lock` committed (`osx-arm64`, `osx-64`, `linux-64`).
- **Managed environment (`.pixi/envs/default`)**: `pixi install` installs Python (`>=3.11,<3.14`), `cmake`, `ninja`, `swig`, `doxygen`, `cython`, `numpy`, `scipy`, `pytest`, `setuptools`, `wheel`, `pip`, and installs `omm_cph` in editable mode.
- **CMake build dir**: `/Users/Spencer/Documents/scratch/omm_cph/openmm/build`
- **Install prefix**: `$CONDA_PREFIX` (`/Users/Spencer/Documents/scratch/omm_cph/.pixi/envs/default`). Pixi activation automatically sets `OPENMM_PLUGIN_DIR="$CONDA_PREFIX/lib/plugins"` (and prepends `$CONDA_PREFIX/lib` to `LD_LIBRARY_PATH` on `linux-64`).
- **Sandbox warning**: The macOS sandbox blocks `OpenCL` and `Metal` GPU device access. Always execute `OpenCL`/`Metal` pytest runs and GPU benchmarks **outside the sandbox** (`BypassSandbox=true` or standard local terminal). Inside offline/sandboxed shells, use `pixi run --frozen ...` so Pixi does not attempt network lockfile checks.

### Build & Python Install (`scripts/build_openmm.sh`)
```bash
# 1. Initialize/sync the Pixi environment (first time or after pyproject.toml/pixi.lock changes)
pixi install

# 2. Full clone (if openmm/ is absent), CMake/Ninja configure, C++ install, and PythonInstall
pixi run build

# Fast incremental C++ + Python SWIG rebuild/install into $CONDA_PREFIX
pixi run build-openmm

# Optional: reconfigure with extra CMake toggles (auto-clears CMakeCache if prefix/Python changed)
BUILD_OPENCL=ON BUILD_TESTING=ON BUILD_C_FORTRAN_WRAPPERS=ON BUILD_JOBS=8 pixi run configure
```

### Verification & Benchmarking
```bash
# Print active OpenMM path and registered platforms
pixi run verify-platforms

# Fast pure-Python workflow unit tests (14/14)
pixi run test-unit

# Full 84/84 test suite (run outside macOS sandbox for OpenCL/Metal!)
# OMM_CPH_PLATFORMS defaults to Reference,CPU,OpenCL,Metal on osx-arm64 (Reference,CPU,CUDA on linux-64)
pixi run test

# Offline/sandboxed shell example (Reference + CPU only inside macOS sandbox)
OMM_CPH_PLATFORMS=Reference,CPU pixi run --frozen test

# Scaling benchmark (defaults to Metal on osx-arm64, CUDA on linux-64; pass flags after --)
pixi run benchmark -- --n-waters 3000 --steps 1000 --warmup-steps 100 \
  --site-counts 1 10 50 100 --json-out docs/benchmark_metal.json
```

### CUDA Kernel Precision Fix (`constantPH.cc`)
- OpenMM compiles `CUDA` `Common` kernels with `--use_fast_math` (`fmad`/`ftz`/`prec-div=false`), which breaks pure-`float` Dekker/Knuth double-float error-free transformations. In `openmm/platforms/common/src/kernels/constantPH.cc`, the `#elif defined(__CUDA_ARCH__) || defined(USE_HIP)` branch keeps the `float2` buffer layout (`typedef float2 cph_df`) while performing each `cph_df` operation in native IEEE-754 `double` (unaffected by `--use_fast_math`), avoiding fast-math precision loss on NVIDIA/AMD GPUs while preserving pure-`float2` compatibility on `Metal`.

---

## 4. Critical Engineering Invariants & Gotchas

1. **`initLambdaDwp` uses `float` arithmetic** (`openmm/openmmapi/src/ConstantPHMath.cpp:124`):
   Matches GROMACS single-precision (`real = float`) iterative solver so `ConstantPHForce::computeDwpParameters(barrier)` reproduces GROMACS unit-test constants to full float precision.
2. **Multisite $V^{\text{MM}}$ uses Euler's homogeneous ray line integral** (`ConstantPHMath.cpp:742-765`, symmetric on GPU in `constantPH.cc`):
   Assigned once to `stateIndexInSite == 0` so mixed cross-terms across coupled coordinates are never double-counted.
3. **Portable double-float `cph_df` in GPU shaders** (`openmm/platforms/common/src/kernels/constantPH.cc`):
   Three branches: native `typedef double cph_df` when `USE_DOUBLE_PRECISION` is defined; `typedef float2 cph_df` with native IEEE-754 `double` ops (`df_to_double`/`df_from_double`) under `#elif defined(__CUDA_ARCH__) || defined(USE_HIP)` (`24810a5`, immune to CUDA `--use_fast_math`); and pure-`float` Dekker/Knuth `float2` (**zero raw `double`**) otherwise for Apple Silicon Metal / single-precision OpenCL.
4. **Nested `#ifdef` in `pme.cc` `gridInterpolateForce` parameter list** (`openmm/platforms/common/src/kernels/pme.cc:263-267`):
   Uses nested `#ifdef COMPUTE_ELECTROSTATIC_POTENTIAL` / `#ifndef USE_LJPME` instead of `#if defined(...) && !defined(...)` inside the `KERNEL void gridInterpolateForce(...)` signature because `MetalContext::rewriteKernelArgs` (`MetalContext.cpp:344-345`) uses regex `KERNEL void[\s\S]*?\(([\s\S]*?)\)` and truncates at the first `)`.
5. **SWIG `NO_OUTPUT_ARGS` & C/Fortran wrapper note**:
   - `openmm/wrappers/python/src/swig_doxygen/swigInputBuilder.py:675` was fixed to use the 3-tuple `(shortClassName, methName, pName)` when checking `NO_OUTPUT_ARGS`.
   - `OPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=ON` is supported (`49d5f01`): `'static std::vector<double> OpenMM::ConstantPHForce::computeDwpParameters'` is registered in `skipMethods` in `openmm/wrappers/generateWrappers.py` (line 103).
6. **`useCpuPme` disabled when `ConstantPHForce` is active** (`openmm/platforms/common/src/CommonCalcNonbondedForce.cpp:516`):
   `if (useCpuPme && !doLJPME && usePosqCharges && !hasConstantPH)` prevents `CommonCalcNonbondedForceKernel` from routing PME reciprocal space to `cpupme`, keeping PME $\phi_i$ gather on-device inside `pme.cc`.
7. **`CustomNonbondedForce` exclusion synchronization** (`omm_cph/builder.py:833-848`):
   `ConstantPHBuilder.build_constant_ph_force()` copies all `NonbondedForce` exceptions as exclusions into every `CustomNonbondedForce` in the `System` (required by OpenMM `CPU`/`OpenCL`/`Metal`/`CUDA` kernels). Note that `charmm36/water.xml` puts water LJ into a `CustomNonbondedForce`, whereas `amber14/tip3p.xml` puts it in `NonbondedForce`.
8. **`CUDA` near-verified; `HIP` hardware-untested**:
   CUDA compiled and passed 64/67 on Colab; the 3 failures were fixed in `24810a5` and `49ef21f` (ready for final 67/67 re-run + CUDA scaling benchmark). HIP (`nonbonded.hip`, `Hip*`) mirrors CUDA/OpenCL/Metal and awaits AMD hardware testing.
9. **Uncalibrated placeholder coefficients in `omm_cph/parameters.py`**:
   `ASP` and `GLU` carry GROMACS test coefficients (`calibrated=False`); `HIS`, `LYS`, `TYR`, `CYS`, and `BUF` carry `[0.0]` placeholder coefficients (`calibrated=False`) awaiting production OpenMM CHARMM36m + TIP3P calibration.

---

## 5. Prioritized Next Workstreams

1. **Workstream 1 — Final `CUDA` Verification & Benchmark on Google Colab / GCP**:
   - Both `origin/main` and `origin/cphmd-aho2022` include the Pixi build workflow (`b0fbe2c`), CUDA `cph_df` `--use_fast_math` fix (`24810a5`), and PME FD step fix (`49ef21f`).
   - Run `bash <(curl -fsSL https://raw.githubusercontent.com/spencercguo/openmm-constantph/main/scripts/colab_cuda_verify.sh)` (or `bash scripts/colab_cuda_verify.sh`) on a Colab/GCP CUDA GPU instance to confirm **67/67 passed** via `OMM_CPH_PLATFORMS=Reference,CPU,CUDA pixi run test`, optionally run `BUILD_TESTING=ON pixi run configure && pixi run build-openmm && pixi run ctest --test-dir openmm/build -R "CudaNonbonded|CudaPme"`, and record `CUDA` $O(1)$ scaling (`cuda_scaling_benchmark.json` $\to$ `docs/benchmark_cuda.json`).
2. **Workstream 2 — Optimize GPU base overhead (Completed in `04556c7`)**:
   - Guarded `phiBuffer` computation and `ATOMIC_ADD`s with `isTitratable` and warp-uniform `tileHasTitratable` across `nonbonded.{cu,cl,nonbonded_cpu.cl,hip,metal}`, `coulombLennardJones.cc`, `pme.cc`, `pmeExclusions.cc`, and `ewald.cc`.
   - Registered `electrostaticPotential` with `addAutoclearBuffer` and replaced per-step full-system `computeParamsKernel`/`computeExclusionParamsKernel` with sparse titratable-only charge, exclusion, 1-4, and Ewald energy updates (`scatterTitratableCharges`, `updateTitratableExclusions`, `addConstantPHEwaldEnergy`, titratable-only `addSelfAndPlasmaPotentials`).
   - Reduced Metal overhead on 9,720 atoms from `+35.2–39.5%` to `+13.2–13.6%` (`1–10` sites) and `+24.9–25.2%` (`50–100` sites), and to `+1.8%` (`1` site) / `+6.9%` (`10` sites) on 18,090 atoms.
3. **Workstream 3 — Production CHARMM36m + TIP3P Model-Compound Calibration**:
   - Run `run_ti_calibration_1d` + `inverse_boltzmann_refinement_1d` (and `fit_multisite_calibration_polynomial` for 3-state `HIS`) on blocked `ACE-X-NH2` compounds + `BUF` in OpenMM CHARMM36m TIP3P (`ASP`, `GLU`, `HIS`, `LYS`, `TYR`, `CYS`).
   - Save calibrated parameters to JSON via `save_parameter_library()` and verify model-compound $\text{p}K_a$ recovery within $\pm 0.1$ pH units.
4. **Workstream 4 — Full Protein $\text{p}K_a$ Validation Benchmark**:
   - Benchmark a multi-residue test protein (e.g., Cardiotoxin V, HEWL, or BBL) against experimental $\text{p}K_a$ values and Aho et al. (2022) / Buslaev et al. (2022).
5. **Workstream 5 — Optional Extensions**:
   - pH-REMD replica-exchange driver and Amber force-field parameter library (`amber14/tip3p.xml`). *(Note: `OPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=ON` compatibility was already completed in `49d5f01`.)*

---

## 6. Documentation Map & User Preferences

- **Documentation under `docs/`**:
  - [docs/README.md](docs/README.md) — Index & verified status summary
  - [docs/00_USER_GUIDE.md](docs/00_USER_GUIDE.md) — End-user Pixi installation, worked Python examples, and troubleshooting
  - [docs/PROGRESS.md](docs/PROGRESS.md) — Milestone tracker & benchmark tables
  - [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Concise C++ API & file inventory
  - [docs/01_THEORY_AND_GROMACS_EQUATIONS.md](docs/01_THEORY_AND_GROMACS_EQUATIONS.md) — Exact equations & GROMACS audit
  - [docs/02_OPENMM_ARCHITECTURE.md](docs/02_OPENMM_ARCHITECTURE.md) — Core lifecycle & platform kernels
  - [docs/03_IMPLEMENTATION_ROADMAP.md](docs/03_IMPLEMENTATION_ROADMAP.md) — Step 1–8 breakdown & build/test gates
  - [docs/04_PYTHON_WORKFLOW_GUIDE.md](docs/04_PYTHON_WORKFLOW_GUIDE.md) — `omm_cph` Python API & workflow guide
  - [docs/05_GPU_AND_COLAB_TESTING.md](docs/05_GPU_AND_COLAB_TESTING.md) — macOS GPU, fork, Colab CUDA & scaling guide
- **Working conventions**:
  - Delegate bounded subtasks to cheaper subagents (e.g., `flash`) when helpful.
  - Commit logical milestones in git and update `docs/PROGRESS.md` / `HANDOFF.md` before context gets full (~50%).
  - **Never** push or submit PRs to `upstream` (`openmm/openmm.git`).
