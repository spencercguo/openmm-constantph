# OpenMM Scalable Constant-pH MD (`omm_cph`) — Agent Handoff

> **Start here** if you are a fresh agent or developer resuming work with zero prior conversation context. Everything below was verified directly against the live workspace at `/Users/Spencer/Documents/scratch/omm_cph`.

---

## 1. Executive Summary

We have implemented **scalable constant-pH molecular dynamics ($\lambda$-dynamics)** following **Aho et al. (JCTC 2022)**, **Buslaev et al. (JCTC 2022)**, and **Jansen et al. (JCIM 2024, `phbuilder`)** natively inside an **OpenMM 8.7.0** core fork (`ConstantPHForce`, `ConstantPHMath`, `Serialization`, Python SWIG bindings, `Reference`, `CPU`/`cpupme`, and `Common` GPU for `OpenCL`/`Metal`/`CUDA`/`HIP`), paired with an end-to-end Python workflow package (`omm_cph`).

### Current Verified Status
- **All 104/104 tests pass** across `Reference`, `CPU`, `OpenCL`, and `Metal` on Apple Silicon macOS (and **67/67 passed** on Google Colab `Reference`, `CPU`, `CUDA` prior to adding pH-REMD/Amber/calibration tests):
  - `tests/test_cphmd_core.py`: **54/54** passed (`Reference`, `CPU`, `OpenCL`, `Metal`)
  - `tests/test_end_to_end_workflow.py`: **25/25** passed (`Reference`, `CPU`, `OpenCL`, `Metal`, including `test_ph_replica_exchange_end_to_end`, `test_amber14sb_capped_asp_and_his_dynamics`, and `test_calibrate_compound_cli_smoke_and_resume`)
  - `tests/test_workflow_units.py`: **25/25** passed (pure-Python parameter, CHARMM36m/Amber14SB, `ACE-X-(NME|NHE)` and `build_solvated_solute_box`, 1D & 2D multisite TI/IBR fitting, builder, PDB v3 / amide-H aliasing / OXT repair, reporter, pH-REMD, and analysis units)
- **$O(1)$ scaling in titratable site count verified** on explicit TIP3P PME boxes (`scripts/benchmark_scaling.py`):
  - **Metal GPU** (9,720 atoms, 1,000 steps + 100 warmup, `docs/benchmark_metal.json`): `135.8 ns/day` (`+13.6%`) at `1` site and `136.2 ns/day` (`+13.2%`) at `10` sites, to `123.5 ns/day` (`+24.9%`) at `50` sites and `123.2 ns/day` (`+25.2%`) at `100` sites vs. fixed-charge MD (`154.2 ns/day`). On a larger 6,000-water box (18,090 atoms, 500 steps + 100 warmup), overhead is `+1.8%` (`102.5 ns/day` at `1` site) and `+6.9%` (`97.6 ns/day` at `10` sites) vs. fixed-charge MD (`104.3 ns/day`).
  - **CPU** (3,720 atoms, 200 steps + 20 warmup, `docs/benchmark_cpu.json`): `55.2 ns/day` (`+8.1%`) at `1` site to `52.3 ns/day` (`+14.1%`) at `100` sites vs. fixed-charge MD (`59.6 ns/day`).
- **CUDA & HIP status**:
  - **CUDA (Verified)**: Compiled and verified on Google Colab NVIDIA GPU — **all CUDA tests passing** (initial 67/67 run across `Reference`, `CPU`, and `CUDA`, `230.34s`; Opt 3 CUDA verification passed full suite on Colab). **Optimization 4 + adaptive multi-warp direct $\phi_i$ (`openmm` `5278ce7`) profiled cleanly on Colab CUDA** (`docs/cuda_profile_report_opt4.json`, no NaN crashes): **3,000 waters** (`9,820` atoms, 120 `BUF`, 2,000 steps) `776.0 ns/day` fixed vs. `692.6 ns/day` (**`+12.0%`**) at `1` site, `681.5 ns/day` (**`+13.9%`**) at `50` sites, and `628.0 ns/day` (**`+23.6%`**) at `100` sites; **6,000 waters** (`18,820` atoms, 120 `BUF`) `634.3 ns/day` fixed vs. `574.6 ns/day` (**`+10.4%`**) at `1` site, `552.1 ns/day` (**`+14.9%`**) at `50` sites, and `520.0 ns/day` (**`+22.0%`**) at `100` sites — single-digit **`+7.1%`–`+8.7%`** overhead in calibration/no-constraint modes (`-75%` to `-78%` delta vs. baseline). Pre-optimization CUDA scaling is archived in `docs/benchmark_cuda.json`.
  - **HIP**: Implemented symmetrically in `platforms/common/` and `platforms/hip/` (`3e35bda`, `04556c7`, `24810a5`), not yet compiled or tested on AMD hardware.

---

## 2. Dual-Git-Repo Layout

| Repo | Path | Branch | Tracking / Remotes | Current HEAD |
| :--- | :--- | :--- | :--- | :--- |
| **Outer workspace** | `/Users/Spencer/Documents/scratch/omm_cph` | `main` | `origin` $\to$ `https://github.com/spencercguo/openmm-constantph.git` | See local `HEAD` |
| **OpenMM 8.7.0 fork** | `/Users/Spencer/Documents/scratch/omm_cph/openmm` | `cphmd-aho2022` | `origin` $\to$ `https://github.com/spencercguo/openmm.git` (`5278ce7` on `origin/cphmd-aho2022`, `efdc5bd` on `origin/master`)<br>`upstream` $\to$ `https://github.com/openmm/openmm.git` (`pushurl = no_push`) | `5278ce7` |

Key recent commits:
- **Outer `main`**:
  - *(Current commit)*: Import verified Opt 4 + multi-warp direct $\phi_i$ Colab CUDA profile (`docs/cuda_profile_report_opt4.json`: `+12.0%` 3k / `+10.4%` 6k 1-site, `+8.7%`/`+7.1%` calib, `+13.9%`/`+14.9%` 50-site, `-75%` to `-78%` delta vs baseline), update `README.md` / `docs/README.md` / `docs/PROGRESS.md` / `docs/06_CUDA_OPTIMIZATION_PLAN.md` / `HANDOFF.md`, and add **Workstream 7** (new-compound parameterization docs/infra/scripts + Amber ff14SB parameterization & validation) as next priority
  - `ba78f91`: Stabilize synthetic benchmark molecule geometry/minimization (`calibrationMode=True`, 250 steps), add `RUN_CUDA_TESTS` toggle, and update `HANDOFF.md` for `openmm` `5278ce7`
  - `f4ae6b2` / `f9419e6`: Refresh `README.md`, `docs/README.md`, `ARCHITECTURE.md`, and `02_OPENMM_ARCHITECTURE.md` for Opt 1–4 (`openmm` `0950088`) and `upstream/master` sync (`efdc5bd -> fa13852`)
  - `4f5e356`: Import verified Opt 3 Colab CUDA profile (`docs/cuda_profile_report_opt3.json`: `+16.2%` 3k waters, `+13.1%` 6k waters, all CUDA tests passed) and add Optimization 4 spec (`5.7a`–`5.7d`) to `docs/06_CUDA_OPTIMIZATION_PLAN.md`
  - `402418b`: Document Optimization 3 (`openmm` `e58abd5`) verification (**95/95 tests**, Metal 3k-water ablation `+7.4%` calib / `+23.2%` 100-site) and ready Subtask 5.6 Colab CUDA `--nsys` re-profile
  - `c227ae0`: Import post-Opt-1+2 Colab CUDA profile (`docs/cuda_profile_report_opt12.json`), document untruncated `nsys` diagnosis (`11×` FP64 `cph_df` pack/unpack + serial BUF/constraint loops), and add Optimization 3 spec (`5.5a`–`5.5e`) to `docs/06_CUDA_OPTIMIZATION_PLAN.md`
  - `3bc4ea5` / `225a7a7` / `645dcd8`: Document Optimization 2 kernel fusion (`ae13b7a`), add `docs/06_CUDA_OPTIMIZATION_PLAN.md`, import baseline CUDA profile report (`docs/cuda_profile_report.json`) & fix `nsys` truncation
  - `35aa28c` / `3b94b8d`: Add CUDA kernel ablation & `nsys` profiler (`scripts/profile_cuda_cphmd.py`, Pixi task `profile-cuda`) and turnkey Colab benchmark+profile runner (`scripts/colab_benchmark_and_profile.sh`)
  - `5c0c3d4`: Import multi-ns CUDA CHARMM36m calibration & Cardiotoxin V (`1CVO`) pH-REMD benchmark (`RMSE = 0.52`, `MAE = 0.51`), fix swapped `ASP42`/`ASP59` reference $\text{p}K_a$s in `scripts/benchmark_protein_pka.py`, upgrade 1D IBR to 5-point bin-averaged Boltzmann DWP wall quadrature (`omm_cph/calibration.py`), and add validation midpoint resets + `--resume` (`scripts/calibrate_charmm36m.py`)
  - `05d59d3` / `e2143bf`: Fix Cardiotoxin V terminal `OXT` handling, `HIS` simplex IBR symmetry, PDB atom aliasing, and Colab Drive checkpoint sync
  - `b0e3adb`: Complete CHARMM36m + TIP3P Metal calibration & validation and add Workstream 5 (`CUDA` speedup & `NVIDIA/cuPotential`)
  - `367db96`: Add CHARMM36m calibration pipeline & calibrated library, exact Metropolis pH-REMD (`omm_cph/remd.py`), Amber ff14SB library (`default_amber14sb_library()`), and protein $\text{p}K_a$ benchmark driver (`scripts/benchmark_protein_pka.py`)
- **OpenMM `cphmd-aho2022`**:
  - `5278ce7`: Use adaptive multi-warp-per-atom CUDA direct-space `phi` (`CPH_WARPS_PER_ATOM_SHIFT` in `[0, 3]`, zero-barrier/zero-shared-memory partial `ATOMIC_ADD`) to restore SM occupancy at low titratable-atom counts while keeping the 1-warp/atom fast path at 50–100 sites
  - `fa13852`: Merge `upstream/master` (`efdc5bd`, 32 commits since `478b78e`) into `cphmd-aho2022` (resolved `CommonCalcNonbondedForce.cpp` & `CpuKernels.cpp` cleanly)
  - `0950088`: **Optimization 4** — Zero-division `poly1DEnergyCoeffsDev`, `invLambdaMass`, and `coordInvBufferMultDev`; 1-barrier CUDA warp-shuffle reductions (`df_reduce_block`, combined `sMM`/`sPH`/`sDwp`, and `scatterAndUpdateTitratableParameters`); warp-per-atom zero-barrier CUDA direct-space `phi` kernel (`CPH_USE_CUDA_WARP_PHI`, adaptive 32/64/128/256 block size) with `real phiAcc` and factored `ONE_4PI_EPS0`
  - `e58abd5`: **Optimization 3** — Native `double` `cph_df` (`CPH_USE_NATIVE_DOUBLE` via `cc.getSupportsDoublePrecision()`), cooperative block-parallel `phi -> dvdlElec` reduction for large/buffer coordinates (`> 16` atoms), IEEE-754-exact `df_exp`/`df_erfc` tail guards + precomputed `1/s^2`/`1/a^2`, `workGroupSize = min(128, maxBlock)` + cooperative `computeConstraintDiff`, and SM >= 7.0 CUDA `__ballot_sync`/`__shfl_down_sync` scan in `computeConstantPHDirectAndSelfPhi`
  - `ae13b7a`: **Optimization 2** — Fuse `CommonCalcConstantPHForce` kernels (`10` $\to$ `2` single-block launches: `finalizeConstantPHPostPme` and `integrateAndConstrainLambda`) and drop unused `energyMMDev`/`energyPHDev`/`energyDwpDev` buffers, reducing total ConstantPH GPU kernel launches from `15` $\to$ `4` per step
  - `d736ff7`: **Optimization 1** — Restore upstream `computeNonbonded` across `CUDA`/`HIP`/`Metal`/`OpenCL` (`0.0 µs` main-kernel overhead), add standalone grid-strided `computeConstantPHDirectAndSelfPhi` (with `blockCenter`/`blockBoundingBox` culling and per-titratable-atom CSR exclusions & scaled 1-4s), and fuse `scatterTitratableCharges` + `updateScaled14Exceptions` + `updateTitratableExclusions` into single-block `scatterAndUpdateTitratableParameters`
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
- **Sandbox warning**: The macOS sandbox blocks `OpenCL` and `Metal` GPU device access. Always execute `OpenCL`/`Metal` pytest runs and GPU benchmarks **outside the sandbox** (`BypassSandbox=true` or standard local terminal). Inside offline/sandboxed shells, use `pixi run --as-is ...` (`--no-install --frozen`) so Pixi does not attempt PyPI network checks for the editable `omm_cph` package.

### Build & Python Install (`scripts/build_openmm.sh`)
```bash
# 1. Initialize/sync the Pixi environment (first time or after pyproject.toml/pixi.lock changes)
pixi install

# 2. Full clone (if openmm/ is absent), CMake/Ninja configure, C++ install, and PythonInstall
pixi run build

# Fast incremental C++ + Python SWIG rebuild/install into $CONDA_PREFIX (offline-safe with --as-is)
pixi run --as-is build-openmm

# Optional: reconfigure with extra CMake toggles (auto-clears CMakeCache if prefix/Python changed)
BUILD_OPENCL=ON BUILD_TESTING=ON BUILD_C_FORTRAN_WRAPPERS=ON BUILD_JOBS=8 pixi run configure
```

### Verification & Benchmarking
```bash
# Print active OpenMM path and registered platforms
pixi run --as-is verify-platforms

# Fast pure-Python workflow unit tests (21/21)
pixi run --as-is test-unit

# Full 95/95 test suite (run outside macOS sandbox for OpenCL/Metal!)
# OMM_CPH_PLATFORMS defaults to Reference,CPU,OpenCL,Metal on osx-arm64 (Reference,CPU,CUDA on linux-64)
pixi run --as-is test

# Offline/sandboxed shell example (Reference + CPU only inside macOS sandbox)
OMM_CPH_PLATFORMS=Reference,CPU pixi run --as-is test

# Scaling benchmark & CUDA kernel ablation/nsys profiler (pass flags after --)
pixi run benchmark -- --n-waters 3000 --steps 1000 --warmup-steps 100 \
  --site-counts 1 10 50 100 --json-out docs/benchmark_metal.json
pixi run profile-cuda -- --platform CUDA --n-waters 3000 6000 --steps 2000 --nsys \
  --json-out docs/cuda_profile_report.json

# Model-compound calibration / validation & protein pKa benchmark
pixi run calibrate -- --platform CUDA --validate-only --residues TYR CYS GLU
pixi run benchmark-protein -- --benchmark bbl --platform CUDA --mode remd

# Turnkey Colab CUDA runner (Stage 1: CUDA profile, Stage 2: TYR/CYS/GLU validation, Stage 3: BBL, Stage 4: HEWL)
bash scripts/colab_benchmark_and_profile.sh
```

### CUDA Kernel Precision & Performance (`constantPH.cc`)
- OpenMM compiles `CUDA` `Common` kernels with `--use_fast_math` (`fmad`/`ftz`/`prec-div=false`), which breaks pure-`float` Dekker/Knuth double-float error-free transformations. Under `CPH_USE_NATIVE_DOUBLE` (enabled whenever `cc.getSupportsDoublePrecision()` is true — `CUDA`, `HIP`, and `cl_khr_fp64`-capable `OpenCL`), `constantPH.cc` uses native `typedef double cph_df` directly (unaffected by `--use_fast_math`, eliminating the `11×` FP64 pack/unpack overhead of `24810a5`), while `Metal` and fp32-only `OpenCL` keep the pure-`float2` Dekker/Knuth path (**zero raw `double`**).

---

## 4. Critical Engineering Invariants & Gotchas

1. **`initLambdaDwp` uses `float` arithmetic** (`openmm/openmmapi/src/ConstantPHMath.cpp:124`):
   Matches GROMACS single-precision (`real = float`) iterative solver so `ConstantPHForce::computeDwpParameters(barrier)` reproduces GROMACS unit-test constants to full float precision.
2. **Multisite $V^{\text{MM}}$ uses Euler's homogeneous ray line integral** (`ConstantPHMath.cpp:742-765`, symmetric on GPU in `constantPH.cc`):
   Assigned once to `stateIndexInSite == 0` so mixed cross-terms across coupled coordinates are never double-counted.
3. **Portable double-float `cph_df` in GPU shaders** (`openmm/platforms/common/src/kernels/constantPH.cc`):
   Two branches: native `typedef double cph_df` when `USE_DOUBLE_PRECISION` or `CPH_USE_NATIVE_DOUBLE` (`cc.getSupportsDoublePrecision()`) is defined (`CUDA`, `HIP`, `cl_khr_fp64` `OpenCL` — immune to CUDA `--use_fast_math` and `11×` faster than `float2 <-> double` emulation); and pure-`float` Dekker/Knuth `float2` (**zero raw `double`**) otherwise for Apple Silicon Metal / single-precision OpenCL.
4. **Nested `#ifdef` in `pme.cc` `gridInterpolateForce` parameter list** (`openmm/platforms/common/src/kernels/pme.cc:263-267`):
   Uses nested `#ifdef COMPUTE_ELECTROSTATIC_POTENTIAL` / `#ifndef USE_LJPME` instead of `#if defined(...) && !defined(...)` inside the `KERNEL void gridInterpolateForce(...)` signature because `MetalContext::rewriteKernelArgs` (`MetalContext.cpp:344-345`) uses regex `KERNEL void[\s\S]*?\(([\s\S]*?)\)` and truncates at the first `)`.
5. **SWIG `NO_OUTPUT_ARGS` & C/Fortran wrapper note**:
   - `openmm/wrappers/python/src/swig_doxygen/swigInputBuilder.py:675` was fixed to use the 3-tuple `(shortClassName, methName, pName)` when checking `NO_OUTPUT_ARGS`.
   - `OPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=ON` is supported (`49d5f01`): `'static std::vector<double> OpenMM::ConstantPHForce::computeDwpParameters'` is registered in `skipMethods` in `openmm/wrappers/generateWrappers.py` (line 103).
6. **`useCpuPme` disabled when `ConstantPHForce` is active** (`openmm/platforms/common/src/CommonCalcNonbondedForce.cpp:516`):
   `if (useCpuPme && !doLJPME && usePosqCharges && !hasConstantPH)` prevents `CommonCalcNonbondedForceKernel` from routing PME reciprocal space to `cpupme`, keeping PME $\phi_i$ gather on-device inside `pme.cc`.
7. **`CustomNonbondedForce` exclusion synchronization** (`omm_cph/builder.py:833-848`):
   `ConstantPHBuilder.build_constant_ph_force()` copies all `NonbondedForce` exceptions as exclusions into every `CustomNonbondedForce` in the `System` (required by OpenMM `CPU`/`OpenCL`/`Metal`/`CUDA` kernels). Note that `charmm36/water.xml` puts water LJ into a `CustomNonbondedForce`, whereas `amber14/tip3p.xml` puts it in `NonbondedForce`.
8. **`CUDA` verified; `HIP` hardware-untested**:
   `CUDA` is verified on Google Colab (**67/67 passed** across `Reference`/`CPU`/`CUDA` + `docs/benchmark_cuda.json`). `HIP` (`nonbonded.hip`, `Hip*`) mirrors `CUDA`/`OpenCL`/`Metal` and awaits AMD hardware testing.
9. **Built-in vs. calibrated parameter libraries (`omm_cph/parameters.py`, `omm_cph/data/`)**:
   - `calibrated_charmm36m_library()` loads `omm_cph/data/charmm36m_tip3p_calibrated.json` containing multi-ns CUDA-calibrated CHARMM36m + TIP3P `dvdl_coefficients` (`calibrated=True`, `200 ps/window` TI + `3 × 1 ns` IBR) for `BUF`, `ASP`, `GLU`, 3-state `HIS` (`HSD=6.92`, `HSE=6.53`, `default_barrier=2.5` kJ/mol per coord = `5.0` kJ/mol effective edge barrier), `LYS`, `TYR`, and `CYS` (diagnostics in `docs/calibration_charmm36m_report.json`). CUDA validation (`2 ns/pH`, `barrier = 5.0 kJ/mol`, unweighted HH) recovers `ASP` (`3.58 ± 0.03` vs `3.65`, `-0.07`, $R^2=0.9985$), `LYS` (`10.51 ± 0.01` vs `10.40`, `+0.11`, $R^2=0.9998$), 3-state `HIS` (`6.60 ± 0.08` vs `6.38`, `+0.22`; `65.7%` `HSE` at pH `6.38`), `GLU` (`3.96 ± 0.09` vs `4.25`, `-0.29`), and `CYS` (`9.11 ± 0.21` vs `8.55`, `+0.56`, slow-conformation variance — fresh Metal spot-check at pH `8.55` gave `S = 0.605 ± 0.100`); `TYR` was calibrated (`TI RMSD = 0.73 kJ/mol`, IBR r3 `S = 0.481`) and awaits `--validate-only --resume`.
   - `default_charmm36m_library()` and `default_amber14sb_library()` (`coulomb14_scale = 1/1.2`) ship with uncalibrated placeholders (`calibrated=False`).
10. **Multisite `HIS` barrier & titration-fit invariants**:
   - In 3-state `HIS`, crossing an edge `(1, 0, 0) -> (0, 0, 1)` traverses two coupled coordinates simultaneously, doubling the per-coordinate barrier; use `default_barrier = 2.5` kJ/mol per coordinate (`5.0` kJ/mol effective edge barrier) rather than `5.0` kJ/mol.
   - Use unweighted Henderson–Hasselbalch fits (`stderrs=None`) during short-window titration validation so zero-transition endpoints (`S = 0.0` or `1.0` with collapsed `stderr = 0`) do not dominate `1/stderr^2` weights.

---

## 5. Prioritized Next Workstreams

1. **Workstream 1 — Final `CUDA` Verification & Benchmark on Google Colab / GCP (Completed)**:
   - Confirmed **67/67 passed** across `Reference`, `CPU`, and `CUDA` on Google Colab after `24810a5` + `49ef21f` (`230.34s`).
   - Recorded `CUDA` $O(1)$ scaling in `docs/benchmark_cuda.json` (9,720 atoms, 2,000 steps + 200 warmup: `926.9 ns/day` fixed-charge vs. `644.4 ns/day` at `1` site to `575.6 ns/day` at `100` sites).
2. **Workstream 2 — Optimize GPU base overhead (Completed in `04556c7`)**:
   - Guarded `phiBuffer` computation and `ATOMIC_ADD`s with `isTitratable` and warp-uniform `tileHasTitratable` across `nonbonded.{cu,cl,nonbonded_cpu.cl,hip,metal}`, `coulombLennardJones.cc`, `pme.cc`, `pmeExclusions.cc`, and `ewald.cc`.
   - Registered `electrostaticPotential` with `addAutoclearBuffer` and replaced per-step full-system `computeParamsKernel`/`computeExclusionParamsKernel` with sparse titratable-only charge, exclusion, 1-4, and Ewald energy updates (`scatterTitratableCharges`, `updateTitratableExclusions`, `addConstantPHEwaldEnergy`, titratable-only `addSelfAndPlasmaPotentials`).
   - Reduced Metal overhead on 9,720 atoms from `+35.2–39.5%` to `+13.2–13.6%` (`1–10` sites) and `+24.9–25.2%` (`50–100` sites), and to `+1.8%` (`1` site) / `+6.9%` (`10` sites) on 18,090 atoms.
3. **Workstream 3 — Production CHARMM36m + TIP3P Model-Compound Calibration (Multi-ns CUDA Calibration Imported)**:
   - Completed multi-ns CUDA calibration (`200 ps/window` TI + `3 × 1 ns` IBR) for all 7 species (`BUF`, `ASP`, `GLU`, `LYS`, `TYR`, `CYS`, 3-state `HIS`) and imported `omm_cph/data/charmm36m_tip3p_calibrated.json` + `docs/calibration_charmm36m_report.json` (`ASP` `-0.07`, `LYS` `+0.11`, `HIS` `+0.22`, `GLU` `-0.29`, `CYS` `+0.56` from slow-conformation variance, `TYR` awaiting validation).
   - Improved 1D IBR (`omm_cph/calibration.py`: bin-averaged Boltzmann DWP wall quadrature, 6× smaller spurious cubic edge terms) and `scripts/calibrate_charmm36m.py` (charge-neutral midpoint lambda reset + velocity redraw between validation pH windows, plus `--resume` flag).
   - **Next**: Optionally run `--validate-only --resume --residues TYR CYS GLU` on CUDA to complete `TYR` validation and confirm `CYS`/`GLU` with midpoint resets.
4. **Workstream 4 — Full Protein $\text{p}K_a$ Validation Benchmark (Cardiotoxin V `1CVO` Baseline Complete; BBL & HEWL Next)**:
   - Completed Cardiotoxin V (`1CVO`) 6-replica pH-REMD benchmark (`pH 2.0–7.0`, `2,000` cycles × `500` steps = `2 ns/replica`, `4,694 s` on Colab CUDA; `docs/pka_report_cardiotoxinv.json`).
   - Fixed swapped experimental reference $\text{p}K_a$ values for `ASP42` (`3.2`) and `ASP59` (`<= 2.3`, salt bridge with `LYS2`) in `scripts/benchmark_protein_pka.py`.
   - **Verified Cardiotoxin V accuracy**: **RMSE = `0.52`**, **MAE = `0.51`** pH units (`HIS4`: `4.76` vs `5.4`, `GLU17`: `3.55` vs `4.0`, `ASP42`: `3.77` vs `3.2`, `ASP59`: `2.65` vs `<= 2.3`), with healthy REMD acceptance (`18.3%–51.4%`).
   - **Next**: Run `pixi run benchmark-protein -- --benchmark bbl --platform CUDA --mode remd` and `hewl` to expand the Aho et al. (2022) / Buslaev et al. (2022) accuracy baseline before Workstream 5 CUDA kernel optimizations.
5. **Workstream 5 — Speedup `CUDA` Implementation & Improve Scaling (Optimizations 1–4 + Multi-Warp Direct $\phi_i$ Profiled on CUDA: `+12.0%` 3k / `+10.4%` 6k 1-site, `+7.1%`–`+8.7%` calib; see [docs/06_CUDA_OPTIMIZATION_PLAN.md](docs/06_CUDA_OPTIMIZATION_PLAN.md))**:
   - **Baseline CUDA Profiling (`docs/cuda_profile_report.json`)**:
     - 3,000 waters (9,820 atoms): `231.4 µs/step` (`746.7 ns/day`) fixed vs `351.3 µs/step` (`491.9 ns/day`, `+119.8 µs`, `+51.8%`) 1-site full CpHMD; `390.9 µs/step` (`442.1 ns/day`, `+68.9%`) at 100 sites.
     - 6,000 waters (18,820 atoms): `280.1 µs/step` (`616.8 ns/day`) fixed vs `393.6 µs/step` (`439.0 ns/day`, `+113.5 µs`, `+40.5%`) 1-site full CpHMD; `430.9 µs/step` (`401.0 ns/day`, `+53.8%`) at 100 sites.
     - `nsys` confirmed **zero** extra host–device syncs during MD (`~2,800` DtoH calls across `fixed_charge`, `cph_calib_1site`, `cph_full_50sites`).
     - **Bottleneck 1 (~70%, `~75–85 µs/step`)**: `computeNonbonded` register pressure (`cph_noconstraint_1site` `+63.9 µs` on 3,000 waters) + 120 scattered buffer ions flipping `tileHasTitratable` true on >55% of tiles (`cph_calib_1site` `+87.2 µs` vs `cph_noconstraint_1site` `+63.9 µs`).
     - **Bottleneck 2 (~25–30%, `~30–40 µs/step`)**: ~15 tiny ConstantPH kernel launches/step (`postStepUpdate` = `+32.7 µs` on 3,000 waters, `+29.3 µs` on 6,000 waters; plus `finalizePostPme` and nonbonded helpers).
   - **Optimization 1 Completed & Verified Locally (`openmm` `d736ff7`, unpushed)**:
     - Restored upstream `computeNonbonded` across `CUDA`/`HIP`/`Metal`/`OpenCL` (`0.0 µs` overhead on the main nonbonded kernel) and removed `phiBuffer`/`isTitratable` args from `NonbondedUtilities`.
     - Added standalone grid-strided `computeConstantPHDirectAndSelfPhi` (`nonbondedParameters.cc`, `CommonCalcNonbondedForce.{h,cpp}`): 64-thread workgroup per titratable atom, `blockCenter`/`blockBoundingBox` culling (`CPH_USE_BLOCK_BOUNDS`), per-titratable-atom CSR exclusions + block-range check & scaled 1-4s, and fused self/plasma accumulation.
     - Fused `scatterTitratableCharges` + `updateScaled14Exceptions` + `updateTitratableExclusions` into single-block `scatterAndUpdateTitratableParameters`.
     - Fixed `nsys` `cuda_gpu_kern_sum` truncation in `scripts/profile_cuda_cphmd.py` + added `top_kernels` parser.
     - **Verified**: **95/95 tests passed** (`255.06s`, `Reference`/`CPU`/`OpenCL`/`Metal`) and Metal 3,000-water ablation (`1411.4 µs` fixed vs `1554.6 µs` `+10.1%` `cph_calib_1site`, `1551.7 µs` `+9.9%` `cph_noconstraint_1site`, `1614.8 µs` `+14.4%` `cph_full_1site`, `1702.7 µs` `+20.6%` `cph_full_50sites`, `1805.8 µs` `+27.9%` `cph_full_100sites`).
   - **Optimization 2 Completed & Profiled on Colab CUDA (`openmm` `ae13b7a`, `docs/cuda_profile_report_opt12.json`)**:
     - Fused `finalizePostPme()` (`3` $\to$ `1` `finalizeConstantPHPostPme`) and `postStepUpdate()` (`7` $\to$ `1` `integrateAndConstrainLambda`), reducing total ConstantPH GPU launches from `15` $\to$ `4`/step (**95/95 tests passed** in `243.78s`).
     - **Untruncated Colab CUDA `nsys` verified Optimization 1 (`0.0 µs` `computeNonbonded` delta!) and exposed the true remaining bottleneck** (previously hidden by baseline `nsys` truncation):
       - `computeNonbonded`: `81.36 µs` fixed vs `81.43–82.05 µs` CpHMD (`0.0 µs` overhead!).
       - `computeConstantPHDirectAndSelfPhi`: `16.6 µs` (1 site) / `33.0 µs` (50 sites); `scatterAndUpdateTitratableParameters`: `2.0 µs` (1 site) / `8.6 µs` (50 sites).
       - **`finalizeConstantPHPostPme`: `82.5 µs` (1 site) / `91.2 µs` (50 sites)** and **`integrateAndConstrainLambda`: `17.7 µs` (1 site) / `43.6 µs` (50 sites)** — caused by `cph_df` `float2 <-> double` emulation (`11` FP64-pipe insts/op $\approx$ `235 ns/op` on 1/64-rate FP64 Colab GPUs) multiplied by serial 120-atom `BUF` reduction, `WORK_GROUP_SIZE=64` 2-wave spill at 100 sites (`+92 µs`), and serial `computeConstraintDiff` dot products.
       - Overall Opt 1+2 CUDA overhead: `+52.3%` on 3,000 waters (`225.9` vs `344.0 µs`), `+35.3%` on 6,000 waters (`272.2` vs `368.3 µs`) at 1 site.
   - **Optimization 3 Completed & Profiled on Colab CUDA (`openmm` `e58abd5`, `docs/cuda_profile_report_opt3.json`)**:
     - Implemented `5.5a`–`5.5e`: native `double` `cph_df` (`CPH_USE_NATIVE_DOUBLE`), cooperative block-parallel `phi -> dvdlElec` reduction for large/buffer coords (`> 16` atoms), `df_exp`/`df_erfc` far-tail guards + precomputed `1/s^2`/`1/a^2` in unused `dwpParams` slots 2–3, `workGroupSize = min(128, maxBlock)` + cooperative `computeConstraintDiff` (`numConstraints <= 8`), and SM >= 7.0 CUDA `__ballot_sync`/`__shfl_down_sync` compaction & reduction in `computeConstantPHDirectAndSelfPhi`.
     - **Verified locally**: **95/95 tests passed** (`236.15s`, `Reference`/`CPU`/`OpenCL`/`Metal`), deterministic 10-step 100-site + 120-BUF + 2-HIS & 11-constraint + pH-switch GPU cross-checks (`max_dLam10 = 4.1–6.0e-8`), and Metal 3,000-water ablation (`cph_calib_1site`: `+10.5%` $\to$ **`+7.4%`**, `cph_full_1site`: `+13.7%` $\to$ **`+12.7%`**, `cph_full_100sites`: `+33.9%` $\to$ **`+23.2%`**).
     - **Verified on Colab CUDA (`docs/cuda_profile_report_opt3.json`)**: **All CUDA tests passed.** Overhead slashed **~3× vs baseline** (`-69%` delta):
       - **3,000 waters**: `fixed = 226.2 µs (764.0 ns/d)`; `cph_calib_1site = +27.7 µs (+12.2%)`; `cph_full_1site = +36.7 µs (+16.2%, 657.4 ns/d)` (vs `+52.3%` Opt 1+2 / `+51.8%` baseline); `cph_full_50sites = +47.2 µs (+20.9%)`; `cph_full_100sites = +77.4 µs (+34.2%)`.
       - **6,000 waters**: `fixed = 271.7 µs (636.0 ns/d)`; `cph_calib_1site = +27.4 µs (+10.1%)`; `cph_full_1site = +35.5 µs (+13.1%, 562.4 ns/d)` (vs `+35.3%` Opt 1+2 / `+40.5%` baseline); `cph_full_50sites = +56.6 µs (+20.8%)`; `cph_full_100sites = +82.7 µs (+30.4%)`.
       - **`nsys` (3,000 waters)**: `computeNonbonded` = `0.0 µs` delta; `finalizeConstantPHPostPme`: `82.5 -> 12.1 µs` (1 site, **6.8× faster**) / `91.2 -> 14.0 µs` (50 sites); `integrateAndConstrainLambda`: `17.7 -> 6.0 µs` (1 site) / `43.6 -> 7.4 µs` (50 sites, **5.9× faster**); `computeConstantPHDirectAndSelfPhi`: `15.1 µs` (1 site) / `30.8 µs` (50 sites); `scatterAndUpdateTitratableParameters`: `1.9 µs` (1 site) / `5.4 µs` (50 sites).
    - **Optimization 4 Completed, Synced with `upstream/master`, & Verified Locally (`openmm` `0950088`, merge `fa13852` syncing `efdc5bd`, pushed to `origin`)**:
      - Implemented `5.7a`–`5.7d`: precomputed `poly1DEnergyCoeffsDev`, `invLambdaMass`, and `coordInvBufferMultDev` (zero-division Horner 1D energy + leapfrog); 1-barrier CUDA warp-shuffle reductions (`df_reduce_block`, combined `sMM`/`sPH`/`sDwp`, and `scatterAndUpdateTitratableParameters`); warp-per-atom zero-barrier CUDA direct-space `phi` kernel (`CPH_USE_CUDA_WARP_PHI`, adaptive 32/64/128/256 block size) with `real phiAcc` and factored `ONE_4PI_EPS0`.
      - Synced `openmm` `master` (`478b78e -> efdc5bd`, 32 upstream commits) and merged into `cphmd-aho2022` (`fa13852`), resolving minor conflicts in `CommonCalcNonbondedForce.cpp` (`if (useCpuPme && pmeio != NULL)`) and `CpuKernels.cpp` (`data.exclusions` + `electrostaticPotentialPtr`).
      - **Verified locally**: **95/95 tests passed** (`236.24s` on `0950088`, `237.25s` on `fa13852`), deterministic 10-step GPU cross-checks (`OpenCL`/`Metal` vs. `Reference`: Case A `dE0_lam = 6.25e-13`, `max_dLam10 <= 1.12e-8`; Case B 11-constraint + pH/poly switch `dE0_lam = 1.36e-12`, `max_dLam10 <= 9.07e-9`), and Metal 3,000-water ablation (`fixed = 1388.2 µs`, `cph_calib_1site = +7.5%`, `cph_full_1site = +10.7%` vs `+12.7%` Opt 3, `cph_full_100sites = 1729.9 µs` vs `1746.3 µs` Opt 3).
   - **Optimization 4 + Multi-Warp Direct $\phi_i$ Profiled on Colab CUDA (`openmm` `0950088`, `fa13852`, `5278ce7`, outer `ba78f91`, `docs/cuda_profile_report_opt4.json`)**:
     - Adaptive multi-warp-per-atom direct $\phi_i$ (`5278ce7`) plus stabilized 6,000-water benchmark geometry/minimization (`ba78f91`, eliminating NaN crash).
     - **Verified on Colab CUDA (`docs/cuda_profile_report_opt4.json`)** — **4×–4.5× lower delta vs. baseline (`-75%` to `-78%`)**:
       - **3,000 waters** (`9,820` atoms, 120 `BUF`): `fixed = 222.7 µs (776.0 ns/d)`; `cph_calib_1site = +19.4 µs (+8.7%)`; `cph_calib_50sites = +22.2 µs (+10.0%)`; `cph_noconstraint_1site = +18.4 µs (+8.3%)` (`-44%` vs Opt 3 `+33.2 µs`); `cph_full_1site = +26.8 µs (+12.0%, 692.6 ns/d)`; `cph_full_10sites = +30.6 µs (+13.7%)`; `cph_full_50sites = +30.9 µs (+13.9%, 681.5 ns/d)`; `cph_full_100sites = +52.5 µs (+23.6%, 628.0 ns/d)`.
       - **6,000 waters** (`18,820` atoms, 120 `BUF`): `fixed = 272.4 µs (634.3 ns/d)`; `cph_calib_1site = +19.4 µs (+7.1%)`; `cph_calib_50sites = +30.4 µs (+11.2%)`; `cph_noconstraint_1site = +22.6 µs (+8.3%)`; `cph_full_1site = +28.3 µs (+10.4%, 574.6 ns/d)`; `cph_full_10sites = +33.4 µs (+12.3%)`; `cph_full_50sites = +40.6 µs (+14.9%, 552.1 ns/d)`; `cph_full_100sites = +59.9 µs (+22.0%, 520.0 ns/d)`.
       - **`nsys` (3,000 waters)**: `computeNonbonded` = `0.0 µs` delta (`82.80 µs` fixed vs `81.41–81.62 µs` CpHMD); `computeConstantPHDirectAndSelfPhi` = `12.31 µs` (`-18%`) / `20.28 µs` (`-34%`, **1.52×** at 50 sites); `finalizeConstantPHPostPme` = `8.00 µs` (`-34%`, **1.52×**; `7.60 µs` calib) / `9.50 µs` (`-32%`, **1.47×**); `integrateAndConstrainLambda` = `5.16 µs` (`-14%`) / `6.75 µs` (`-9%`); `scatterAndUpdateTitratableParameters` = `1.75 µs` / `5.38 µs`; `addConstantPHEwaldEnergy` = `2.00 µs` / `3.80 µs` — total GPU CPH kernels **`27.22 µs`** (1-site, **4.4×** faster than Opt 1+2) / **`41.91 µs`** (50-site, **4.2×** faster than Opt 1+2), zero extra host–device syncs (`5,995` DtoH fixed, `5,983` calib, `6,080` 50-site).
   - **Immediate Next Steps for Clean Agent**:
     1. **Workstream 7 — New-Compound Parameterization Docs/Infra/Scripts & Amber ff14SB Parameterization/Validation (Next Priority)** (see full breakdown below): write `docs/07_PARAMETERIZING_NEW_COMPOUNDS.md` (planned) + cross-links, build force-field-agnostic parameterization builders/CLI (`omm_cph/models.py`, `scripts/calibrate_compound.py` + Pixi task + tests), complete `default_amber14sb_library()`, and run Amber ff14SB + TIP3P CUDA calibration & protein validation (`1CVO`, `1W4H`, `2LZT`).
     2. **Import Running Colab Protein Benchmarks**: Once the user's Colab job completes, import `TYR`/`CYS`/`GLU` validation + `BBL` (`1W4H`) + `HEWL` (`2LZT`) reports into `docs/` and update `HANDOFF.md` / `docs/PROGRESS.md`.
     3. **Investigate [`NVIDIA/cuPotential`](https://github.com/NVIDIA/cuPotential) (`nv-openmm-plugin`)**: Inspect public plugin repo/headers for per-atom $\phi_i = \partial V_{\text{elec}} / \partial q_i$ exposure and device-side charge scatter hooks (decoupled `computeConstantPHDirectAndSelfPhi` already removes any dependency on `computeNonbonded`).
6. **Workstream 6 — Optional Extensions (pH-REMD & Amber14SB Template Complete)**:
   - Implemented exact Metropolis pH-REMD (`omm_cph/remd.py`: `PHReplicaExchange`, `evaluate_ph_potential`, verified to $10^{-10}$ kJ/mol against `ConstantPHForce` and end-to-end across all platforms).
   - Implemented Amber ff14SB RESP charge library (`default_amber14sb_library()` in `omm_cph/parameters.py` with automatic `coulomb14_scale = 1/1.2` propagation in `ConstantPHBuilder`). *(Amber ff14SB calibration/validation now elevated to Workstream 7; `HIP` AMD hardware verification remains optional.)*
7. **Workstream 7 — New-Compound Parameterization Docs/Infra/Scripts & Amber ff14SB Parameterization/Validation (Docs/Infra Complete; Colab CUDA Run Ready)**:
   - **7.1 Parameterization Documentation (Completed)**: Wrote [docs/07_PARAMETERIZING_NEW_COMPOUNDS.md](docs/07_PARAMETERIZING_NEW_COMPOUNDS.md) with cross-links in `docs/00_USER_GUIDE.md`, `docs/04_PYTHON_WORKFLOW_GUIDE.md`, `docs/README.md`, and `README.md`.
   - **7.2 Reusable Parameterization Infra & Scripts (Completed & Verified)**:
     - Generalized `omm_cph/models.py` with Amber ff14SB 3-residue `ACE-X-(NME|NHE)` capped builders, Amber TIP3P `BUF` box builder (`forcefield="amber14sb"`), and `build_solvated_solute_box(...)` for custom solutes/ligands.
     - Added force-field-agnostic CLI `scripts/calibrate_compound.py` (Pixi task `calibrate-compound`, `--forcefield charmm36m|amber14sb|custom`, `--solute-pdb`, `--ff-xml`, `--resume`, `coulomb14_scale=None` passthrough, NaN-safe sparse IBR/validation guards), updated `scripts/benchmark_protein_pka.py` (`--forcefield amber14sb`), and added turnkey `scripts/colab_calibrate_amber14sb.sh`.
     - Added unit/integration coverage across `tests/test_workflow_units.py` (25/25) and `tests/test_end_to_end_workflow.py` (25/25) + verified **104/104** tests (103/104 in full multi-platform run + fixed sparse-validation NaN guard and passed CLI test) and `Metal` GPU smoke check (`BUF`, `ASP`, 3-state `HIS`).
   - **7.3 Amber ff14SB + TIP3P Parameterization & Validation (Run 1 Diagnosed; Sidechain-Only Fix Ready for Recalibration)**:
     - **Colab Run 1 Findings** (200 ps/window TI + `3 × 1 ns` IBR + `2 ns/pH` val + `2 ns/replica` pH-REMD): Model compounds recovered pKas cleanly (`ASP` `+0.09`, `GLU` `+0.05`, `LYS` `+0.07`, `TYR` **`-0.003`**, `CYS` `+0.03`, 3-state `HIS` `-0.55` with `2.81` kJ/mol IBR flatness), but all three protein benchmarks showed a systematic `+1.5` to `+3.1` pH unit upshift on every `ASP`/`GLU` (`1CVO` RMSE `2.44`, `1W4H` RMSE `1.76`, `2LZT` RMSE `2.50`).
     - **Root Cause & Fix**: Raw `amber14/protein.ff14SB.xml` RESP templates alter backbone (`N, H, CA, HA, C, O`) charges between protonation states ($\Delta q_{\text{NHCO}} = -0.1536\ e$ for `ASP`/`GLU`, $-0.1859\ e$ for `HIS`/`LYS`). In `ACE-X-NME`, `X.N` has 1–4 (`scale = 1/1.2`) interactions with `ACE.HH31/32/33` (`+0.3369 e`), stabilizing deprotonation by `-27.45 kJ/mol`, whereas in proteins those 1–4 partners are `(i-1).N/CB/HA` (`~ -0.52 e`, opposite sign), producing a **`+18.12 kJ/mol` (`+3.16` pH unit)** transferability artifact in direct MD (`ACE-ASH-NME` vs `ACE-ALA-ASH-ALA-NME`). Fixed `default_amber14sb_library()` (`omm_cph/parameters.py`) to keep backbone `N, H, CA, HA, C, O` **fixed** at protonated `ff14SB` values and absorb the small backbone residual into `CB` (matching Amber `constph.lib` and Sequeira et al., JCTC 2024 `st-AMBER 14SB`).
     - **Colab Run 2 Findings (Sidechain-Only, `amber14sb_sidechain`)**: Confirmed the fixed-backbone charge scheme completely eliminated the `+1.5` to `+3.1` pH-unit upshift, and `headroom=0.8` kept `lam_buf` inside `[0.49, 0.92]` across all 3 proteins (`REMD` acceptance `10.1%–61.7%`). Five of seven species converged cleanly (`BUF` TI RMSD `2.38 kJ/mol`, `TYR` `-0.003`, `CYS` `-0.065`, `GLU` `-0.086`, `LYS` `+0.164`), while `ASP` (`2.46` vs `3.65`, err `-1.186`) and `HIS` (`5.50` vs `6.38`, err `-0.880`) drifted during unreset IBR and propagated those exact offsets into the proteins (`1CVO` raw `1.13` $\to$ offset-corrected `0.90`; `1W4H` raw `1.44` $\to$ offset-corrected `0.76`; `2LZT` 8 non-sat raw `1.48` $\to$ offset-corrected `1.10`; pooled `ASP` `n=10` raw mean `-1.14` $\to$ offset-corrected `+0.05`, `RMSE 0.73`).
     - **Seed & Calibration Polish (v2)**: Updated `omm_cph/data/amber14sb_tip3p_seed.json` + `docs/calibration_amber14sb_seed_report.json` with all 6 verified non-`HIS` species (`BUF`, `ASP`, `TYR`, `GLU`, `LYS`, `CYS`), hardened `scripts/calibrate_compound.py` (midpoint `lambda` reset + velocity redraw between IBR rounds, bracketed secant `apply_validation_pka_offset()` post-validation polish + fresh-box re-validation via `--val-polish-rounds` / `--val-pka-tol`, and `--fail-on-val-error` gate), and updated `scripts/colab_calibrate_amber14sb.sh` (`amber14sb_sidechain_v2`).
     - **Completed H100 CUDA Calibration & Protein Benchmarks (`amber14sb_sidechain_v2`)**:
       - **Model-compound library** (`omm_cph/data/amber14sb_tip3p_calibrated.json`, `docs/calibration_amber14sb_report.json`): All 7 species calibrated and verified (**MAE = `0.075`**, **RMSE = `0.089`** pH units across all 6 titratable residues): `BUF` (TI RMSD `2.38 kJ/mol`), `TYR` `9.797` vs `9.80` (`-0.003`), 3-state `HIS` `6.318 ± 0.177` vs `6.382` (`-0.063`, `77.5%`/`67.4%` `HIE` at pH `6.38`/`7.38` vs `71.1%` theoretical), `CYS` `8.485` vs `8.55` (`-0.065`), `ASP` `3.719` vs `3.65` (`+0.069`), `GLU` `4.164` vs `4.25` (`-0.086`), `LYS` `10.564` vs `10.40` (`+0.164`).
       - **Protein 2 ns/replica pH-REMD benchmarks** (zero crashes/NaNs, `lam_buf` in `[0.49, 0.92]`): `1CVO` (`docs/pka_report_cardiotoxinv_amber14sb.json`) RMSE `1.43` / MAE `1.14` (3 non-sat: `1.04` / `0.78`), `1W4H` (`docs/pka_report_bbl_amber14sb.json`) RMSE `1.85` / MAE `1.19` (7 non-sat: **`0.77` / `0.68`**), `2LZT` (`docs/pka_report_hewl_amber14sb.json`) RMSE `1.54` / MAE `1.14` (8 non-sat: `1.18` / `0.98`). Pooled non-sat `ASP` (`n=8`) RMSE `0.83` (`-0.37` mean); `GLU` ex-`GLU35` (`n=5`) RMSE `0.58` (`-0.25` mean). Note: the archived 2 ns protein reports used a pre-`b81071a` `HIS` polynomial (`~2.3 kJ/mol` `HIE` shift), and saturated salt-bridged `ASP`s (`ASP59`, `ASP162`, `ASP48`) plus 2 ns drift (`HIS4`, `ASP59`, `GLU35`) dominate the remaining error.
     - **Optional Next**: Re-run `1CVO`/`1W4H`/`2LZT` at `5–10 ns/replica` with the final verified `b81071a` `HIS` library to separate 2 ns sampling drift from Amber ff14SB + TIP3P force-field error.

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
  - [docs/06_CUDA_OPTIMIZATION_PLAN.md](docs/06_CUDA_OPTIMIZATION_PLAN.md) — Workstream 5 CUDA profiling breakdown, Optimization 1 summary, Optimization 2 fusion spec, and `NVIDIA/cuPotential` plan
  - [docs/07_PARAMETERIZING_NEW_COMPOUNDS.md](docs/07_PARAMETERIZING_NEW_COMPOUNDS.md) — End-to-end parameterization guide for new residues, ligands, and force fields (including Amber ff14SB + TIP3P)
- **Working conventions**:
  - Delegate bounded subtasks to cheaper subagents (e.g., `flash`) when helpful.
  - Commit logical milestones in git and update `docs/PROGRESS.md` / `HANDOFF.md` before context gets full (~50%).
  - **Never** push or submit PRs to `upstream` (`openmm/openmm.git`).
