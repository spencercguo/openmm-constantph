# Workstream 5 — CUDA Performance Optimization & `cuPotential` Roadmap

> **Purpose**: Detailed engineering tracker for **Workstream 5** (reducing Constant-pH MD overhead on NVIDIA CUDA and GPU backends, plus investigating `NVIDIA/cuPotential` integration). Intended so any fresh agent can inspect what has been profiled, what is already implemented, and execute the remaining subtasks without re-profiling from scratch.

---

## Subtask Overview

| ID | Subtask | Status | Repo / Commit | Target Files | Measured / Expected Impact |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **5.1** | Build CUDA ablation & `nsys` profiler, import baseline report, fix `nsys` truncation | `[x]` | Outer `3b94b8d`, `645dcd8` | `scripts/profile_cuda_cphmd.py`, `scripts/colab_benchmark_and_profile.sh`, `docs/cuda_profile_report.json` | Pinpointed 2 bottlenecks (`~70%` nonbonded + `~25–30%` launches) |
| **5.2** | **Optimization 1**: Restore upstream `computeNonbonded`; add decoupled `computeConstantPHDirectAndSelfPhi` & fused `scatterAndUpdateTitratableParameters` | `[x]` *(local, unpushed)* | `openmm` `d736ff7` | `CommonCalcNonbondedForce.{h,cpp}`, `nonbondedParameters.cc`, 10 upstream nonbonded files | Verified **95/95 tests**; Metal `calib_1site` `+10.1%`, `full_1site` `+14.4%`; projected `~75–85 µs/step` CUDA savings |
| **5.3** | **Optimization 2**: Fuse `CommonCalcConstantPHForce` kernels (`10` $\to$ `2` launches/step) | `[ ]` | — | `CommonCalcConstantPHForce.{h,cpp}`, `constantPH.cc` | Projected `~25–30 µs/step` CUDA savings (`15` $\to$ `4` total CPH launches/step) |
| **5.4** | Push `5.2` + `5.3` to `origin`, re-profile on Colab CUDA (`--nsys`), and verify protein accuracy | `[ ]` | — | `docs/cuda_profile_report_opt.json`, `HANDOFF.md`, `docs/PROGRESS.md` | Target: `+51.8%` $\to$ `~7–15%` overhead on 9,820 atoms |
| **5.5** | Optional GPU micro-optimizations (warp-ballot scan, `pmeQueue` overlap, CUDA Graph capture) | `[ ]` | — | `nonbondedParameters.cc`, `CommonCalcNonbondedForce.cpp` | Only if `5.4` `nsys` still shows launch/culling latency |
| **5.6** | `NVIDIA/cuPotential` (`nv-openmm-plugin`) integration study | `[ ]` | — | `nv-openmm-plugin` + `CommonCalcConstantPHForce` | Stack 2–3× fixed-charge speedup if $\phi_i$ & device charge scatter are supported |

---

## 1. Baseline CUDA Profiling Diagnosis (`docs/cuda_profile_report.json`)

Measured on Google Colab NVIDIA GPU via `scripts/profile_cuda_cphmd.py` (`dt = 0.002 ps`, `cutoff = 1.2 nm`, `200` warmup + `2,000` prod steps; `nsys` on `500` steps).

### 1.1 Ablation Latency Breakdown

| Mode | Description | 3,000 waters (9,820 atoms) | $\Delta$ vs Fixed | 6,000 waters (18,820 atoms) | $\Delta$ vs Fixed |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `fixed_charge` | Plain PME MD (no `ConstantPHForce`) | `231.4 µs` (`746.7 ns/day`) | — | `280.1 µs` (`616.8 ns/day`) | — |
| `cph_noconstraint_1site` | 1 site (7 tit. atoms), 0 BUF, active $\lambda$ | `295.3 µs` (`585.1 ns/day`) | `+63.9 µs` (`+27.6%`) | `348.2 µs` (`496.3 ns/day`) | `+68.0 µs` (`+24.3%`) |
| `cph_calib_1site` | 1 site + 120 BUF (127 tit. atoms), frozen $\lambda$ | `318.6 µs` (`542.4 ns/day`) | `+87.2 µs` (`+37.7%`) | `364.3 µs` (`474.4 ns/day`) | `+84.1 µs` (`+30.0%`) |
| `cph_calib_50sites` | 50 sites + 120 BUF (470 tit. atoms), frozen $\lambda$ | `312.4 µs` (`553.2 ns/day`) | `+80.9 µs` (`+35.0%`) | `370.5 µs` (`466.4 ns/day`) | `+90.3 µs` (`+32.2%`) |
| `cph_full_1site` | 1 site + 120 BUF, full $\lambda$ + scatter | `351.3 µs` (`491.9 ns/day`) | `+119.8 µs` (`+51.8%`) | `393.6 µs` (`439.0 ns/day`) | `+113.5 µs` (`+40.5%`) |
| `cph_full_10sites` | 10 sites + 120 BUF, full CpHMD | `358.2 µs` (`482.4 ns/day`) | `+126.8 µs` (`+54.8%`) | `397.9 µs` (`434.3 ns/day`) | `+117.8 µs` (`+42.0%`) |
| `cph_full_50sites` | 50 sites + 120 BUF, full CpHMD | `367.0 µs` (`470.8 ns/day`) | `+135.6 µs` (`+58.6%`) | `413.0 µs` (`418.5 ns/day`) | `+132.8 µs` (`+47.4%`) |
| `cph_full_100sites` | 100 sites + 120 BUF (820 tit. atoms), full CpHMD | `390.9 µs` (`442.1 ns/day`) | `+159.4 µs` (`+68.9%`) | `430.9 µs` (`401.0 ns/day`) | `+150.7 µs` (`+53.8%`) |

### 1.2 Root Causes Confirmed by Ablation + `nsys`

1. **Zero extra host–device syncs during MD**: `nsys` `cuda_gpu_mem_time_sum` showed `2,834` DtoH calls in `fixed_charge`, `2,814` in `cph_calib_1site`, and `2,802` in `cph_full_50sites`.
2. **Bottleneck #1 (~70% of overhead, `~75–85 µs/step`): `computeNonbonded` degradation under `COMPUTE_ELECTROSTATIC_POTENTIAL`**:
   - *Register-pressure / occupancy tax (`~30–35 µs/step`)*: Adding `phi1`, `shflPhi`, `dPhi1`, `dPhi2`, `isTit1`, `isTit2`, `tileHasTitratable`, `isTitratable[]` loads, and `BALLOT` into `computeNonbonded` slowed down `cph_noconstraint_1site` (`+63.9 µs`) even though `<1%` of tiles were titratable.
   - *Scattered buffer-ion tile activation (`~40–45 µs/step`)*: `cph_calib_1site` (frozen $\lambda$, 120 scattered `BUF` ions) was `+23.3 µs/step` slower than `cph_noconstraint_1site` (active $\lambda$, 0 `BUF` ions) on 3,000 waters because 120 scattered ions flipped `tileHasTitratable == true` on `>55%` of all neighbor-list tiles, forcing millions of water–water pairs through `dPhi` + `real_shfl(shflPhi, tgx+1)`.
3. **Bottleneck #2 (~25–30% of overhead, `~30–40 µs/step`): ~15–16 tiny ConstantPH kernel launches/step**:
   - `postStepUpdate` alone (`cph_full_1site - cph_calib_1site`) cost `+32.7 µs/step` (3,000 waters) / `+29.3 µs/step` (6,000 waters) across 10 tiny launches (`1.3–4.1 µs` each in `nsys`): `stepLambdaLeapfrog`, `stepLambdaBussiThermostat`, `computeConstraintDiff`, `computeConstraintMu`, `applyConstraintCorrection`, `checkLambdaBoundsKernel`, `computeTitratableCharges`, `scatterTitratableCharges`, `updateScaled14Exceptions`, `updateTitratableExclusions`.
   - `finalizePostPme` + nonbonded $\phi_i$ helpers added another `~10–12 µs/step` (`reducePhiToDvdlElec`, `evaluateLambdaForcesAndEnergies`, `reduceLambdaEnergies` at `5.9 µs`, `addScaled14Potentials` at `1.7 µs`, `addSelfAndPlasmaPotentials` at `1.5 µs`).
4. **Negligible components**: PME `gridInterpolateForce` grew by only `+0.8 µs/step` (`6.5 µs` $\to$ `7.3 µs`), and `computeBondedForces` / `pmeExclusions` grew by `+0.25 µs/step` (`6.0 µs` $\to$ `6.2 µs`).

---

## 2. Completed Subtasks

### 5.1 Profiler & Truncation Fix (`3b94b8d`, `645dcd8`)
- Implemented [scripts/profile_cuda_cphmd.py](file:///Users/Spencer/Documents/scratch/omm_cph/scripts/profile_cuda_cphmd.py) (Pixi task `profile-cuda`) and [scripts/colab_benchmark_and_profile.sh](file:///Users/Spencer/Documents/scratch/omm_cph/scripts/colab_benchmark_and_profile.sh).
- Saved baseline CUDA report to [docs/cuda_profile_report.json](file:///Users/Spencer/Documents/scratch/omm_cph/docs/cuda_profile_report.json).
- Fixed `proc.stdout[-12000:]` clipping the top rows (`computeNonbonded`) of `cuda_gpu_kern_sum` in `_run_nsys_capture()` by slicing from `[5/7]` / `cuda_gpu_kern_sum` and adding `_parse_nsys_top_kernels()` (`top_kernels` in JSON output).

### 5.2 Optimization 1 — Decouple Direct-Space $\phi_i$ & Fuse Parameter Scatter (`openmm` `d736ff7`, local unpushed)
- **Restored upstream `computeNonbonded` (`0.0 µs` overhead on main nonbonded kernel)**:
  - Restored `coulombLennardJones.cc`, `{Cuda,Hip,Metal,OpenCL}NonbondedUtilities.cpp`, and `nonbonded.{cu,hip,metal,cl,_cpu.cl}` to `89e5dfd~1`, and removed `phiBuffer`/`isTitratable` arguments from `cc.getNonbondedUtilities()` in [CommonCalcNonbondedForce.cpp](file:///Users/Spencer/Documents/scratch/omm_cph/openmm/platforms/common/src/CommonCalcNonbondedForce.cpp).
  - Kept `pme.cc`, `pmeExclusions.cc`, `ewald.cc`, and `cc.getIsTitratableAtom()` unchanged.
- **Added standalone `computeConstantPHDirectAndSelfPhi`** ([nonbondedParameters.cc](file:///Users/Spencer/Documents/scratch/omm_cph/openmm/platforms/common/src/kernels/nonbondedParameters.cc), [CommonCalcNonbondedForce.h](file:///Users/Spencer/Documents/scratch/omm_cph/openmm/platforms/common/include/openmm/common/CommonCalcNonbondedForce.h), [CommonCalcNonbondedForce.cpp](file:///Users/Spencer/Documents/scratch/omm_cph/openmm/platforms/common/src/CommonCalcNonbondedForce.cpp)):
  - Uses 64-thread workgroups (`DIRECT_PHI_GROUP_SIZE = 64`) in a grid-stride loop `for (int t = GROUP_ID; t < numTitratable; t += NUM_GROUPS)` (required because OpenMM caps `gridSize <= numThreadBlocks` across all GPU platforms).
  - When `CPH_USE_BLOCK_BOUNDS == 1` (`includeDirectSpace && useCutoff && (numParticles > 3000 || deviceIsCpu)`), culls 32-atom blocks against `NonbondedUtilities::getBlockCenters()` and `getBlockBoundingBoxes()` (with triclinic safety fallback), compacts passing blocks via shared-memory prefix scan, and evaluates pairs across 2 warps/block with coalesced `posq[j]` reads.
  - Uses per-titratable-atom CSR exclusion tables (`titDirectExclOffsetDev`, `titDirectExclPartnersDev`, `titDirectExclBlockRangeDev` for O(1) block-range skip) and folded CSR scaled 1-4 tables (`titScaled14OffsetDev`, `titScaled14PartnersDev`, `titScaled14ScalesDev`), updated on atom reorder via `ConstantPHReorderListener`.
  - Fuses self and neutralizing plasma contributions at `tid == 0` and writes once via `ATOMIC_ADD(&phiBuffer[atom1], ...)`.
- **Fused parameter scatter**: Replaced `scatterTitratableCharges`, `updateScaled14Exceptions`, and `updateTitratableExclusions` (`3` launches) with single-block `scatterAndUpdateTitratableParameters` (`1` launch).
- **Verified**:
  - `pixi run --as-is build-openmm` succeeded cleanly.
  - `pixi run --as-is test`: **95/95 passed** in `255.06s` (`Reference`, `CPU`, `OpenCL`, `Metal`).
  - Metal 3,000-water ablation (`9,820` atoms, `1,000` steps + `100` warmup):
    - `fixed_charge`: `1411.4 µs/step` (`122.4 ns/day`)
    - `cph_calib_1site`: `1554.6 µs/step` (`+10.1%`)
    - `cph_calib_50sites`: `1612.5 µs/step` (`+14.2%`)
    - `cph_noconstraint_1site`: `1551.7 µs/step` (`+9.9%`)
    - `cph_full_1site`: `1614.8 µs/step` (`+14.4%`)
    - `cph_full_10sites`: `1643.6 µs/step` (`+16.5%`)
    - `cph_full_50sites`: `1702.7 µs/step` (`+20.6%`)
    - `cph_full_100sites`: `1805.8 µs/step` (`+27.9%`)

---

## 3. Remaining TODO Subtasks

### 5.3 Optimization 2 — Fuse `CommonCalcConstantPHForce` Kernels (`10` $\to$ `2` launches/step)
- **Target files**:
  - `openmm/platforms/common/include/openmm/common/CommonCalcConstantPHForce.h`
  - `openmm/platforms/common/src/CommonCalcConstantPHForce.cpp`
  - `openmm/platforms/common/src/kernels/constantPH.cc`
- **Subtask 5.3a — Fuse `finalizePostPme()` (`3` launches $\to$ `1` single-block `finalizeConstantPHPostPme`):**
  - Replace `reducePhiKernel`, `evalLambdaKernel`, and `reduceEnergyKernel` with `finalizePostPmeKernel` launched via `finalizePostPmeKernel->execute(workGroupSize, workGroupSize)`.
  - Drop unused `energyMMDev`, `energyPHDev`, `energyDwpDev` `ComputeArray`s (never read on host; accumulate `sMM`, `sPH`, `sDwp` directly in registers and block-reduce in `LOCAL cph_df tempMM[WORK_GROUP_SIZE]`, `tempPH[...]`, `tempDwp[...]`).
  - Argument indices (`0..39`):
    - `0`: `numCoords`, `1`: `nonbondedComputed`, `2`: `useMultiStateConstraints`, `3`: `calibrationMode`, `4`: `addToEnergyBuffer`, `5`: `pH`, `6`: `kBTln10`
    - `7`: `cc.getElectrostaticPotential()`, `8`: `coordAtomOffsetDev`, `9`: `coordTermAtomsDev`, `10`: `coordTermChargeDiffDev`
    - `11`: `lambdasDev`, `12`: `dvdlElecDev`, `13`: `coordMetaDev`, `14`: `coordBufferMultDev`
    - `15..33`: `coordRefPkaDev`, `dwpParamsDev`, `poly1D*` (`17..19`), `multiDvdlTerm*` (`20..24`), `multiEnergyTerm*` (`25..31`), `multiPolyVar*` (`32..33`)
    - `34..37`: `dvdlMMDev`, `dvdlPHDev`, `dvdlDwpDev`, `dvdlTotalDev`
    - `38`: `lambdaEnergiesOutDev`, `39`: `cc.getEnergyBuffer()`
  - In `rebuildParameterBuffers(false)`: rebind resized buffer indices `8, 9, 10, 15..33`.
- **Subtask 5.3b — Fuse `postStepUpdate()` (`7` launches $\to$ `1` single-block `integrateAndConstrainLambda`):**
  - Replace `leapfrogKernel`, `bussiKernel`, `constraintDiffKernel`, `constraintMuKernel`, `constraintApplyKernel`, `checkBoundsKernel`, `computeChargesKernel` with `postStepKernel` launched via `postStepKernel->execute(workGroupSize, workGroupSize)`, followed by the single `scatterAndUpdateTitratableParameters` callback.
  - Inside 1 block of `WORK_GROUP_SIZE` threads: leapfrog loop (`SYNC_THREADS`), optional Bussi thermostat reduction + velocity/position rescale (`SYNC_THREADS`), optional constraint `diff` (`SYNC_THREADS`) $\to$ `mu` (`SYNC_THREADS`) $\to$ projection (`SYNC_THREADS`), optional bounds check, and titratable charge calculation (`computeTitratableCharges` body).
  - Argument indices (`0..31`):
    - `0`: `numCoords`, `1`: `numConstraints`, `2`: `numTitratable`, `3`: `applyBussi`, `4`: `checkBounds`
    - `5..12`: `dt`, `invDt`, `lambdaMass`, `factor`, `ekinRef`, `invNf`, `r1`, `sumR2`
    - `13..18`: `coordBufferMultDev`, `dvdlElecDev`, `dvdlMMDev`, `dvdlPHDev`, `dvdlDwpDev`, `dvdlTotalDev`
    - `19..23`: `CDev`, `C0Dev`, `AinvDev`, `diffDev`, `muDev`
    - `24..27`: `lambdasDev`, `oldLambdasDev`, `velocitiesDev`, `boundsErrorDev`
    - `28..31`: `titratableSiteMetaDev`, `titratableState0ChargeDev`, `titratableStateBChargesDev`, `titratableChargesDev`
  - In `rebuildParameterBuffers(false)`: rebind resized buffer indices `28, 29, 30`.
- **Metal / OpenCL / CUDA Portability Invariants**:
  - Declare all `LOCAL` arrays at the very top of each kernel body (never inside `if` blocks).
  - Never use parentheses inside `#if`/`#ifdef` inside kernel parameter lists (`MetalContext::rewriteKernelArgs`).
  - Avoid raw `double` literals outside `#ifdef USE_DOUBLE_PRECISION` / `__CUDA_ARCH__`.
- **Build & Test Gate**:
  ```bash
  pixi run --as-is build-openmm
  pixi run --as-is test   # outside macOS sandbox (BypassSandbox=true) -> expect 95/95 passed
  ```

### 5.4 Push & Re-Profile on Colab CUDA + Accuracy Verification
- Push `openmm` to `origin/cphmd-aho2022` (NEVER `upstream`!) and outer repo to `origin/main`.
- On Colab NVIDIA GPU, run:
  ```bash
  pixi run profile-cuda -- --platform CUDA --n-waters 3000 6000 --steps 2000 --nsys \
      --json-out docs/cuda_profile_report_opt.json
  ```
- Expected reduction in ConstantPH kernel launches per step: `15` $\to$ `4` (`computeConstantPHDirectAndSelfPhi`, `finalizeConstantPHPostPme`, `integrateAndConstrainLambda`, `scatterAndUpdateTitratableParameters`), targeting `~7–15%` overhead vs fixed-charge MD on 9,820 atoms (`docs/cuda_profile_report.json` baseline: `+51.8%` at 1 site).
- Also import the currently running Colab protein benchmark outputs (`TYR`/`CYS`/`GLU` validation, `BBL` `1W4H`, `HEWL` `2LZT`) into `docs/` and confirm accuracy remains unchanged after 5.2 + 5.3.

### 5.5 Optional Micro-Optimizations (If Needed After 5.4 `nsys`)
- Replace the Hillis–Steele shared-memory `scan` inside `computeConstantPHDirectAndSelfPhi` with a warp-ballot prefix scan under `#ifdef __CUDA_ARCH__` (eliminating `12` `SYNC_THREADS` barriers per 64-block batch).
- Overlap `computeConstantPHDirectAndSelfPhi` (or run it concurrently with PME reciprocal space) if `nsys` timeline shows serialization gaps.
- Evaluate CUDA Graph capture for fixed-topology MD step loops if host launch latency across OpenMM's remaining kernels dominates.

### 5.6 `NVIDIA/cuPotential` (`nv-openmm-plugin`) Integration Study
Subtask **5.2** already removed the `computeNonbonded` dependency, leaving 4 clean integration boundaries to evaluate against `NVIDIA/cuPotential`'s public plugin repo/headers:
1. **Direct-space $\phi_i$**: Already decoupled in `computeConstantPHDirectAndSelfPhi` — works independently of `nv.NonbondedForce` so long as the splitting function matches (Ewald vs Prolate).
2. **Reciprocal-space $\phi_i^{\text{recip}}$**: Check whether `libcupotential` exposes per-atom electrostatic potential $\phi_i = \partial V_{\text{elec}}/\partial q_i$ in its public API; otherwise evaluate running `nv.NonbondedForce` in **Ewald** splitting mode alongside a lightweight reciprocal potential gather.
3. **Zero-sync GPU charge & exception scatter**: Wire `nv-openmm-plugin`'s device charge/exception buffers into `CommonCalcNonbondedForce`'s `setUpdateNonbondedFromGpuTitratableChargesCallback` pattern instead of calling host `updateParametersInContext()`.
4. **Integrator `postStepUpdate` hook**: Verify `nv.LangevinMiddleIntegrator` calls OpenMM's `ContextImpl::postStepUpdate()` (or invoke it in the plugin wrapper).
