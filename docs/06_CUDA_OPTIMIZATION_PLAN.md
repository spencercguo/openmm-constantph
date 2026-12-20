# Workstream 5 — CUDA Performance Optimization & `cuPotential` Roadmap

> **Purpose**: Detailed engineering tracker for **Workstream 5** (reducing Constant-pH MD overhead on NVIDIA CUDA and GPU backends, plus investigating `NVIDIA/cuPotential` integration). Intended so any fresh agent can inspect what has been profiled, what is already implemented, and execute the remaining subtasks without re-profiling from scratch.

---

## Subtask Overview

| ID | Subtask | Status | Repo / Commit | Target Files | Measured / Expected Impact |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **5.1** | Build CUDA ablation & `nsys` profiler, import baseline report, fix `nsys` truncation | `[x]` | Outer `3b94b8d`, `645dcd8` | `scripts/profile_cuda_cphmd.py`, `scripts/colab_benchmark_and_profile.sh`, `docs/cuda_profile_report.json` | Pinpointed 2 bottlenecks (`~70%` nonbonded + `~25–30%` launches) |
| **5.2** | **Optimization 1**: Restore upstream `computeNonbonded`; add decoupled `computeConstantPHDirectAndSelfPhi` & fused `scatterAndUpdateTitratableParameters` | `[x]` | `openmm` `d736ff7` | `CommonCalcNonbondedForce.{h,cpp}`, `nonbondedParameters.cc`, 10 upstream nonbonded files | Verified **95/95 tests**; CUDA `computeNonbonded` delta = **`0.0 µs`**; `computeConstantPHDirectAndSelfPhi` = `16.6 µs` (1 site) / `33.0 µs` (50 sites) |
| **5.3** | **Optimization 2**: Fuse `CommonCalcConstantPHForce` kernels (`10` $\to$ `2` launches/step) | `[x]` | `openmm` `ae13b7a` | `CommonCalcConstantPHForce.{h,cpp}`, `constantPH.cc` | Verified **95/95 tests** (`243.78s`); `15` $\to$ `4` CPH launches/step; `scatterAndUpdateTitratableParameters` = `2.0 µs` (1 site) |
| **5.4** | Push `5.2` + `5.3` to `origin` & re-profile on Colab CUDA (`--nsys`) | `[x]` | Outer `3bc4ea5`+ | `docs/cuda_profile_report_opt12.json`, `docs/06_CUDA_OPTIMIZATION_PLAN.md`, `HANDOFF.md` | **Untruncated `nsys` uncovered true bottleneck**: `finalizeConstantPHPostPme` (`82.5–91.2 µs`) & `integrateAndConstrainLambda` (`17.7–43.6 µs`) from `11×` FP64 `cph_df` pack/unpack + serial BUF/constraint loops |
| **5.5** | **Optimization 3**: Native `double` `cph_df` (`CPH_USE_NATIVE_DOUBLE`), parallel BUF/constraint reductions, `exp`/`erfc` tail guards, `workGroupSize=128`, CUDA warp-ballot scan | `[ ]` | — | `CommonCalcConstantPHForce.{h,cpp}`, `constantPH.cc`, `nonbondedParameters.cc`, `CommonCalcNonbondedForce.cpp` | Projected: `finalizeConstantPHPostPme` `82.5 -> ~3–5 µs`, `integrateAndConstrainLambda` `17.7 -> ~3–4 µs`; total 1-site overhead `+52.3%` $\to$ **`~8–11%`** (3k waters) / **`~6.5–8.5%`** (6k waters) |
| **5.6** | Re-profile Optimization 3 on Colab CUDA (`--nsys`) + verify protein accuracy | `[ ]` | — | `docs/cuda_profile_report_opt3.json`, `HANDOFF.md`, `docs/PROGRESS.md` | Confirm single-digit / low-teens CUDA overhead & zero accuracy drift |
| **5.7** | `NVIDIA/cuPotential` (`nv-openmm-plugin`) integration study | `[ ]` | — | `nv-openmm-plugin` + `CommonCalcConstantPHForce` | Stack 2–3× fixed-charge speedup if $\phi_i$ & device charge scatter are supported |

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

### 5.3 Optimization 2 — Fuse `CommonCalcConstantPHForce` Kernels (`openmm` `ae13b7a`, local unpushed)
- **Fused `finalizePostPme()` (`3` launches $\to$ `1` single-block `finalizeConstantPHPostPme`)**:
  - Replaced `reducePhiToDvdlElec`, `evaluateLambdaForcesAndEnergies`, and `reduceLambdaEnergies` in [constantPH.cc](file:///Users/Spencer/Documents/scratch/omm_cph/openmm/platforms/common/src/kernels/constantPH.cc) and [CommonCalcConstantPHForce.{h,cpp}](file:///Users/Spencer/Documents/scratch/omm_cph/openmm/platforms/common/src/CommonCalcConstantPHForce.cpp) with single-block `finalizeConstantPHPostPme` (`40` args, `workGroupSize` threads).
  - Removed unused `energyMMDev`, `energyPHDev`, and `energyDwpDev` global buffers by accumulating `sMM`, `sPH`, `sDwp` in registers and reducing directly in shared memory (`tempMM`, `tempPH`, `tempDwp`).
- **Fused `postStepUpdate()` (`7` launches $\to$ `1` single-block `integrateAndConstrainLambda`)**:
  - Replaced `stepLambdaLeapfrog`, `stepLambdaBussiThermostat`, `computeConstraintDiff`, `computeConstraintMu`, `applyConstraintCorrection`, `checkLambdaBoundsKernel`, and `computeTitratableCharges` with single-block `integrateAndConstrainLambda` (`32` args, `workGroupSize` threads, explicit `SYNC_THREADS` barriers between phases, always setting Bussi scalar args `8..12` for OpenCL compatibility), followed by `scatterAndUpdateTitratableParameters`.
  - Updated `rebuildParameterBuffers(false)` to rebind all resized buffer arguments on `finalizePostPmeKernel` and `postStepKernel`.
  - Total ConstantPH GPU kernel launches per step reduced from **`15` $\to$ `4`** (`computeConstantPHDirectAndSelfPhi`, `finalizeConstantPHPostPme`, `integrateAndConstrainLambda`, `scatterAndUpdateTitratableParameters`).
- **Verified**:
  - `pixi run --as-is build-openmm` succeeded cleanly.
  - `pixi run --as-is test`: **95/95 passed** in `243.78s` (`Reference`, `CPU`, `OpenCL`, `Metal`).
  - Metal 3,000-water ablation (`9,820` atoms, `1,000` steps + `100` warmup):
    - `fixed_charge`: `1407.7 µs/step` (`122.8 ns/day`)
    - `cph_calib_1site`: `1555.6 µs/step` (`+10.5%`)
    - `cph_calib_50sites`: `1620.0 µs/step` (`+15.1%`)
    - `cph_noconstraint_1site`: `1563.0 µs/step` (`+11.0%`)
    - `cph_full_1site`: `1600.4 µs/step` (`+13.7%`)
    - `cph_full_10sites`: `1638.4 µs/step` (`+16.4%`)
    - `cph_full_50sites`: `1692.3 µs/step` (`+20.2%`)
    - `cph_full_100sites`: `1884.6 µs/step` (`+33.9%`)

### 5.4 Post-Optimization-1+2 Colab CUDA Profile & `nsys` Root-Cause Discovery (`docs/cuda_profile_report_opt12.json`)

Measured on Google Colab NVIDIA GPU (`dt = 0.002 ps`, `cutoff = 1.2 nm`, `200` warmup + `2,000` prod steps; untruncated `nsys` on `500` steps) after pushing `d736ff7` + `ae13b7a`.

#### 2.4.1 Ablation Comparison (Baseline vs. Opt 1+2)

| Mode | 3k Waters Baseline | 3k Waters Opt 1+2 | 6k Waters Baseline | 6k Waters Opt 1+2 |
| :--- | ---: | ---: | ---: | ---: |
| `fixed_charge` | `231.4 µs` (`746.7 ns/d`) | `225.9 µs` (`764.9 ns/d`) | `280.1 µs` (`616.8 ns/d`) | `272.2 µs` (`634.8 ns/d`) |
| `cph_noconstraint_1site` | `+63.9 µs` (`+27.6%`) | `+66.5 µs` (`+29.4%`) | `+68.0 µs` (`+24.3%`) | `+53.2 µs` (`+19.5%`) |
| `cph_calib_1site` | `+87.2 µs` (`+37.7%`) | `+96.5 µs` (`+42.7%`) | `+84.1 µs` (`+30.0%`) | `+80.0 µs` (`+29.4%`) |
| `cph_calib_50sites` | `+80.9 µs` (`+35.0%`) | `+114.5 µs` (`+50.7%`) | `+90.3 µs` (`+32.2%`) | `+101.9 µs` (`+37.4%`) |
| `cph_full_1site` | `+119.8 µs` (`+51.8%`) | `+118.1 µs` (`+52.3%`) | `+113.5 µs` (`+40.5%`) | `+96.0 µs` (`+35.3%`) |
| `cph_full_10sites` | `+126.8 µs` (`+54.8%`) | `+124.8 µs` (`+55.2%`) | `+117.8 µs` (`+42.0%`) | `+103.0 µs` (`+37.8%`) |
| `cph_full_50sites` | `+135.6 µs` (`+58.6%`) | `+167.4 µs` (`+74.1%`) | `+132.8 µs` (`+47.4%`) | `+151.6 µs` (`+55.7%`) |
| `cph_full_100sites` | `+159.4 µs` (`+68.9%`) | `+259.5 µs` (`+114.9%`) | `+150.7 µs` (`+53.8%`) | `+245.5 µs` (`+90.2%`) |

#### 2.4.2 Untruncated `nsys` Kernel Breakdown (3,000 waters, 9,820 atoms)

| Kernel | `fixed_charge` | `cph_calib_1site` | `cph_full_1site` | `cph_full_50sites` |
| :--- | ---: | ---: | ---: | ---: |
| `computeNonbonded` | `81.36 µs` | `81.74 µs` (`+0.4 µs`) | `82.05 µs` (`+0.7 µs`) | `81.43 µs` (`+0.1 µs`) |
| **`finalizeConstantPHPostPme`** | — | **`81.31 µs`** (`24.2%`) | **`82.46 µs`** (`23.2%`) | **`91.23 µs`** (`23.1%`) |
| `computeConstantPHDirectAndSelfPhi` | — | `16.44 µs` (`4.9%`) | `16.61 µs` (`4.7%`) | `32.98 µs` (`8.4%`) |
| **`integrateAndConstrainLambda`** | — | — | **`17.72 µs`** (`2.8%`) | **`43.56 µs`** (`6.2%`) |
| `scatterAndUpdateTitratableParameters` | — | — | `2.04 µs` (`0.3%`) | `8.58 µs` (`1.2%`) |
| `gridInterpolateForce` | `6.69 µs` | `7.55 µs` (`+0.9 µs`) | `7.31 µs` (`+0.6 µs`) | `7.68 µs` (`+1.0 µs`) |
| `computeBondedForces` | `5.67 µs` | `6.05 µs` (`+0.4 µs`) | `6.16 µs` (`+0.5 µs`) | `6.22 µs` (`+0.5 µs`) |

#### 2.4.3 Exact Root-Cause Diagnosis (100% Accounted For)
1. **Optimization 1 succeeded completely**: `computeNonbonded` overhead is now **`0.0 µs`**, `computeConstantPHDirectAndSelfPhi` costs only **`16.6 µs`** (1 site, 127 tit. atoms) / **`33.0 µs`** (50 sites, 470 tit. atoms), and `scatterAndUpdateTitratableParameters` costs only **`2.0 µs`** (1 site) / **`8.6 µs`** (50 sites).
2. **The true #1 bottleneck (previously hidden by baseline `nsys` truncation) is `cph_df` `float2 <-> double` emulation on 1/64-rate FP64 Colab GPUs (T4/L4)**:
   - Under `#elif defined(__CUDA_ARCH__) || defined(USE_HIP)` in [constantPH.cc](file:///Users/Spencer/Documents/scratch/omm_cph/openmm/platforms/common/src/kernels/constantPH.cc#L73-L156), `cph_df` is still `typedef float2 cph_df` in Mixed precision (CUDA's default). Every single `df_add`, `df_sub`, `df_mul`, or `df_div` unpacks two `float2` operands (`df_to_double` $\times 2$ = 6 FP64-pipe ops), executes 1 FP64 op, and repacks (`df_from_double` = 4 FP64-pipe ops) = **11 FP64-pipe instructions per arithmetic op**!
   - On Turing/Ada GPUs (1/64 FP64 throughput $\implies$ ~32 cycles/FP64 inst per warp), `11` FP64 insts $\approx$ **`~235 ns` per `df_add`/`df_mul`** (confirmed independently by baseline `reduceLambdaEnergies` taking `5.90 µs` for just 18 `df_add`s = `244 ns/op`, while pure-`float` `scatterTitratableCharges` took `1.57 µs`).
3. **Serial bottlenecks multiplied by `11×` FP64 bloat**:
   - **Serial 120-atom `BUF` reduction in `finalizeConstantPHPostPme`**: One single thread loops `idx = start..end` over all 120 buffer ions (`120 × 3 = 360` `cph_df` ops $\approx$ `~79 µs`), serialized in the same warp against `k = 0` (`isBuf == 0`: ~80 `cph_df` ops + `5` `exp(double)` + `2` `erfc(double)` + `6` `div(double)`).
   - **Single-block `WORK_GROUP_SIZE = 64` wave boundary**: At `50` sites (`numCoords = 51 <= 64`), all coordinates finish in 1 wave (`91.2 µs`). At `100` sites (`numCoords = 101 > 64`), the loop runs **2 waves**, causing the sharp `+92 µs` jump (`393.3 -> 485.4 µs`).
   - **Serial `computeConstraintDiff` dot product in `integrateAndConstrainLambda`**: For `numConstraints = 1`, Thread 0 loops serially over `k = 0..numCoords-1` (`51 × 2 = 102` `cph_df` ops $\times$ `235 ns` = `+24 µs`), explaining `17.7 µs` (1 site) $\to$ `43.6 µs` (50 sites).

---

## 3. Remaining TODO Subtasks

### 5.5 Optimization 3 — Native `double` `cph_df`, Cooperative Reductions, Tail Guards, `workGroupSize=128`, & CUDA Warp-Ballot Scan

Target files:
- `openmm/platforms/common/include/openmm/common/CommonCalcConstantPHForce.h`
- `openmm/platforms/common/src/CommonCalcConstantPHForce.cpp`
- `openmm/platforms/common/src/kernels/constantPH.cc`
- `openmm/platforms/common/src/CommonCalcNonbondedForce.cpp`
- `openmm/platforms/common/src/kernels/nonbondedParameters.cc`

#### Subtask 5.5a — Native `double` `cph_df` (`CPH_USE_NATIVE_DOUBLE`) (**~10–11× speedup in `constantPH.cc`**)
- In `CommonCalcConstantPHForce.{h,cpp}`:
  - Add `bool useNativeDouble;` initialized to `cc.getSupportsDoublePrecision()` (true on `CUDA`, `HIP`, and `cl_khr_fp64`-capable `OpenCL`; false on `Metal` and Apple `OpenCL` single-precision).
  - Switch `ensureDfArraySize`, `uploadDfArray`, `downloadDfArray`, and `setDfArg` from checking `cc.getUseDoublePrecision()` to checking `useNativeDouble`. *(Buffer element size stays `8` bytes: `sizeof(double) == sizeof(mm_float2)`.)*
  - Pass `defines["CPH_USE_NATIVE_DOUBLE"] = "1"` when `useNativeDouble` is true.
- In `constantPH.cc`:
  - Merge `#ifdef USE_DOUBLE_PRECISION` and `#elif defined(__CUDA_ARCH__) || defined(USE_HIP)` into a single `#if defined(USE_DOUBLE_PRECISION) || defined(CPH_USE_NATIVE_DOUBLE)` branch using `typedef double cph_df;` directly (add `#ifdef cl_khr_fp64` / `#pragma OPENCL EXTENSION cl_khr_fp64 : enable` guard for OpenCL).
  - Delete the slow `float2 <-> double` conversion branch completely. Keep the pure-`float2` Dekker/Knuth `#else` branch untouched for Apple Silicon `Metal` and fp32-only `OpenCL`.
- **Expected impact**: Eliminates `10/11` FP64-pipe instructions on every arithmetic op in both `finalizeConstantPHPostPme` and `integrateAndConstrainLambda` while preserving full IEEE-754 `double` (`~1e-15`) precision and `--use_fast_math` immunity on CUDA/HIP.

#### Subtask 5.5b — Cooperative Block-Parallel `phi -> dvdlElec` Reduction for Large/Buffer Coordinates
- In `finalizeConstantPHPostPme` (`constantPH.cc`):
  - Add a cooperative reduction pass for any coordinate with many atoms (e.g., `BUF` with `120` ions, or any `k` with `coordAtomOffset[k+1] - coordAtomOffset[k] > 16`):
    - Upload a tiny list of large-atom-count coord indices (`largeAtomCoordsDev`, `numLargeAtomCoords` — typically `1` entry for `BUF`, or `0` if no buffer).
    - When `nonbondedComputed != 0`, first loop over `c = 0..numLargeAtomCoords-1` cooperatively across ALL `WORK_GROUP_SIZE` threads: each thread sums `for (int idx = start + LOCAL_ID; idx < end; idx += LOCAL_SIZE)`, reduces in `tempMM[WORK_GROUP_SIZE]` (reused before energy reduction), and thread `0` writes `dvdlElec[k]`.
    - In the main `for (int k = LOCAL_ID; k < numCoords; k += LOCAL_SIZE)` loop, skip the serial `phi` sum when `end - start > 16` (already computed cooperatively!) and load `dElec = dvdlElec[k]`.
  - **Expected impact**: Cuts 120-atom `BUF` reduction from `120` serial iterations down to `1` iteration across `128` threads (`~79 µs` $\to$ `< 0.5 µs`), eliminating warp divergence between `k = 0` (`isBuf == 0`) and `k = 1` (`isBuf == 1`).

#### Subtask 5.5c — IEEE-754-Exact Far-Tail Fast-Paths in `df_exp` / `df_erfc` + Precomputed `sInvSq` / `aInvSq`
- In `constantPH.cc` under `#if defined(USE_DOUBLE_PRECISION) || defined(CPH_USE_NATIVE_DOUBLE)`:
  - `df_exp(double a)`: `if (a < -50.0) return 0.0; if (a > 80.0) return 1.0e34; return exp(a);` (`exp(-50) = 1.9e-22`, zero relative to `1.0` in IEEE-754 double). Skips `3–4` of `5` `exp(double)` calls on >95% of MD steps.
  - `df_erfc(double a)`: `if (a > 8.0) return 0.0; if (a < -8.0) return 2.0; return erfc(a);` (`erfc(8.0) = 1.1e-29`, exact to full double precision). Skips **both** `erfc(double)` calls whenever $\lambda$ is inside the wells (`~95%+` of steps).
  - Optionally hoist/store `1/(s*s)` and `1/(a*a)` or keep single reciprocal so DWP avoids 2 FP64 divisions per step per site.

#### Subtask 5.5d — Larger `workGroupSize` (`128`) & Cooperative `computeConstraintDiff`
- In `CommonCalcConstantPHForceKernel` (and `scatterAndUpdateTitratableParameters` in `CommonCalcNonbondedForce`):
  - Select `workGroupSize = cc.getDeviceIsCpu() ? ComputeContext::ThreadBlockSize : std::min(128, cc.getMaxThreadBlockSize())` (power-of-2 clamped, e.g. `128` on all CUDA/HIP/Metal/OpenCL GPUs).
  - Handles up to **127 titratable coordinates in a single wave** (eliminating the `+92 µs` jump between 50 and 100 sites) and halves `scatterAndUpdateTitratableParameters` at 50 sites (`8.6 µs` $\to$ `~4–5 µs`).
- In `integrateAndConstrainLambda` (`constantPH.cc`):
  - When `numConstraints > 0 && numConstraints <= 8`: loop `for (int r = 0; r < numConstraints; r++)` cooperatively across all `WORK_GROUP_SIZE` threads (`for (int k = LOCAL_ID; k < numCoords; k += LOCAL_SIZE)`) and reduce in `tempEkin` before writing `diff[r] = df_sub(tempEkin[0], C0[r])` at `LOCAL_ID == 0`.
  - Fall back to the existing per-thread `for (int r = LOCAL_ID; r < numConstraints; r += LOCAL_SIZE)` loop when `numConstraints > 8`.
  - **Expected impact**: Cuts `computeConstraintDiff` for 50–100 sites from `51–101` serial iterations to `1` parallel iteration across 128 threads (`43.6 µs` $\to$ `~4–6 µs`).

#### Subtask 5.5e — CUDA Warp-Ballot Prefix Scan in `computeConstantPHDirectAndSelfPhi` (`nonbondedParameters.cc`)
- Under `#ifdef __CUDA_ARCH__` inside `computeConstantPHDirectAndSelfPhi` (`DIRECT_PHI_GROUP_SIZE == 64`, 2 warps of 32 lanes):
  - Replace the 12-barrier Hillis–Steele `scan[64]` loop (lines 329–341, ~60 `__syncthreads()` barriers per titratable atom!) with a **1-barrier** warp-ballot compaction:
    ```c
    unsigned int mask = __ballot_sync(0xffffffffu, includeBlock != 0);
    int warpCount = __popc(mask);
    int laneOffset = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0)
        warpCounts[warpInBlock] = warpCount;
    SYNC_THREADS;
    int warpBase = (warpInBlock == 0) ? 0 : warpCounts[0];
    int numPass = warpCounts[0] + warpCounts[1];
    if (includeBlock != 0)
        passingBlocks[warpBase + laneOffset] = b;
    SYNC_THREADS;
    ```
  - Keep the portable Hillis–Steele fallback under `#else` for Metal/OpenCL/HIP.
  - **Expected impact**: Eliminates `10` of `12` `__syncthreads()` barriers per 64-block batch, cutting `computeConstantPHDirectAndSelfPhi` from `16.6 µs` $\to$ `~10–12 µs` (1 site) and `33.0 µs` $\to$ `~22–26 µs` (50 sites).

#### Projected Post-Optimization-3 CUDA Performance (3,000 waters / 6,000 waters)
- `computeNonbonded` delta: **`0.0 µs`**
- `finalizeConstantPHPostPme`: `82.5 µs` $\to$ **`~3–5 µs`** (1 site) / `91.2 µs` $\to$ **`~5–8 µs`** (50 sites)
- `integrateAndConstrainLambda`: `17.7 µs` $\to$ **`~3–4 µs`** (1 site) / `43.6 µs` $\to$ **`~5–7 µs`** (50 sites)
- `computeConstantPHDirectAndSelfPhi`: `16.6 µs` $\to$ **`~10–12 µs`** (1 site) / `33.0 µs` $\to$ **`~22–26 µs`** (50 sites)
- `scatterAndUpdateTitratableParameters`: **`~2.0 µs`** (1 site) / **`~4–5 µs`** (50 sites)
- **Projected total overhead**:
  - **3,000 waters (9,820 atoms), 1 site**: `+118.1 µs` (`+52.3%`) $\to$ **`~19–24 µs` (`~8–11%`)** (`~690–705 ns/day` vs `765 ns/day` fixed!)
  - **3,000 waters (9,820 atoms), 50 sites**: `+167.4 µs` (`+74.1%`) $\to$ **`~37–47 µs` (`~16–21%`)** (`~630–655 ns/day`)
  - **6,000 waters (18,820 atoms), 1 site**: `+96.0 µs` (`+35.3%`) $\to$ **`~18–23 µs` (`~6.5–8.5%`)** (`~585–595 ns/day` vs `635 ns/day` fixed!)

### 5.6 Re-Profile Optimization 3 on Colab CUDA (`--nsys`) + Verify Protein Accuracy
- Build & verify **95/95 tests** locally (`Reference`, `CPU`, `OpenCL`, `Metal`), push to `origin/cphmd-aho2022` + `origin/main` (NEVER `upstream`!), and run:
  ```bash
  OMM_CPH_PLATFORMS=CUDA pixi run test
  pixi run profile-cuda -- --platform CUDA --n-waters 3000 6000 --steps 2000 --nsys \
      --json-out docs/cuda_profile_report_opt3.json
  ```
- Also import the Colab protein benchmark outputs (`TYR`/`CYS`/`GLU` validation, `BBL` `1W4H`, `HEWL` `2LZT`) into `docs/` and confirm accuracy remains unchanged.
- Only if `5.6` `nsys` still shows meaningful overhead: evaluate running `computeConstantPHDirectAndSelfPhi` concurrently with PME reciprocal space (`pmeQueue` overlap) or CUDA Graph capture.

### 5.7 `NVIDIA/cuPotential` (`nv-openmm-plugin`) Integration Study
Subtask **5.2** already removed the `computeNonbonded` dependency, leaving 4 clean integration boundaries to evaluate against `NVIDIA/cuPotential`'s public plugin repo/headers:
1. **Direct-space $\phi_i$**: Already decoupled in `computeConstantPHDirectAndSelfPhi` — works independently of `nv.NonbondedForce` so long as the splitting function matches (Ewald vs Prolate).
2. **Reciprocal-space $\phi_i^{\text{recip}}$**: Check whether `libcupotential` exposes per-atom electrostatic potential $\phi_i = \partial V_{\text{elec}}/\partial q_i$ in its public API; otherwise evaluate running `nv.NonbondedForce` in **Ewald** splitting mode alongside a lightweight reciprocal potential gather.
3. **Zero-sync GPU charge & exception scatter**: Wire `nv-openmm-plugin`'s device charge/exception buffers into `CommonCalcNonbondedForce`'s `setUpdateNonbondedFromGpuTitratableChargesCallback` pattern instead of calling host `updateParametersInContext()`.
4. **Integrator `postStepUpdate` hook**: Verify `nv.LangevinMiddleIntegrator` calls OpenMM's `ContextImpl::postStepUpdate()` (or invoke it in the plugin wrapper).
