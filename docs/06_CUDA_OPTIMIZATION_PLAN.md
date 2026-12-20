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
| **5.5** | **Optimization 3**: Native `double` `cph_df` (`CPH_USE_NATIVE_DOUBLE`), parallel BUF/constraint reductions, `exp`/`erfc` tail guards, `workGroupSize=128`, CUDA warp-ballot scan | `[x]` | `openmm` `e58abd5` | `CommonCalcConstantPHForce.{h,cpp}`, `constantPH.cc`, `CommonCalcNonbondedForce.{h,cpp}`, `nonbondedParameters.cc` | Verified **all CUDA tests** + **95/95 local**; CUDA `+52.3%` $\to$ **`+16.2%`** (3k waters), `+35.3%` $\to$ **`+13.1%`** (6k waters) |
| **5.6** | Re-profile Optimization 3 on Colab CUDA (`--nsys`) & diagnose remaining bottlenecks | `[x]` | Outer `4f5e356` | `docs/cuda_profile_report_opt3.json`, `docs/06_CUDA_OPTIMIZATION_PLAN.md`, `HANDOFF.md`, `docs/PROGRESS.md` | Overhead cut **~3× vs baseline** (`-69%` delta): `finalize` `6.8×` faster (`12.1 µs`), `integrate` `3.0–5.9×` faster (`6.0–7.4 µs`), `computeNonbonded` `0.0 µs` delta |
| **5.7** | **Optimization 4**: Warp-per-atom zero-barrier `computeConstantPHDirectAndSelfPhi` (`CPH_USE_CUDA_WARP_PHI`, adaptive 32/64/128/256 block size, `real phiAcc`), adaptive multi-warp-per-atom (`CPH_WARPS_PER_ATOM_SHIFT` in `[0, 3]`), zero-division `poly1DEnergyCoeffs` + `invLambdaMass` + `coordInvBufferMult`, and 1-barrier CUDA warp-shuffle reductions (`df_reduce_block`) | `[x]` | `openmm` `0950088`, `fa13852`, `5278ce7` | `CommonCalcConstantPHForce.{h,cpp}`, `constantPH.cc`, `CommonCalcNonbondedForce.{h,cpp}`, `nonbondedParameters.cc` | Verified **95/95 tests** (`236.24s` Opt 4, `237.25s` post-merge), cross-checks (`dE0_lam <= 1.36e-12`, `max_dLam10 <= 1.12e-8`), Metal 3k `cph_full_1site` `+12.7%` $\to$ **`+10.7%`** |
| **5.8** | Re-profile Optimization 4 + multi-warp direct $\phi_i$ on Colab CUDA (`--nsys`) *(protein benchmark import tracked under Workstream 4)* | `[x]` | Outer `ba78f91`+ | `docs/cuda_profile_report_opt4.json`, `docs/06_CUDA_OPTIMIZATION_PLAN.md`, `HANDOFF.md`, `docs/PROGRESS.md` | **4×–4.5× lower delta vs baseline (`-75%` to `-78%`)**: `+12.0%` 3k / `+10.4%` 6k (1-site), `+8.7%`/`+7.1%` calib, `+13.9%`/`+14.9%` 50-site, `computeNonbonded` `0.0 µs` delta |
| **5.9** | `NVIDIA/cuPotential` (`nv-openmm-plugin`) integration study | `[ ]` | — | `nv-openmm-plugin` + `CommonCalcConstantPHForce` | Stack 2–3× fixed-charge speedup if $\phi_i$ & device charge scatter are supported |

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

### 5.5 Optimization 3 — Native `double` `cph_df`, Cooperative Reductions, Tail Guards, `workGroupSize=128`, & CUDA Warp-Ballot Scan (`openmm` `e58abd5`, Completed & Verified Locally)

- **Implemented (`5.5a`–`5.5e`)** in [CommonCalcConstantPHForce.{h,cpp}](file:///Users/Spencer/Documents/scratch/omm_cph/openmm/platforms/common/src/CommonCalcConstantPHForce.cpp), [constantPH.cc](file:///Users/Spencer/Documents/scratch/omm_cph/openmm/platforms/common/src/kernels/constantPH.cc), [CommonCalcNonbondedForce.{h,cpp}](file:///Users/Spencer/Documents/scratch/omm_cph/openmm/platforms/common/src/CommonCalcNonbondedForce.cpp), and [nonbondedParameters.cc](file:///Users/Spencer/Documents/scratch/omm_cph/openmm/platforms/common/src/kernels/nonbondedParameters.cc):
  - **5.5a**: Enabled native `double` `cph_df` (`CPH_USE_NATIVE_DOUBLE`, with `#ifdef cl_khr_fp64` pragma for OpenCL) whenever `cc.getSupportsDoublePrecision()` is true (CUDA/HIP/fp64-OpenCL), deleting the `11`-FP64-inst/op `float2 <-> double` pack/unpack branch while keeping pure-`float2` Dekker/Knuth for Metal and fp32-only OpenCL.
  - **5.5b**: Added `largeAtomCoordsDev` / `numLargeAtomCoords` (`LargeCoordAtomThreshold = 16`) and a cooperative block-parallel halving-tree `phi -> dvdlElec` reduction pass in `finalizeConstantPHPostPme` for large/buffer coordinates (e.g. 120 `BUF` ions), also converting all shared-memory reductions in `constantPH.cc` and `nonbondedParameters.cc` to conflict-free halving trees.
  - **5.5c**: Added IEEE-754-exact far-tail fast-paths in `df_exp` (`a < -50.0 -> 0.0`, `a > 80.0 -> 1.0e34`) and `df_erfc` (`a > 8.0 -> 0.0`, `a < -8.0 -> 2.0`), stored precomputed `1/s^2` and `1/a^2` in unused `dwpParams` slots 2–3, and replaced duplicate `df_div` calls in pH and leapfrog sections.
  - **5.5d**: Raised GPU `workGroupSize` (and `scatterWorkGroupSize` / `SCATTER_GROUP_SIZE` in `scatterAndUpdateTitratableParameters`) to power-of-2 clamped `min(128, cc.getMaxThreadBlockSize())` (handling up to 127 coords in 1 wave), and added cooperative block-parallel `computeConstraintDiff` for `numConstraints <= 8`.
  - **5.5e**: Under `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700` in `computeConstantPHDirectAndSelfPhi`, replaced the 12-barrier Hillis–Steele `scan` with 1-barrier `__ballot_sync` + `__popc` compaction (plus `numPass > 0` skip) and replaced the 6-barrier `tempPhi` reduction with warp-level `__shfl_down_sync` + 1 barrier.
- **Verified Locally**:
  - `pixi run --as-is build-openmm` succeeded cleanly.
  - `pixi run --as-is test`: **95/95 passed** in `236.15s` (`Reference`, `CPU`, `OpenCL`, `Metal`).
  - Deterministic 10-step accuracy cross-checks against `Reference`:
    - 100 1D sites + 2 3-state `HIS` + 120 `BUF` (107 coords, 3 constraints): `OpenCL` `max_dE = 8.24e-13`, `max_dLam10 = 4.15e-08`; `Metal` `max_dE = 8.24e-13`, `max_dLam10 = 4.14e-08`.
    - 20 1D sites + 10 3-state `HIS` + 40 `BUF` (11 constraints hitting `numConstraints > 8` fallback + mid-run `updateParametersInContext` pH switch): `OpenCL` `max_dLam10 = 6.00e-08`, `Metal` `max_dLam10 = 6.00e-08`.
  - Metal 3,000-water ablation (`9,820` atoms, `1,000` steps + `100` warmup):
    - `fixed_charge`: `1418.0 µs/step` (`121.9 ns/day`)
    - `cph_calib_1site`: `1523.3 µs/step` (`+7.4%`, down from `+10.5%` in Opt 2)
    - `cph_calib_50sites`: `1587.7 µs/step` (`+12.0%`, down from `+15.1%`)
    - `cph_noconstraint_1site`: `1567.8 µs/step` (`+10.6%`)
    - `cph_full_1site`: `1598.6 µs/step` (`+12.7%`, down from `+13.7%`)
    - `cph_full_10sites`: `1613.2 µs/step` (`+13.8%`, down from `+16.4%`)
    - `cph_full_50sites`: `1687.9 µs/step` (`+19.0%`, down from `+20.2%`)
    - `cph_full_100sites`: `1746.3 µs/step` (`+23.2%`, down from `+33.9%`, `-138 µs` from `workGroupSize=128`!)

### 5.6 Post-Optimization-3 Colab CUDA Profile & Diagnosis (`docs/cuda_profile_report_opt3.json`)

Measured on Google Colab NVIDIA GPU (`dt = 0.002 ps`, `cutoff = 1.2 nm`, `200` warmup + `2,000` prod steps; untruncated `nsys` on `500` steps) after pushing `openmm` `e58abd5`. **All CUDA tests passed.**

#### 2.6.1 Ablation Comparison (Baseline vs. Opt 1+2 vs. Opt 3)

**3,000 waters (9,820 atoms)**

| Mode | Baseline | Opt 1+2 | Opt 3 (`e58abd5`) |
| :--- | ---: | ---: | ---: |
| `fixed_charge` | `231.4 µs` (`746.7 ns/d`) | `225.9 µs` (`764.9 ns/d`) | `226.2 µs` (`764.0 ns/d`) |
| `cph_calib_1site` | `+87.2 µs` (`+37.7%`) | `+96.5 µs` (`+42.7%`) | **`+27.7 µs` (`+12.2%`, `680.6 ns/d`)** |
| `cph_calib_50sites` | `+80.9 µs` (`+35.0%`) | `+114.5 µs` (`+50.7%`) | **`+34.3 µs` (`+15.2%`, `663.3 ns/d`)** |
| `cph_noconstraint_1site` | `+63.9 µs` (`+27.6%`) | `+66.5 µs` (`+29.4%`) | **`+33.2 µs` (`+14.7%`, `666.1 ns/d`)** |
| `cph_full_1site` | `+119.8 µs` (`+51.8%`) | `+118.1 µs` (`+52.3%`) | **`+36.7 µs` (`+16.2%`, `657.4 ns/d`)** (`-69%` delta vs baseline) |
| `cph_full_10sites` | `+126.8 µs` (`+54.8%`) | `+124.8 µs` (`+55.2%`) | **`+38.3 µs` (`+17.0%`, `653.3 ns/d`)** |
| `cph_full_50sites` | `+135.6 µs` (`+58.6%`) | `+167.4 µs` (`+74.1%`) | **`+47.2 µs` (`+20.9%`, `632.1 ns/d`)** |
| `cph_full_100sites` | `+159.4 µs` (`+68.9%`) | `+259.5 µs` (`+114.9%`) | **`+77.4 µs` (`+34.2%`, `569.3 ns/d`)** |

**6,000 waters (18,820 atoms)**

| Mode | Baseline | Opt 1+2 | Opt 3 (`e58abd5`) |
| :--- | ---: | ---: | ---: |
| `fixed_charge` | `280.1 µs` (`616.8 ns/d`) | `272.2 µs` (`634.8 ns/d`) | `271.7 µs` (`636.0 ns/d`) |
| `cph_calib_1site` | `+84.1 µs` (`+30.0%`) | `+80.0 µs` (`+29.4%`) | **`+27.4 µs` (`+10.1%`, `577.8 ns/d`)** |
| `cph_calib_50sites` | `+90.3 µs` (`+32.2%`) | `+101.9 µs` (`+37.4%`) | **`+43.5 µs` (`+16.0%`, `548.3 ns/d`)** |
| `cph_noconstraint_1site` | `+68.0 µs` (`+24.3%`) | `+53.2 µs` (`+19.5%`) | **`+31.8 µs` (`+11.7%`, `569.3 ns/d`)** |
| `cph_full_1site` | `+113.5 µs` (`+40.5%`) | `+96.0 µs` (`+35.3%`) | **`+35.5 µs` (`+13.1%`, `562.4 ns/d`)** (`-69%` delta vs baseline) |
| `cph_full_10sites` | `+117.8 µs` (`+42.0%`) | `+103.0 µs` (`+37.8%`) | **`+40.3 µs` (`+14.8%`, `553.9 ns/d`)** |
| `cph_full_50sites` | `+132.8 µs` (`+47.4%`) | `+151.6 µs` (`+55.7%`) | **`+56.6 µs` (`+20.8%`, `526.4 ns/d`)** |
| `cph_full_100sites` | `+150.7 µs` (`+53.8%`) | `+245.5 µs` (`+90.2%`) | **`+82.7 µs` (`+30.4%`, `487.6 ns/d`)** |

#### 2.6.2 Untruncated `nsys` Kernel Breakdown (3,000 waters, Opt 1+2 vs. Opt 3)

| Kernel | Opt 1+2 (`1` site) | Opt 3 (`1` site) | Opt 1+2 (`50` sites) | Opt 3 (`50` sites) |
| :--- | ---: | ---: | ---: | ---: |
| `computeNonbonded` | `82.05 µs` | `81.20 µs` (`0.0 µs` vs `82.71 µs` fixed) | `81.43 µs` | `80.58 µs` (`0.0 µs` delta) |
| `finalizeConstantPHPostPme` | `82.46 µs` | **`12.14 µs`** (`11.37 µs` calib, **6.8× faster**) | `91.23 µs` | **`13.97 µs`** (**6.5× faster**) |
| `integrateAndConstrainLambda` | `17.72 µs` | **`5.97 µs`** (**3.0× faster**) | `43.56 µs` | **`7.40 µs`** (**5.9× faster**) |
| `computeConstantPHDirectAndSelfPhi` | `16.61 µs` | **`15.07 µs`** | `32.98 µs` | **`30.82 µs`** |
| `scatterAndUpdateTitratableParameters` | `2.04 µs` | **`1.91 µs`** | `8.58 µs` | **`5.44 µs`** |
| `gridInterpolateForce` | `7.31 µs` | `7.63 µs` (`+1.2 µs` vs `6.42 µs` fixed) | `7.68 µs` | `7.64 µs` |
| **Total GPU CPH kernels** | `118.8 µs` | **`35.1 µs`** (**3.4× faster**) | `176.4 µs` | **`57.6 µs`** (**3.1× faster**) |

#### 2.6.3 Remaining Bottlenecks Targeted by Optimization 4
1. **`computeConstantPHDirectAndSelfPhi` (`15.1 µs` 1-site / `30.8 µs` 50-site / `~60 µs` 100-site)**: Uses 64-thread blocks (1 atom/block) that hit OpenMM's `numThreadBlocks = 240` cap on T4 (1 wave at 1–10 sites, 2 waves at 50 sites, 4 waves at 100 sites), uses shared-memory `passingBlocks` + `__syncthreads()`, and accumulates `mixed` (`double`) in the inner pair loop on 1/64-rate FP64 GPUs.
2. **`finalizeConstantPHPostPme` (`12.1 µs` 1-site / `14.0 µs` 50-site)**: Executes 6 `div.rn.f64` calls per site in the `poly1D` energy loop (`~3.5–4.5 µs` on 1/64-rate FP64 GPUs) plus two 7-barrier shared-memory reductions (`~2 µs`).
3. **`integrateAndConstrainLambda` (`6.0 µs` 1-site / `7.4 µs` 50-site)**: Executes `1.0 / lambdaMass` and `1.0 / mDf` (`div.rn.f64`, `~1.4 µs`) on GPU plus two 7-barrier shared-memory reductions (`~1.0–1.5 µs`).

---

### 5.7 Optimization 4 — Zero-Division Polynomials/Mass, 1-Barrier Warp-Shuffle Reductions, & Multi-Warp Direct $\phi_i$ (`openmm` `0950088`, merge `fa13852`, multi-warp `5278ce7`)

- **Implemented (`5.7a`–`5.7d`)** in [CommonCalcConstantPHForce.{h,cpp}](file:///Users/Spencer/Documents/scratch/omm_cph/openmm/platforms/common/src/CommonCalcConstantPHForce.cpp), [constantPH.cc](file:///Users/Spencer/Documents/scratch/omm_cph/openmm/platforms/common/src/kernels/constantPH.cc), [CommonCalcNonbondedForce.{h,cpp}](file:///Users/Spencer/Documents/scratch/omm_cph/openmm/platforms/common/src/CommonCalcNonbondedForce.cpp), and [nonbondedParameters.cc](file:///Users/Spencer/Documents/scratch/omm_cph/openmm/platforms/common/src/kernels/nonbondedParameters.cc):
  - **5.7a**: Added `poly1DEnergyCoeffsDev` (arg `42` on `finalizePostPmeKernel`) and `coordInvBufferMultDev` (arg `33` on `postStepKernel`) plus scalar `invLambdaMass = 1.0 / lambdaMass` (arg `32` on `postStepKernel`), updated `rebuildParameterBuffers(false)` to rebind args `42` and `33` on resize, replaced 1D polynomial energy division loop with fused zero-division Horner evaluation, and removed `1.0 / lambdaMass` and `1.0 / mDf` divisions from `integrateAndConstrainLambda`.
  - **5.7b**: Added `df_reduce_block(cph_df val, LOCAL_ARG cph_df* temp, int localId)` in `constantPH.cc` (1-barrier SM >= 7.0 CUDA `__shfl_down_sync` reduction with explicit `localId` for Metal compatibility and portable halving-tree fallback). Used it for Phase 0 `BUF`, Bussi `tempEkin`, and `computeConstraintDiff` (`numConstraints <= 8`), plus a combined 1-barrier warp-shuffle reduction for `sMM`/`sPH`/`sDwp` at the end of `finalizeConstantPHPostPme` and a 1-barrier warp-shuffle `sumQ` reduction in `scatterAndUpdateTitratableParameters`.
  - **5.7c**: Added `useCudaWarpDirectPhi` / `CPH_USE_CUDA_WARP_PHI` in `CommonCalcNonbondedForce.{h,cpp}` and a zero-shared-memory, zero-`SYNC_THREADS` warp-per-atom branch in `computeConstantPHDirectAndSelfPhi` (`__ballot_sync` / `__ffs` block culling, adaptive `32`/`64`/`128`/`256` block size) with portable 64-thread `#else` branch for `OpenCL`/`Metal`/`HIP`.
  - **5.7d**: Switched direct-space inner-loop accumulation to `real phiAcc` (`LOCAL real tempPhi` on non-CUDA `#else` branch) and factored `ONE_4PI_EPS0` out of pair and scaled-1-4 loops, multiplying once in `mixed` precision at lane/tid `0`.
- **Synced with `upstream/master` (`478b78e -> efdc5bd`, 32 commits)**: Fast-forwarded local/origin `master` to `efdc5bd` and merged into `cphmd-aho2022` as `fa13852` (resolved 2 minor conflicts: kept `addConstantPHEwaldEnergyKernel` + `if (useCpuPme && pmeio != NULL)` in `CommonCalcNonbondedForce.cpp`, and kept `data.exclusions` + `electrostaticPotentialPtr` in `CpuKernels.cpp`). Pushed `master` and `cphmd-aho2022` to `origin`.
- **Adaptive multi-warp-per-atom direct $\phi_i$ (`openmm` `5278ce7`) & benchmark stabilization (outer `ba78f91`)**: Extended `CPH_USE_CUDA_WARP_PHI` with adaptive multi-warp-per-atom (`CPH_WARPS_PER_ATOM_SHIFT` in `[0, 3]`, zero-barrier/zero-shared-memory partial `ATOMIC_ADD`) to restore SM occupancy at low titratable-atom counts while preserving the 1-warp/atom fast path at 50–100 sites. Outer `ba78f91` stabilized the synthetic benchmark box geometry and minimization (`calibrationMode=True`, 250 steps) so 6,000-water boxes run cleanly without NaN.
- **Verified Locally**:
  - `pixi run --as-is build-openmm` succeeded cleanly both pre-merge (Opt 4) and post-merge (`290/290` targets in `54s`).
  - `pixi run --as-is test`: **95/95 passed** in `236.24s` (Opt 4 `0950088`) and **95/95 passed** in `237.25s` (merged `fa13852`) across `Reference`, `CPU`, `OpenCL`, `Metal`.
  - Deterministic 10-step accuracy cross-checks against `Reference` (`fa13852`):
    - Case A (`100` 1D + `2` 3-state `HIS` + `120` `BUF`, `107` coords, `3` constraints): `OpenCL` `dE0_lam = 6.253e-13`, `dE10_lam = 3.151e-07`, `max_dLam10 = 1.103e-08`; `Metal` `dE0_lam = 6.253e-13`, `dE10_lam = 3.260e-07`, `max_dLam10 = 1.116e-08`.
    - Case B (`20` 1D + `10` 3-state `HIS` + `40` `BUF`, `51` coords, `11` constraints hitting `numConstraints > 8` fallback + mid-run `updateParametersInContext` pH & polynomial coefficient switch): `OpenCL` `dE0_lam = 1.364e-12`, `dE10_lam = 2.411e-08`, `max_dLam10 = 9.071e-09`; `Metal` `dE0_lam = 1.364e-12`, `dE10_lam = 1.824e-08`, `max_dLam10 = 8.932e-09`.
  - Metal 3,000-water ablation (`9,820` atoms, `1,000` steps + `100` warmup, `fa13852`):
    - `fixed_charge`: `1388.2 µs/step` (`124.5 ns/day`) [Opt 3: `1418.0 µs`]
    - `cph_calib_1site`: `1492.8 µs/step` (`+7.5%`, `+104.6 µs`) [Opt 3: `+7.4%`]
    - `cph_calib_50sites`: `1565.0 µs/step` (`+12.7%`, `+176.8 µs`) [Opt 3: `+12.0%`]
    - `cph_noconstraint_1site`: `1532.6 µs/step` (`+10.4%`) [Opt 3: `+10.6%`]
    - `cph_full_1site`: `1537.0 µs/step` (`+10.7%`, `+148.8 µs`) [Opt 3: `+12.7%`, **-2.0% better**]
    - `cph_full_10sites`: `1564.1 µs/step` (`+12.7%`) [Opt 3: `+13.8%`]
    - `cph_full_50sites`: `1637.5 µs/step` (`+18.0%`) [Opt 3: `+19.0%`]
    - `cph_full_100sites`: `1729.9 µs/step` (`+24.6%`) [Opt 3: `1746.3 µs`, `+23.2%`]

### 5.8 Post-Optimization-4 Colab CUDA Profile & `nsys` Verification (`docs/cuda_profile_report_opt4.json`)

Measured on Google Colab NVIDIA GPU (`dt = 0.002 ps`, `cutoff = 1.2 nm`, `200` warmup + `2,000` prod steps; untruncated `nsys` on `500` steps) on `openmm` `5278ce7` + outer `ba78f91` (no longer crashing with NaN on 6,000-water boxes).

#### 2.8.1 Ablation Comparison (Baseline vs. Opt 1+2 vs. Opt 3 vs. Opt 4)

**3,000 waters (9,820 atoms, 120 `BUF`)**

| Mode | Baseline | Opt 1+2 | Opt 3 (`e58abd5`) | Opt 4 (`5278ce7`) |
| :--- | ---: | ---: | ---: | ---: |
| `fixed_charge` | `231.4 µs` (`746.7 ns/d`) | `225.9 µs` (`764.9 ns/d`) | `226.2 µs` (`764.0 ns/d`) | `222.7 µs` (`776.0 ns/d`) |
| `cph_calib_1site` | `+87.2 µs` (`+37.7%`) | `+96.5 µs` (`+42.7%`) | `+27.7 µs` (`+12.2%`) | **`+19.4 µs` (`+8.7%`, `713.8 ns/d`)** |
| `cph_calib_50sites` | `+80.9 µs` (`+35.0%`) | `+114.5 µs` (`+50.7%`) | `+34.3 µs` (`+15.2%`) | **`+22.2 µs` (`+10.0%`, `705.7 ns/d`)** |
| `cph_noconstraint_1site` | `+63.9 µs` (`+27.6%`) | `+66.5 µs` (`+29.4%`) | `+33.2 µs` (`+14.7%`) | **`+18.4 µs` (`+8.3%`, `716.7 ns/d`)** |
| `cph_full_1site` | `+119.8 µs` (`+51.8%`) | `+118.1 µs` (`+52.3%`) | `+36.7 µs` (`+16.2%`) | **`+26.8 µs` (`+12.0%`, `692.6 ns/d`)** (`-78%` delta vs baseline) |
| `cph_full_10sites` | `+126.8 µs` (`+54.8%`) | `+124.8 µs` (`+55.2%`) | `+38.3 µs` (`+17.0%`) | **`+30.6 µs` (`+13.7%`, `682.3 ns/d`)** |
| `cph_full_50sites` | `+135.6 µs` (`+58.6%`) | `+167.4 µs` (`+74.1%`) | `+47.2 µs` (`+20.9%`) | **`+30.9 µs` (`+13.9%`, `681.5 ns/d`)** (`-77%` delta vs baseline) |
| `cph_full_100sites` | `+159.4 µs` (`+68.9%`) | `+259.5 µs` (`+114.9%`) | `+77.4 µs` (`+34.2%`) | **`+52.5 µs` (`+23.6%`, `628.0 ns/d`)** (`-67%` delta vs baseline) |

*(3k decomposition: `phi_gather_1site_us = 19.40`, `lambda_update_and_scatter_1site_us = 7.42`, `charge_constraint_1site_us = 8.39`, `marginal_per_site_us = 0.259`.)*

**6,000 waters (18,820 atoms, 120 `BUF`)**

| Mode | Baseline | Opt 1+2 | Opt 3 (`e58abd5`) | Opt 4 (`5278ce7`) |
| :--- | ---: | ---: | ---: | ---: |
| `fixed_charge` | `280.1 µs` (`616.8 ns/d`) | `272.2 µs` (`634.8 ns/d`) | `271.7 µs` (`636.0 ns/d`) | `272.4 µs` (`634.3 ns/d`) |
| `cph_calib_1site` | `+84.1 µs` (`+30.0%`) | `+80.0 µs` (`+29.4%`) | `+27.4 µs` (`+10.1%`) | **`+19.4 µs` (`+7.1%`, `592.1 ns/d`)** |
| `cph_calib_50sites` | `+90.3 µs` (`+32.2%`) | `+101.9 µs` (`+37.4%`) | `+43.5 µs` (`+16.0%`) | **`+30.4 µs` (`+11.2%`, `570.6 ns/d`)** |
| `cph_noconstraint_1site` | `+68.0 µs` (`+24.3%`) | `+53.2 µs` (`+19.5%`) | `+31.8 µs` (`+11.7%`) | **`+22.6 µs` (`+8.3%`, `585.7 ns/d`)** |
| `cph_full_1site` | `+113.5 µs` (`+40.5%`) | `+96.0 µs` (`+35.3%`) | `+35.5 µs` (`+13.1%`) | **`+28.3 µs` (`+10.4%`, `574.6 ns/d`)** (`-75%` delta vs baseline) |
| `cph_full_10sites` | `+117.8 µs` (`+42.0%`) | `+103.0 µs` (`+37.8%`) | `+40.3 µs` (`+14.8%`) | **`+33.4 µs` (`+12.3%`, `565.0 ns/d`)** |
| `cph_full_50sites` | `+132.8 µs` (`+47.4%`) | `+151.6 µs` (`+55.7%`) | `+56.6 µs` (`+20.8%`) | **`+40.6 µs` (`+14.9%`, `552.1 ns/d`)** (`-69%` delta vs baseline) |
| `cph_full_100sites` | `+150.7 µs` (`+53.8%`) | `+245.5 µs` (`+90.2%`) | `+82.7 µs` (`+30.4%`) | **`+59.9 µs` (`+22.0%`, `520.0 ns/d`)** (`-60%` delta vs baseline) |

*(6k decomposition: `phi_gather_1site_us = 19.44`, `lambda_update_and_scatter_1site_us = 8.88`, `charge_constraint_1site_us = 5.71`, `marginal_per_site_us = 0.319`.)*

#### 2.8.2 Untruncated `nsys` Kernel Breakdown (3,000 waters, Opt 1+2 vs. Opt 3 vs. Opt 4)

| Kernel | Opt 1+2 (`1` site) | Opt 3 (`1` site) | Opt 4 (`1` site) | Opt 1+2 (`50` sites) | Opt 3 (`50` sites) | Opt 4 (`50` sites) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `computeNonbonded` | `82.05 µs` | `81.20 µs` | `81.62 µs` (`0.0 µs` vs `82.80 µs` fixed) | `81.43 µs` | `80.58 µs` | `81.47 µs` (`0.0 µs` delta) |
| `computeConstantPHDirectAndSelfPhi` | `16.61 µs` | `15.07 µs` | **`12.31 µs`** (`-18%`; `12.54 µs` calib) | `32.98 µs` | `30.82 µs` | **`20.28 µs`** (`-34%`, **1.52×**) |
| `finalizeConstantPHPostPme` | `82.46 µs` | `12.14 µs` | **`8.00 µs`** (`-34%`, **1.52×**; `7.60 µs` calib) | `91.23 µs` | `13.97 µs` | **`9.50 µs`** (`-32%`, **1.47×**) |
| `integrateAndConstrainLambda` | `17.72 µs` | `5.97 µs` | **`5.16 µs`** (`-14%`) | `43.56 µs` | `7.40 µs` | **`6.75 µs`** (`-9%`) |
| `scatterAndUpdateTitratableParameters` | `2.04 µs` | `1.91 µs` | **`1.75 µs`** (`-8%`) | `8.58 µs` | `5.44 µs` | **`5.38 µs`** |
| `addConstantPHEwaldEnergy` | — | `2.03 µs` | `2.00 µs` | — | `3.90 µs` | `3.80 µs` |
| `gridInterpolateForce` | `7.31 µs` | `7.63 µs` | `8.12 µs` (vs `6.87 µs` fixed) | `7.68 µs` | `7.64 µs` | `7.68 µs` |
| **Total GPU CPH kernels** | `118.8 µs` | `35.09 µs` | **`27.22 µs`** (`-22%`, **4.4×** vs Opt 1+2) | `176.4 µs` | `57.63 µs` | **`41.91 µs`** (`-27%`, **4.2×** vs Opt 1+2) |

#### 2.8.3 Key Takeaways
1. **Single-digit calibration and no-constraint overhead achieved** on both box sizes (`+7.1%`–`+8.7%`), with full CpHMD down to **`+10.4%`** (6k waters, 1 site) and **`+13.9%`–`+14.9%`** even at 50 titratable sites + 120 buffer ions (`470` titratable atoms).
2. **Low-site SM occupancy win from multi-warp direct $\phi_i$ (`5278ce7`)**: `cph_noconstraint_1site` dropped **`-44%`** (`+33.2 µs` $\to$ `+18.4 µs` on 3k waters), and `computeConstantPHDirectAndSelfPhi` improved across both 1 site (`-18%`) and 50 sites (`-34%`, **1.52×**).
3. **Zero-division Horner polynomials + 1-barrier warp-shuffle reductions (`0950088`)** cut `finalizeConstantPHPostPme` by **`~33%`** (`12.14 -> 8.00 µs` 1-site, `13.97 -> 9.50 µs` 50-site, `11.37 -> 7.60 µs` calib) and `integrateAndConstrainLambda` by `9–14%`.
4. **Flat site scaling & zero extra host–device syncs**: Going from 1 to 50 sites on 3,000 waters adds only **`+4.1 µs/step`** (`+12.0%` $\to$ `+13.9%`). `nsys` `cuda_gpu_mem_time_sum` confirms zero extra DtoH syncs (`5,995` in `fixed_charge`, `5,983` in `cph_calib_1site`, `6,080` in `cph_full_50sites`).

---

## 3. Remaining TODO Subtasks & Next Priority

- **New Top Project Priority**: See **Workstream 7** in [../HANDOFF.md](../HANDOFF.md) and [PROGRESS.md](PROGRESS.md) — **new-compound parameterization docs/infra/scripts** + starting the **Amber ff14SB + TIP3P parameterization/validation workstream**.
- **Protein benchmark import (Workstream 4)**: Import running Colab protein benchmark outputs (`TYR`/`CYS`/`GLU` validation, `BBL` `1W4H`, `HEWL` `2LZT`) into `docs/` once complete and confirm accuracy remains unchanged.
- **Optional future GPU overlap**: Only if further CUDA speedup is desired after Workstream 7, evaluate running `computeConstantPHDirectAndSelfPhi` concurrently with PME reciprocal space (`pmeQueue` overlap) or CUDA Graph capture.

### 5.9 `NVIDIA/cuPotential` (`nv-openmm-plugin`) Integration Study
Subtask **5.2** already removed the `computeNonbonded` dependency, leaving 4 clean integration boundaries to evaluate against `NVIDIA/cuPotential`'s public plugin repo/headers:
1. **Direct-space $\phi_i$**: Already decoupled in `computeConstantPHDirectAndSelfPhi` — works independently of `nv.NonbondedForce` so long as the splitting function matches (Ewald vs Prolate).
2. **Reciprocal-space $\phi_i^{\text{recip}}$**: Check whether `libcupotential` exposes per-atom electrostatic potential $\phi_i = \partial V_{\text{elec}}/\partial q_i$ in its public API; otherwise evaluate running `nv.NonbondedForce` in **Ewald** splitting mode alongside a lightweight reciprocal potential gather.
3. **Zero-sync GPU charge & exception scatter**: Wire `nv-openmm-plugin`'s device charge/exception buffers into `CommonCalcNonbondedForce`'s `setUpdateNonbondedFromGpuTitratableChargesCallback` pattern instead of calling host `updateParametersInContext()`.
4. **Integrator `postStepUpdate` hook**: Verify `nv.LangevinMiddleIntegrator` calls OpenMM's `ContextImpl::postStepUpdate()` (or invoke it in the plugin wrapper).
