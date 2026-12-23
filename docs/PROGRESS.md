# OpenMM Scalable Constant pH (Aho et al., JCTC 2022) — Progress & Handoff

> **Fresh agent starting here?** Read [../HANDOFF.md](../HANDOFF.md) first for full environment paths, build/test commands, critical engineering invariants, and prioritized next workstreams.

## Project Goal
Implement the scalable constant-pH molecular dynamics ($\lambda$-dynamics) workflow from **Aho et al., JCTC 2022**, **Buslaev et al., JCTC 2022**, and **Jansen et al., JCIM 2024** (`phbuilder`), faithfully matching `https://gitlab.com/gromacs-constantph/constantph`, into an **OpenMM 8.7.0 core fork** (`spencercguo/openmm`, branch `cphmd-aho2022`, `upstream` push-disabled) plus an end-to-end Python workflow package (`omm_cph`).

## Git Repositories
- **Outer repo** `/Users/Spencer/Documents/scratch/omm_cph` (`main`, see local `HEAD`; `3bc4ea5`+): tracks `HANDOFF.md`, `README.md`, `docs/`, `omm_cph/`, `tests/`, `scripts/`, `pyproject.toml`, `pixi.lock`.
- **OpenMM fork** `/Users/Spencer/Documents/scratch/omm_cph/openmm` (`cphmd-aho2022`, HEAD `5278ce7`, pushed to `origin/cphmd-aho2022`; `master` synced to `upstream/master` `efdc5bd` and pushed to `origin/master`): `origin` $\to$ `https://github.com/spencercguo/openmm.git`, `upstream` $\to$ `https://github.com/openmm/openmm.git` (`pushurl = no_push`).

## Roadmap — All 8 Steps Complete
- [x] **Step 1: Set up dev environment and OpenMM fork** — OpenMM 8.7.0 built & installed in `.venv` (`Reference`, `CPU`, `OpenCL`, `Metal`); fork `spencercguo/openmm` created & configured.
- [x] **Step 2: Design OpenMM CpHMD C++ architecture** — Comprehensive step-by-step docs under `docs/` (`01`–`05`, `ARCHITECTURE.md`).
- [x] **Step 3: Implement core CpHMD API and Reference platform** — `ConstantPHForce`, `ConstantPHMath`, `ConstantPHForceImpl`, `ConstantPHForceProxy`, `CalcConstantPHForceKernel`, `ForceImpl::postStepUpdate()` + `ContextImpl::postStepUpdate()` across integrators, SWIG Python bindings (`swigInputConfig.py` + `swigInputBuilder.py`), and `Reference` platform (`89e5dfd`).
- [x] **Step 4: Verify Reference physics and finite-difference gradients** — 15/15 `test_cphmd_core.py` passing on `Reference` (`07f711f`).
- [x] **Step 5: Implement CPU platform kernels** — Zero-overhead `if constexpr (COMPUTE_POTENTIAL)` SIMD `CpuNonbondedForceFvec`, `CpuNonbondedForce`, `CpuKernels`, and `plugins/cpupme` (`includeChargeDerivatives=true`) (`3e35bda`).
- [x] **Step 6: Implement Common GPU kernels (OpenCL, Metal, CUDA, HIP)** — GPU-resident `CommonCalcConstantPHForceKernel`, `constantPH.cc` (portable double-float `cph_df` math with zero raw `double` for Apple Silicon Metal), `CommonCalcNonbondedForce` (`useCpuPme` disabled when `hasConstantPH`), `coulombLennardJones.cc`, `pme.cc` (nested `#ifdef` for `MetalContext::rewriteKernelArgs`, including $q_i = 0$ titratable atoms), `pmeExclusions.cc`, `nonbondedParameters.cc`, `ewald.cc`, and `nonbonded.{cu,cl,nonbonded_cpu.cl,hip,metal}` (`3e35bda`).
- [x] **Step 7: Build end-to-end Python workflow package (`omm_cph`)** — `parameters.py` (CHARMM36m residue library + Buslaev `BUF`), `builder.py` (`ConstantPHBuilder`, 1-4 discovery, `BUF` neutralization, `CustomNonbondedForce` exclusion sync, carboxyl barrier lowering), `calibration.py` (1D & conservative multisite TI polynomial fitting + inverse-Boltzmann refinement), `simulation.py` (`ConstantPHSimulation`, `LambdaReporter`, ZIP checkpoints, pH series), `analysis.py` (protonation fractions, multisite populations, Henderson-Hasselbalch & Hill $\text{p}K_a$ fits) (`648f15d`, `6268a1a`).
- [x] **Step 8: Run end-to-end validation and scaling benchmarks** — **84/84 tests passing** across `Reference`, `CPU`, `OpenCL`, and `Metal` (54 core + 16 end-to-end + 14 workflow unit tests), plus verified $O(1)$ scaling benchmarks (`CPU` & `Metal`) and Colab/GCP CUDA verification script (`scripts/colab_cuda_verify.sh`) (`09d69ab`, `29e5abd`, `6268a1a`).

## Verified Test Summary
- **macOS Apple Silicon (`Reference`, `CPU`, `OpenCL`, `Metal`) — 95 / 95 Passed**:
  - `tests/test_cphmd_core.py`: **54/54 passed**
  - `tests/test_end_to_end_workflow.py`: **20/20 passed** (including `test_ph_replica_exchange_end_to_end`)
  - `tests/test_workflow_units.py`: **21/21 passed**
- **Google Colab NVIDIA GPU (`Reference`, `CPU`, `CUDA`) — 67 / 67 Passed** (`230.34s`, prior to adding pH-REMD/Amber/multisite calibration tests):
  - `tests/test_cphmd_core.py`: **41/41 passed**
  - `tests/test_end_to_end_workflow.py`: **12/12 passed**
  - `tests/test_workflow_units.py`: **14/14 passed**

## Measured $O(1)$ Scaling Benchmarks (Explicit TIP3P PME)

### NVIDIA CUDA GPU — Opt 4 + Multi-Warp Direct $\phi_i$ (Google Colab, `openmm` `5278ce7`, `docs/cuda_profile_report_opt4.json`)

**3,000 waters + 120 `BUF` (9,820 atoms, 2,000 steps + 200 warmup)**
| Mode | Titratable Sites | Step Time (µs) | Throughput (ns/day) | Overhead vs. Fixed |
| :--- | ---: | ---: | ---: | ---: |
| `fixed_charge` | 0 | 222.7 | 776.0 | +0.0% |
| `cph_noconstraint_1site` | 1 (0 `BUF`) | 241.1 | 716.7 | +8.3% |
| `cph_calib_1site` | 1 (frozen $\lambda$) | 242.1 | 713.8 | +8.7% |
| `cph_calib_50sites` | 50 (frozen $\lambda$) | 244.8 | 705.7 | +10.0% |
| `cph_full_1site` | 1 | 249.5 | 692.6 | +12.0% |
| `cph_full_10sites` | 10 | 253.2 | 682.3 | +13.7% |
| `cph_full_50sites` | 50 | 253.6 | 681.5 | +13.9% |
| `cph_full_100sites` | 100 | 275.2 | 628.0 | +23.6% |

**6,000 waters + 120 `BUF` (18,820 atoms, 2,000 steps + 200 warmup)**
| Mode | Titratable Sites | Step Time (µs) | Throughput (ns/day) | Overhead vs. Fixed |
| :--- | ---: | ---: | ---: | ---: |
| `fixed_charge` | 0 | 272.4 | 634.3 | +0.0% |
| `cph_noconstraint_1site` | 1 (0 `BUF`) | 295.0 | 585.7 | +8.3% |
| `cph_calib_1site` | 1 (frozen $\lambda$) | 291.9 | 592.1 | +7.1% |
| `cph_calib_50sites` | 50 (frozen $\lambda$) | 302.8 | 570.6 | +11.2% |
| `cph_full_1site` | 1 | 300.7 | 574.6 | +10.4% |
| `cph_full_10sites` | 10 | 305.8 | 565.0 | +12.3% |
| `cph_full_50sites` | 50 | 313.0 | 552.1 | +14.9% |
| `cph_full_100sites` | 100 | 332.3 | 520.0 | +22.0% |

*(Pre-optimization CUDA scaling is archived in [benchmark_cuda.json](benchmark_cuda.json) — `926.9 ns/day` fixed vs. `644.4 ns/day` `+43.8%` at 1 site to `575.6 ns/day` `+61.0%` at 100 sites on 9,720 atoms — and intermediate profiles are archived in [cuda_profile_report.json](cuda_profile_report.json), [cuda_profile_report_opt12.json](cuda_profile_report_opt12.json), and [cuda_profile_report_opt3.json](cuda_profile_report_opt3.json).)*

### Apple Silicon Metal GPU (9,720 atoms, 1,000 steps + 100 warmup, `docs/benchmark_metal.json`)
| Mode | Titratable Sites | $\lambda$ Coords | Elapsed (s) | Throughput (ns/day) | Overhead vs. Fixed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fixed-charge MD | 0 | 0 | 1.1205 | 154.2 | +0.0% |
| Constant-pH MD | 1 | 2 | 1.2725 | 135.8 | +13.6% |
| Constant-pH MD | 10 | 11 | 1.2684 | 136.2 | +13.2% |
| Constant-pH MD | 50 | 51 | 1.3991 | 123.5 | +24.9% |
| Constant-pH MD | 100 | 101 | 1.4029 | 123.2 | +25.2% |

*(6,000-water Metal box, 18,090 atoms, 500 steps + 100 warmup: `104.3 ns/day` fixed-charge vs. `102.5 ns/day` (`+1.8%`) at 1 site and `97.6 ns/day` (`+6.9%`) at 10 sites.)*

### Apple Silicon CPU (3,720 atoms, 200 steps + 20 warmup, `docs/benchmark_cpu.json`)
| Mode | Titratable Sites | $\lambda$ Coords | Elapsed (s) | Throughput (ns/day) | Overhead vs. Fixed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fixed-charge MD | 0 | 0 | 0.5795 | 59.6 | +0.0% |
| Constant-pH MD | 1 | 2 | 0.6262 | 55.2 | +8.1% |
| Constant-pH MD | 10 | 11 | 0.6109 | 56.6 | +5.4% |
| Constant-pH MD | 50 | 51 | 0.6285 | 55.0 | +8.5% |
| Constant-pH MD | 100 | 101 | 0.6613 | 52.3 | +14.1% |

## Post-Step-8 Completed Milestones
- [x] **GPU base overhead optimization** (`openmm` `04556c7`, `main` `db3f327`): Added `isTitratable` / warp-uniform `tileHasTitratable` guards across direct-space nonbonded, PME, Ewald, exclusions, and 1-4 kernels, registered `electrostaticPotential` with `addAutoclearBuffer`, and replaced per-step full-system updates with sparse titratable-only charge/exclusion/Ewald kernels.
- [x] **C/Fortran wrapper compatibility** (`openmm` `49d5f01`): Added `ConstantPHForce::computeDwpParameters` to `skipMethods` in `wrappers/generateWrappers.py` and verified `OPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=ON` compiles and links cleanly.
- [x] **Colab `CUDA` full verification & $O(1)$ scaling benchmark**: Verified **67/67 passed** across `Reference`, `CPU`, and `CUDA` on Google Colab (`230.34s`) after `24810a5` + `49ef21f`, and recorded `CUDA` $O(1)$ scaling in `docs/benchmark_cuda.json` (`926.9 ns/day` fixed-charge vs. `644.4 ns/day` at `1` site to `575.6 ns/day` at `100` sites on 9,720 atoms).
- [x] **Pixi build, test & Colab workflow migration** (`main` `b0fbe2c`): Migrated from `venv`/`pip`/`apt-get`/`brew` to a locked `conda-forge` Pixi workspace (`pyproject.toml`, `pixi.lock`, `scripts/build_openmm.sh`, Pixi-powered `scripts/colab_cuda_verify.sh`).
- [x] **Multi-ns CUDA CHARMM36m + TIP3P model-compound calibration & Cardiotoxin V (`1CVO`) pH-REMD benchmark**: Imported multi-ns CUDA calibration (`omm_cph/data/charmm36m_tip3p_calibrated.json`, `docs/calibration_charmm36m_report.json`: `ASP` `3.58` vs `3.65`, `LYS` `10.51` vs `10.40`, 3-state `HIS` `6.60` vs `6.38` with `65.7%` `HSE`, `GLU` `3.96` vs `4.25`, `CYS` `9.11` vs `8.55`, `TYR` TI RMSD `0.73 kJ/mol`), upgraded 1D IBR to bin-averaged Boltzmann DWP wall quadrature (`omm_cph/calibration.py`) and added validation midpoint resets + `--resume` (`scripts/calibrate_charmm36m.py`). Recorded Cardiotoxin V (`1CVO`) 6-replica pH-REMD benchmark (`docs/pka_report_cardiotoxinv.json`, `4,694 s` on CUDA) achieving **RMSE = `0.52`**, **MAE = `0.51`** pH units (`HIS4`: `4.76` vs `5.4`, `GLU17`: `3.55` vs `4.0`, `ASP42`: `3.77` vs `3.2`, `ASP59`: `2.65` vs `<= 2.3`) after fixing swapped `ASP42`/`ASP59` experimental reference entries in `scripts/benchmark_protein_pka.py`.
- [x] **CUDA kernel ablation & Nsight profiler + turnkey Colab benchmark runner** (`3b94b8d`): Added `scripts/profile_cuda_cphmd.py` (Pixi task `profile-cuda`) decomposing step latency into fixed-charge PME, $\phi_i$ gather (`calibrationMode=True`), `postStepUpdate` + charge/exclusion scatter, charge-constraint/buffer overhead, and optional `nsys profile --stats=true` kernel summaries; added `scripts/colab_benchmark_and_profile.sh` with Drive checkpointing to run CUDA profiling, `TYR`/`CYS`/`GLU` validation polish, `BBL` (`1W4H`), and `HEWL` (`2LZT`).
- [x] **CUDA Optimization 1 & 2 + Post-Opt Colab `nsys` Diagnosis (`openmm` `d736ff7`, `ae13b7a`; `docs/cuda_profile_report_opt12.json`)**: Optimization 1 (`d736ff7`) restored upstream `computeNonbonded` (`0.0 µs` CUDA overhead confirmed in `nsys`: `81.36 µs` fixed vs `81.43–82.05 µs` CpHMD), added decoupled `computeConstantPHDirectAndSelfPhi` (`16.6 µs` at 1 site / `33.0 µs` at 50 sites), and fused `scatterAndUpdateTitratableParameters` (`2.0 µs` at 1 site / `8.6 µs` at 50 sites). Optimization 2 (`ae13b7a`) fused `CommonCalcConstantPHForce` kernels (`10` $\to$ `2`, `15` $\to$ `4` total CPH launches/step) and passed **95/95 tests** (`243.78s`). Untruncated Colab CUDA `nsys` (`docs/cuda_profile_report_opt12.json`: `+52.3%` on 3k waters, `+35.3%` on 6k waters at 1 site) pinpointed the true remaining bottleneck (hidden by baseline truncation): `cph_df` `float2 <-> double` emulation (`11` FP64-pipe insts/op $\approx$ `235 ns/op` on 1/64-rate FP64 Colab GPUs) + serial 120-atom `BUF` and `computeConstraintDiff` loops causing `finalizeConstantPHPostPme` = `82.5–91.2 µs` and `integrateAndConstrainLambda` = `17.7–43.6 µs`. Detailed Optimization 3 plan (`5.5a`–`5.5e`) recorded in [06_CUDA_OPTIMIZATION_PLAN.md](06_CUDA_OPTIMIZATION_PLAN.md).
- [x] **CUDA Optimization 3 (`openmm` `e58abd5`, `docs/cuda_profile_report_opt3.json`)**: Implemented `5.5a`–`5.5e` — native `double` `cph_df` (`CPH_USE_NATIVE_DOUBLE`), cooperative block-parallel `phi -> dvdlElec` reduction for large/buffer coordinates (`> 16` atoms), IEEE-754-exact `df_exp`/`df_erfc` tail guards + precomputed `1/s^2`/`1/a^2`, `workGroupSize=128` + cooperative `computeConstraintDiff`, and SM >= 7.0 CUDA `__ballot_sync`/`__shfl_down_sync` scan in `computeConstantPHDirectAndSelfPhi`. Verified **95/95 local tests** (`236.15s`), **all CUDA tests passed**, and Metal 3k-water ablation (`cph_calib_1site` `+10.5%` $\to$ `+7.4%`, `cph_full_100sites` `+33.9%` $\to$ `+23.2%`). **Colab CUDA `nsys` verified ~3× lower overhead vs baseline (`-69%` delta)**: 3k waters `+52.3%` $\to$ **`+16.2%`** (`657.4 ns/d` vs `764.0 ns/d` fixed; 50 sites `+20.9%`, 100 sites `+34.2%`), 6k waters `+35.3%` $\to$ **`+13.1%`** (`562.4 ns/d` vs `636.0 ns/d` fixed); `finalizeConstantPHPostPme` `82.5 -> 12.1 µs` (**6.8× faster**), `integrateAndConstrainLambda` `17.7 -> 6.0 µs` (1 site) / `43.6 -> 7.4 µs` (50 sites, **5.9× faster**), `computeNonbonded` delta `0.0 µs`.
- [x] **CUDA Optimization 4 + `upstream/master` sync (`openmm` `0950088`, merge `fa13852` syncing `efdc5bd`)**: Implemented `5.7a`–`5.7d` — zero-division `poly1DEnergyCoeffsDev`, `invLambdaMass`, and `coordInvBufferMultDev`; 1-barrier CUDA warp-shuffle reductions (`df_reduce_block`, combined `sMM`/`sPH`/`sDwp`, and `scatterAndUpdateTitratableParameters`); warp-per-atom zero-barrier CUDA direct-space `phi` kernel (`CPH_USE_CUDA_WARP_PHI`, adaptive 32/64/128/256 block size) with `real phiAcc` and factored `ONE_4PI_EPS0`. Merged 32 new `upstream/master` commits (`478b78e -> efdc5bd`) into `cphmd-aho2022` (`fa13852`) and pushed `master` + `cphmd-aho2022` to `origin`. Verified **95/95 tests** (`236.24s` Opt 4, `237.25s` post-merge), deterministic cross-checks (`dE0_lam <= 1.36e-12`, `max_dLam10 <= 1.12e-8`), and Metal 3k-water ablation (`cph_full_1site`: `+12.7%` $\to$ **`+10.7%`**, `1729.9 µs` at 100 sites vs `1746.3 µs` Opt 3).
- [x] **CUDA Optimization 4 + Multi-Warp Direct $\phi_i$ Colab CUDA Profile (`openmm` `5278ce7`, outer `ba78f91`, `docs/cuda_profile_report_opt4.json`)**: Adaptive multi-warp-per-atom (`CPH_WARPS_PER_ATOM_SHIFT` in `[0, 3]`) plus stabilized 6,000-water benchmark geometry/minimization (`ba78f91`, eliminating the NaN crash). **4×–4.5× lower delta vs. baseline (`-75%` to `-78%`)**: 3k waters `fixed = 222.7 µs (776.0 ns/d)`, `cph_calib_1site = +8.7%`, `cph_noconstraint_1site = +8.3%`, `cph_full_1site = +12.0% (692.6 ns/d)`, `cph_full_50sites = +13.9% (681.5 ns/d)`, `cph_full_100sites = +23.6% (628.0 ns/d)`; 6k waters `fixed = 272.4 µs (634.3 ns/d)`, `cph_calib_1site = +7.1%`, `cph_noconstraint_1site = +8.3%`, `cph_full_1site = +10.4% (574.6 ns/d)`, `cph_full_50sites = +14.9% (552.1 ns/d)`, `cph_full_100sites = +22.0% (520.0 ns/d)`. Untruncated `nsys` (3k waters): `computeNonbonded` `0.0 µs` delta, `computeConstantPHDirectAndSelfPhi` `12.31 µs` (`-18%`) / `20.28 µs` (`-34%`, 1.52× at 50 sites), `finalizeConstantPHPostPme` `8.00 µs` (`-34%`, 1.52×) / `9.50 µs` (`-32%`, 1.47×), `integrateAndConstrainLambda` `5.16 µs` (`-14%`) / `6.75 µs` (`-9%`), `scatterAndUpdateTitratableParameters` `1.75 µs` / `5.38 µs` — total GPU CPH kernels **`27.22 µs`** (1-site, **4.4×** faster than Opt 1+2) / **`41.91 µs`** (50-site, **4.2×** faster than Opt 1+2), zero extra host–device syncs.
- [x] **pH-REMD, Amber ff14SB library, & protein $\text{p}K_a$ benchmark driver**: Implemented `omm_cph/remd.py` (`PHReplicaExchange`), `default_amber14sb_library()` (`coulomb14_scale = 1/1.2`), and `scripts/benchmark_protein_pka.py` (Cardiotoxin V `1CVO`, BBL `1W4H`, HEWL `2LZT`), passing **95/95 tests** across `Reference`/`CPU`/`OpenCL`/`Metal` (21/21 pure-Python workflow unit tests).
- [x] **Workstream 7.1–7.3 Infra — Parameterization Guide, Generic Builders, Amber ff14SB Library, & Calibration CLI**: Wrote [07_PARAMETERIZING_NEW_COMPOUNDS.md](07_PARAMETERIZING_NEW_COMPOUNDS.md) with cross-links; completed `default_amber14sb_library()` (added `TYR`, fixed `HIS` `default_barrier=2.5`, aliases, `calibrated_amber14sb_library()`, `H <-> HN` aliasing in `omm_cph/builder.py`); generalized `omm_cph/models.py` (Amber 3-residue `ACE-X-(NME|NHE)`, Amber `BUF` box, `build_solvated_solute_box`); added `scripts/calibrate_compound.py` (Pixi task `calibrate-compound`), updated `scripts/benchmark_protein_pka.py` (`--forcefield amber14sb`), and added turnkey `scripts/colab_calibrate_amber14sb.sh`. Verified **104/104 tests** (103/104 in full `Reference`/`CPU`/`OpenCL`/`Metal` run + NaN-safe sparse validation fix passing `test_calibrate_compound_cli_smoke_and_resume`) and `Metal` GPU smoke check (`BUF`, `ASP`, 3-state `HIS`).

- [x] **Workstream 7.3 — Amber ff14SB Run 1 Diagnosis, Sidechain-Only Fix, & Seeded Recalibration Prep**: Diagnosed systematic `+1.5` to `+3.1` pH-unit `ASP`/`GLU` upshifts in Colab Run 1 (`1CVO` RMSE `2.44`, `1W4H` `1.76`, `2LZT` `2.50`; model compounds `ASP +0.09`, `GLU +0.05`, `LYS +0.07`, `TYR -0.003`, `CYS +0.03`, `HIS -0.55`) to raw `ff14SB` backbone RESP charge shifts creating a `+18.12 kJ/mol` (`+3.16` pH-unit) 1–4 transferability artifact between `ACE-ASH-NME` and `ACE-ALA-ASH-ALA-NME`. Switched `default_amber14sb_library()` to fixed-backbone sidechain-only charges (residual absorbed into `CB`, matching Amber `constph.lib` / Sequeira et al. JCTC 2024), seeded verified `BUF` + `TYR` (`omm_cph/data/amber14sb_tip3p_seed.json`, `docs/calibration_amber14sb_seed_report.json`), added `headroom=0.8` to `recommended_buffer_count()`, upgraded 3-state multisite IBR to 16-point bin-averaged Boltzmann DWP wall quadrature, and updated `scripts/calibrate_compound.py` (`--ibr-rounds-multisite`) + `scripts/colab_calibrate_amber14sb.sh` (`amber14sb_sidechain`, `IBR_ROUNDS_MULTISITE=4`).

- [x] **Workstream 7.3 — Amber ff14SB Run 2 Diagnosis, 5-Species Seed, & Validation Polish Gate**: Analyzed sidechain-only Run 2 (`amber14sb_sidechain`): confirmed fixed-backbone charges eliminated the `+1.5–3.1` pH-unit upshift and `headroom=0.8` kept `lam_buf` in `[0.49, 0.92]`. Five species converged cleanly (`BUF`, `TYR -0.003`, `CYS -0.065`, `GLU -0.086`, `LYS +0.164`), while `ASP` (`-1.186`) and `HIS` (`-0.880`) drifted during unreset IBR; subtracting those model-compound offsets drops protein RMSE to `0.90` (`1CVO`), `0.76` (`1W4H`), `1.10` (`2LZT`, 8 non-sat), with pooled `ASP` (`n=10`) mean error `+0.05` (`RMSE 0.73`). Seeded all 5 verified species into `omm_cph/data/amber14sb_tip3p_seed.json` + `docs/calibration_amber14sb_seed_report.json`, added per-round IBR midpoint/velocity resets + post-validation linear-offset polish + `--fail-on-val-error` gate (`scripts/calibrate_compound.py`), and updated `scripts/colab_calibrate_amber14sb.sh` (`amber14sb_sidechain_v2`).
- [x] **Workstream 7.3 — Amber ff14SB + TIP3P Sidechain-Only v2 Calibration & Protein Benchmarks**: Completed H100 CUDA calibration of all 7 species (`omm_cph/data/amber14sb_tip3p_calibrated.json`, `docs/calibration_amber14sb_report.json`; model-compound **MAE = `0.075`**, **RMSE = `0.089`** pH units: `BUF` TI RMSD `2.38 kJ/mol`, `TYR` `9.797` vs `9.80` [`-0.003`], 3-state `HIS` `6.318` vs `6.382` [`-0.063`, `~72%` `HIE` via bracketed secant polish], `CYS` `8.485` vs `8.55` [`-0.065`], `ASP` `3.719` vs `3.65` [`+0.069`], `GLU` `4.164` vs `4.25` [`-0.086`], `LYS` `10.564` vs `10.40` [`+0.164`]). Recorded 2 ns/replica CUDA pH-REMD protein benchmarks (zero crashes/NaNs, `lam_buf` in `[0.49, 0.92]`): Cardiotoxin V (`1CVO`, `docs/pka_report_cardiotoxinv_amber14sb.json`) RMSE `1.43` / MAE `1.14` (3 non-sat: `1.04` / `0.78`), BBL (`1W4H`, `docs/pka_report_bbl_amber14sb.json`) RMSE `1.85` / MAE `1.19` (7 non-sat: **`0.77` / `0.68`**), HEWL (`2LZT`, `docs/pka_report_hewl_amber14sb.json`) RMSE `1.54` / MAE `1.14` (8 non-sat: `1.18` / `0.98`); pooled non-sat `ASP` (`n=8`) RMSE `0.83` (`-0.37` mean), `GLU` ex-`GLU35` (`n=5`) RMSE `0.58` (`-0.25` mean). Note: `036746a` protein benchmarks used a pre-`b81071a` `HIS` polynomial (`~2.3 kJ/mol` `HIE` shift), and 2 ns half-trajectory splits show ongoing convergence on `HIS4`, `ASP59`, and `GLU35`.

## Prioritized Next Workstreams
See [../HANDOFF.md](../HANDOFF.md#5-prioritized-next-workstreams) and [06_CUDA_OPTIMIZATION_PLAN.md](06_CUDA_OPTIMIZATION_PLAN.md) for exact starting steps:
1. **Import running Colab CHARMM36m protein benchmarks (`TYR`/`CYS`/`GLU`, `BBL`, `HEWL`)**: Import reports into `docs/` once the user's running Colab job completes.
2. **Optional — Extended (5–10 ns/replica) Amber ff14SB pH-REMD**: Re-run `1CVO`/`1W4H`/`2LZT` with the final `b81071a` `HIS` library and longer sampling to separate 2 ns trapping (`ASP59`, `ASP162`, `GLU35`, `HIS4`) from ff14SB + TIP3P force-field error.
3. **Investigate [`NVIDIA/cuPotential`](https://github.com/NVIDIA/cuPotential) (`nv-openmm-plugin`)**: Check public API for per-atom $\phi_i$ and device-side charge scatter hooks (Subtask 5.9).
4. **Optional**: Verify `HIP` kernels on AMD GPU hardware.
