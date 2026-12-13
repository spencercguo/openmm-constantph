# OpenMM Scalable Constant pH (Aho et al., JCTC 2022) — Progress & Handoff

> **Fresh agent starting here?** Read [../HANDOFF.md](../HANDOFF.md) first for full environment paths, build/test commands, critical engineering invariants, and prioritized next workstreams.

## Project Goal
Implement the scalable constant-pH molecular dynamics ($\lambda$-dynamics) workflow from **Aho et al., JCTC 2022**, **Buslaev et al., JCTC 2022**, and **Jansen et al., JCIM 2024** (`phbuilder`), faithfully matching `https://gitlab.com/gromacs-constantph/constantph`, into an **OpenMM 8.7.0 core fork** (`spencercguo/openmm`, branch `cphmd-aho2022`, `upstream` push-disabled) plus an end-to-end Python workflow package (`omm_cph`).

## Git Repositories
- **Outer repo** `/Users/Spencer/Documents/scratch/omm_cph` (`main`, HEAD `b0fbe2c`+, synced with `origin/main`): tracks `HANDOFF.md`, `README.md`, `docs/`, `omm_cph/`, `tests/`, `scripts/`, `pyproject.toml`, `pixi.lock`.
- **OpenMM fork** `/Users/Spencer/Documents/scratch/omm_cph/openmm` (`cphmd-aho2022`, HEAD `24810a5`, synced with `origin/cphmd-aho2022`): `origin` $\to$ `https://github.com/spencercguo/openmm.git`, `upstream` $\to$ `https://github.com/openmm/openmm.git` (`pushurl = no_push`).

## Roadmap — All 8 Steps Complete
- [x] **Step 1: Set up dev environment and OpenMM fork** — OpenMM 8.7.0 built & installed in `.venv` (`Reference`, `CPU`, `OpenCL`, `Metal`); fork `spencercguo/openmm` created & configured.
- [x] **Step 2: Design OpenMM CpHMD C++ architecture** — Comprehensive step-by-step docs under `docs/` (`01`–`05`, `ARCHITECTURE.md`).
- [x] **Step 3: Implement core CpHMD API and Reference platform** — `ConstantPHForce`, `ConstantPHMath`, `ConstantPHForceImpl`, `ConstantPHForceProxy`, `CalcConstantPHForceKernel`, `ForceImpl::postStepUpdate()` + `ContextImpl::postStepUpdate()` across integrators, SWIG Python bindings (`swigInputConfig.py` + `swigInputBuilder.py`), and `Reference` platform (`89e5dfd`).
- [x] **Step 4: Verify Reference physics and finite-difference gradients** — 15/15 `test_cphmd_core.py` passing on `Reference` (`07f711f`).
- [x] **Step 5: Implement CPU platform kernels** — Zero-overhead `if constexpr (COMPUTE_POTENTIAL)` SIMD `CpuNonbondedForceFvec`, `CpuNonbondedForce`, `CpuKernels`, and `plugins/cpupme` (`includeChargeDerivatives=true`) (`3e35bda`).
- [x] **Step 6: Implement Common GPU kernels (OpenCL, Metal, CUDA, HIP)** — GPU-resident `CommonCalcConstantPHForceKernel`, `constantPH.cc` (portable double-float `cph_df` math with zero raw `double` for Apple Silicon Metal), `CommonCalcNonbondedForce` (`useCpuPme` disabled when `hasConstantPH`), `coulombLennardJones.cc`, `pme.cc` (nested `#ifdef` for `MetalContext::rewriteKernelArgs`, including $q_i = 0$ titratable atoms), `pmeExclusions.cc`, `nonbondedParameters.cc`, `ewald.cc`, and `nonbonded.{cu,cl,nonbonded_cpu.cl,hip,metal}` (`3e35bda`).
- [x] **Step 7: Build end-to-end Python workflow package (`omm_cph`)** — `parameters.py` (CHARMM36m residue library + Buslaev `BUF`), `builder.py` (`ConstantPHBuilder`, 1-4 discovery, `BUF` neutralization, `CustomNonbondedForce` exclusion sync, carboxyl barrier lowering), `calibration.py` (1D & conservative multisite TI polynomial fitting + inverse-Boltzmann refinement), `simulation.py` (`ConstantPHSimulation`, `LambdaReporter`, ZIP checkpoints, pH series), `analysis.py` (protonation fractions, multisite populations, Henderson-Hasselbalch & Hill $\text{p}K_a$ fits) (`648f15d`, `6268a1a`).
- [x] **Step 8: Run end-to-end validation and scaling benchmarks** — **84/84 tests passing** across `Reference`, `CPU`, `OpenCL`, and `Metal` (54 core + 16 end-to-end + 14 workflow unit tests), plus verified $O(1)$ scaling benchmarks (`CPU` & `Metal`) and Colab/GCP CUDA verification script (`scripts/colab_cuda_verify.sh`) (`09d69ab`, `29e5abd`, `6268a1a`).

## Verified Test Summary (84 / 84 Passed)
- `tests/test_cphmd_core.py`: **54/54 passed** (`Reference`, `CPU`, `OpenCL`, `Metal`)
- `tests/test_end_to_end_workflow.py`: **16/16 passed** (`Reference`, `CPU`, `OpenCL`, `Metal`)
- `tests/test_workflow_units.py`: **14/14 passed** (pure-Python workflow & fitting units)

## Measured $O(1)$ Scaling Benchmarks (Explicit TIP3P PME)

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
- [x] **Initial Colab CUDA run & precision fixes** (`openmm` `24810a5`, `main` `49ef21f`): Compiled `OpenMMCUDA` on Google Colab and passed **64/67** tests on first run; fixed the 2 remaining causes (native IEEE-754 `double` ops in `cph_df` under `__CUDA_ARCH__`/`USE_HIP` to avoid CUDA `--use_fast_math` precision loss, plus `h = 0.1` for single-precision quadratic PME FD in `tests/test_cphmd_core.py`).
- [x] **Pixi build, test & Colab workflow migration** (`main` `b0fbe2c`): Migrated from `venv`/`pip`/`apt-get`/`brew` to a locked `conda-forge` Pixi workspace (`pyproject.toml`, `pixi.lock`, `scripts/build_openmm.sh`, Pixi-powered `scripts/colab_cuda_verify.sh`) and verified **84/84 passed** via `pixi run test` (`Reference`, `CPU`, `OpenCL`, `Metal`).

## Prioritized Next Workstreams
See [../HANDOFF.md](../HANDOFF.md#5-prioritized-next-workstreams) for exact starting steps:
1. **Final `CUDA` verification & benchmark on Google Colab / GCP**: Re-run `bash scripts/colab_cuda_verify.sh` (Pixi-powered) to confirm **67/67 passed** on `Reference,CPU,CUDA` after `24810a5` + `49ef21f` and record `CUDA` $O(1)$ scaling (`docs/benchmark_cuda.json`).
2. **Production CHARMM36m + TIP3P model-compound calibration**: Calibrate `ASP`, `GLU`, 3-state `HIS`, `LYS`, `TYR`, `CYS`, and `BUF` via TI + IBR in OpenMM and persist via `save_parameter_library()`.
3. **Full protein $\text{p}K_a$ validation benchmark** (e.g., Cardiotoxin V, HEWL, or BBL) against experiment and Aho et al. (2022) / Buslaev et al. (2022).
4. **Optional extensions**: pH-REMD driver and Amber force-field parameter library (`amber14/tip3p.xml`).
