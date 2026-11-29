# OpenMM Scalable Constant pH (Aho et al., JCTC 2022) — Progress & Handoff

## Project Goal
Implement the scalable constant-pH molecular dynamics ($\lambda$-dynamics) workflow from **Aho et al., JCTC 2022**, **Buslaev et al., JCTC 2022**, and **Jansen et al., JCIM 2024** (`phbuilder`), faithfully matching `https://gitlab.com/gromacs-constantph/constantph`, into an **OpenMM 8.7.0 core fork** (`spencercguo/openmm`, branch `cphmd-aho2022`, `upstream` push-disabled) plus an end-to-end Python workflow package (`omm_cph`).

## Git Repositories
- Outer repo `/Users/Spencer/Documents/scratch/omm_cph` (`main`): tracks `docs/`, `omm_cph/`, `tests/`, `scripts/`, `pyproject.toml`.
- OpenMM fork `/Users/Spencer/Documents/scratch/omm_cph/openmm` (`cphmd-aho2022`): `origin` -> `https://github.com/spencercguo/openmm.git`, `upstream` -> `https://github.com/openmm/openmm.git` (`pushurl = no_push`).

## Roadmap — All 8 Steps Complete
- [x] **Step 1: Set up dev environment and OpenMM fork** — OpenMM 8.7.0 built & installed in `.venv` (`Reference`, `CPU`, `OpenCL`, `Metal`); fork `spencercguo/openmm` created & configured.
- [x] **Step 2: Design OpenMM CpHMD C++ architecture** — Comprehensive step-by-step docs under `docs/` (`README.md`, `01`–`05`, `ARCHITECTURE.md`).
- [x] **Step 3: Implement core CpHMD API and Reference platform** — `ConstantPHForce`, `ConstantPHMath`, `ConstantPHForceImpl`, `ConstantPHForceProxy`, `CalcConstantPHForceKernel`, `ForceImpl::postStepUpdate()` + `ContextImpl::postStepUpdate()` across integrators, SWIG Python bindings, and `Reference` platform (`89e5dfd`).
- [x] **Step 4: Verify Reference physics and finite-difference gradients** — 15/15 `test_cphmd_core.py` passing on `Reference`.
- [x] **Step 5: Implement CPU platform kernels** — Zero-overhead `if constexpr (COMPUTE_POTENTIAL)` SIMD `CpuNonbondedForceFvec`, `CpuNonbondedForce`, `CpuKernels`, and `plugins/cpupme` (`includeChargeDerivatives=true`) (`3e35bda`).
- [x] **Step 6: Implement Common GPU kernels (OpenCL, Metal, CUDA, HIP)** — GPU-resident `CommonCalcConstantPHForceKernel`, `constantPH.cc` (portable double-float `cph_df` math with zero raw `double` for Apple Silicon Metal), `CommonCalcNonbondedForce`, `coulombLennardJones.cc`, `pme.cc` (including $q_i = 0$ titratable atoms), `pmeExclusions.cc`, `nonbondedParameters.cc`, `ewald.cc`, and `nonbonded.{cu,cl,nonbonded_cpu.cl,hip,metal}` (`3e35bda`).
- [x] **Step 7: Build end-to-end Python workflow package (`omm_cph`)** — `parameters.py` (CHARMM36m residue library + Buslaev `BUF`), `builder.py` (`ConstantPHBuilder`, 1-4 discovery, `BUF` neutralization, exclusion sync, carboxyl barrier lowering), `calibration.py` (1D & conservative multisite TI polynomial fitting + inverse-Boltzmann refinement), `simulation.py` (`ConstantPHSimulation`, `LambdaReporter`, ZIP checkpoints, pH series), `analysis.py` (protonation fractions, multisite populations, Henderson-Hasselbalch & Hill $\text{p}K_a$ fits).
- [x] **Step 8: Run end-to-end validation and scaling benchmarks** — **84/84 tests passing** across `Reference`, `CPU`, `OpenCL`, and `Metal` (54 core + 16 end-to-end + 14 workflow unit tests), plus verified $O(1)$ scaling benchmarks (`CPU` & `Metal`) and ready-to-run Colab/GCP CUDA verification script (`scripts/colab_cuda_verify.sh`).

## Verified Test Summary (84 / 84 Passed)
- `tests/test_cphmd_core.py`: **54/54 passed** (`Reference`, `CPU`, `OpenCL`, `Metal`)
- `tests/test_end_to_end_workflow.py`: **16/16 passed** (`Reference`, `CPU`, `OpenCL`, `Metal`)
- `tests/test_workflow_units.py`: **14/14 passed** (pure-Python workflow & fitting units)

## Measured $O(1)$ Scaling Benchmarks (Explicit TIP3P PME)

### Apple Silicon Metal GPU (9,720 atoms, 1,000 steps + 100 warmup, `docs/benchmark_metal.json`)
| Mode | Titratable Sites | $\lambda$ Coords | Elapsed (s) | Throughput (ns/day) | Overhead vs. Fixed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fixed-charge MD | 0 | 0 | 1.1347 | 152.3 | +0.0% |
| Constant-pH MD | 1 | 2 | 1.5824 | 109.2 | +39.5% |
| Constant-pH MD | 10 | 11 | 1.5336 | 112.7 | +35.2% |
| Constant-pH MD | 50 | 51 | 1.5579 | 110.9 | +37.3% |
| Constant-pH MD | 100 | 101 | 1.5542 | 111.2 | +37.0% |

### Apple Silicon CPU (3,720 atoms, 200 steps + 20 warmup, `docs/benchmark_cpu.json`)
| Mode | Titratable Sites | $\lambda$ Coords | Elapsed (s) | Throughput (ns/day) | Overhead vs. Fixed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fixed-charge MD | 0 | 0 | 0.5795 | 59.6 | +0.0% |
| Constant-pH MD | 1 | 2 | 0.6262 | 55.2 | +8.1% |
| Constant-pH MD | 10 | 11 | 0.6109 | 56.6 | +5.4% |
| Constant-pH MD | 50 | 51 | 0.6285 | 55.0 | +8.5% |
| Constant-pH MD | 100 | 101 | 0.6613 | 52.3 | +14.1% |

## Next Optional Steps (CUDA Testing on Google Colab / GCP)
1. Push your OpenMM fork branch to GitHub (never upstream):
   ```bash
   git -C /Users/Spencer/Documents/scratch/omm_cph/openmm push -u origin cphmd-aho2022
   ```
2. On a Google Colab GPU runtime or GCP CUDA VM, run `scripts/colab_cuda_verify.sh` to build `OpenMMCUDA` and execute `OMM_CPH_PLATFORMS=Reference,CPU,CUDA pytest -v tests/` plus the CUDA $O(1)$ scaling benchmark.
