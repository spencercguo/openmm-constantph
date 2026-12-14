# 05 — Multi-Platform Testing, GitHub Fork Setup, and GPU / Colab CUDA Verification

This guide covers:
1. Local testing on Apple Silicon macOS (`Reference`, `CPU`, `OpenCL`, `Metal`) and measured $O(1)$ scaling results
2. Managing the personal OpenMM GitHub fork (`cphmd-aho2022`)
3. Building and running CUDA verification tests and $\mathcal{O}(1)$ scaling benchmarks on Google Colab or GCP GPU instances

---

## 1. Local Apple Silicon macOS Testing

The local Pixi workspace (`pyproject.toml`, `pixi.lock`) provisions Python (3.11–3.13), `cmake`, `ninja`, `swig`, `doxygen`, `cython`, `numpy`, `scipy`, `pytest`, `setuptools`, `wheel`, `pip`, and editable `omm_cph` inside `.pixi/envs/default`. `pixi run build` (via `scripts/build_openmm.sh`) builds `Reference`, `CPU`, `OpenCL`, and `Metal` in `openmm/build/` and installs OpenMM + Python SWIG bindings directly into `$CONDA_PREFIX` (`.pixi/envs/default`), with `OPENMM_PLUGIN_DIR="$CONDA_PREFIX/lib/plugins"` set automatically on activation.

> [!WARNING]
> The macOS sandbox blocks `OpenCL` and `Metal` GPU device access. Run `OpenCL` / `Metal` pytest runs and GPU benchmarks outside the sandbox (standard terminal or `BypassSandbox=true`). Inside offline/sandboxed shells, use `pixi run --frozen ...` so Pixi skips lockfile network checks.

### Selecting Platforms via `OMM_CPH_PLATFORMS`
`tests/test_cphmd_core.py` and `tests/test_end_to_end_workflow.py` parameterize their physics, finite-difference, constraint, conservation, calibration, and titration tests over the comma-separated environment variable `OMM_CPH_PLATFORMS` (which `pixi run test` defaults to `Reference,CPU,OpenCL,Metal` on `osx-arm64` and `Reference,CPU,CUDA` on `linux-64`).

```bash
# Reference only (double precision, fastest compile/test loop; safe inside sandbox)
OMM_CPH_PLATFORMS=Reference pixi run --frozen test

# Fast pure-Python workflow unit tests (14/14)
pixi run test-unit

# Full local Apple Silicon suite (84/84 tests: 54 core + 16 end-to-end + 14 workflow unit tests)
pixi run test
```

### Precision & Apple Silicon Metal Kernel Notes
- `Reference` executes nonbonded + PME math in `double` precision (`fd` step $h = 10^{-5}$, tolerance $10^{-6}$).
- `CPU`, `OpenCL`, `Metal`, `CUDA`, and `HIP` execute nonbonded + PME accumulation in single (`float32` / 64-bit fixed-point) precision by default, so finite-difference checks automatically adjust step size ($h = 5 \times 10^{-3}$ for electrostatic FD, $10^{-4}$ for lambda-space FD) and tolerances ($10^{-3}$).
- **Portable `cph_df` (`Metal` / `OpenCL` vs. `CUDA` / `HIP`)**: Apple Silicon Metal shaders do not support raw `double`. `platforms/common/src/kernels/constantPH.cc` uses pure `float2` double-float arithmetic when `USE_DOUBLE_PRECISION` is unset on `Metal`/`OpenCL`, and under `#elif defined(__CUDA_ARCH__) || defined(USE_HIP)` keeps the `float2` buffer layout (`typedef float2 cph_df`) while performing operations in native IEEE-754 `double` so CUDA's `--use_fast_math` flag cannot break Dekker/Knuth error-free transformations. Both paths achieve $\sim 10^{-14}$ precision in $\lambda$-space integration, Gram constraint projection, and $V^{\text{MM}}/V^{\text{pH}}/V^{\text{dwp}}$.
- **Metal `rewriteKernelArgs` constraint**: `platforms/common/src/kernels/pme.cc` uses nested `#ifdef COMPUTE_ELECTROSTATIC_POTENTIAL` / `#ifndef USE_LJPME` in `gridInterpolateForce`'s parameter list because `MetalContext::rewriteKernelArgs` (`MetalContext.cpp:344-345`) parses kernel arguments with regex `KERNEL void[\s\S]*?\(([\s\S]*?)\)` and truncates at `)`.
- **Current `CUDA` / `HIP` status**: `CUDA` is **verified on Google Colab NVIDIA GPU** (**67/67 tests passed** across `Reference`, `CPU`, and `CUDA`, with $O(1)$ scaling recorded in `docs/benchmark_cuda.json`). `HIP` (`nonbonded.hip`, `Hip*`, `USE_HIP` native `double` in `cph_df`) mirrors `CUDA`/`OpenCL`/`Metal` symmetrically and awaits AMD GPU hardware testing.
- Verify active plugin discovery with:
  ```bash
  pixi run verify-platforms
  ```

### Measured Local $O(1)$ Scaling Results (`scripts/benchmark_scaling.py`)

Both `CPU` and `Metal` benchmarks run explicit TIP3P PME boxes (`cutoff_nm = 0.9`, `dt = 0.002 ps`, `n_buffers = 20`) with identical particle counts across fixed-charge baseline and $N_{\text{sites}} \in \{1, 10, 50, 100\}$:

```bash
# Metal GPU benchmark (9,720 atoms, 1,000 steps + 100 warmup)
pixi run benchmark -- --n-waters 3000 --steps 1000 --warmup-steps 100 \
  --site-counts 1 10 50 100 --json-out docs/benchmark_metal.json

# CPU benchmark (3,720 atoms, 200 steps + 20 warmup)
pixi run python scripts/benchmark_scaling.py \
  --platform CPU --n-waters 1000 --steps 200 --warmup-steps 20 \
  --site-counts 1 10 50 100 --json-out docs/benchmark_cpu.json
```

#### NVIDIA CUDA GPU (`docs/benchmark_cuda.json`, Google Colab, 9,720 atoms, 2,000 steps + 200 warmup)
| Mode | Titratable Sites | $\lambda$ Coords | Elapsed (s) | Throughput (ns/day) | Overhead vs. Fixed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fixed-charge MD | 0 | 0 | 0.3729 | 926.9 | +0.0% |
| Constant-pH MD | 1 | 2 | 0.5363 | 644.4 | +43.8% |
| Constant-pH MD | 10 | 11 | 0.5425 | 637.0 | +45.5% |
| Constant-pH MD | 50 | 51 | 0.5578 | 619.6 | +49.6% |
| Constant-pH MD | 100 | 101 | 0.6004 | 575.6 | +61.0% |

#### Apple Silicon Metal GPU (`docs/benchmark_metal.json`, 9,720 atoms)
| Mode | Titratable Sites | $\lambda$ Coords | Elapsed (s) | Throughput (ns/day) | Overhead vs. Fixed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fixed-charge MD | 0 | 0 | 1.1205 | 154.2 | +0.0% |
| Constant-pH MD | 1 | 2 | 1.2725 | 135.8 | +13.6% |
| Constant-pH MD | 10 | 11 | 1.2684 | 136.2 | +13.2% |
| Constant-pH MD | 50 | 51 | 1.3991 | 123.5 | +24.9% |
| Constant-pH MD | 100 | 101 | 1.4029 | 123.2 | +25.2% |

*(On a 6,000-water Metal box / 18,090 atoms, 500 steps + 100 warmup: `104.3 ns/day` fixed-charge vs. `102.5 ns/day` (`+1.8%`) at 1 site and `97.6 ns/day` (`+6.9%`) at 10 sites.)*

#### Apple Silicon CPU (`docs/benchmark_cpu.json`, 3,720 atoms)
| Mode | Titratable Sites | $\lambda$ Coords | Elapsed (s) | Throughput (ns/day) | Overhead vs. Fixed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fixed-charge MD | 0 | 0 | 0.5795 | 59.6 | +0.0% |
| Constant-pH MD | 1 | 2 | 0.6262 | 55.2 | +8.1% |
| Constant-pH MD | 10 | 11 | 0.6109 | 56.6 | +5.4% |
| Constant-pH MD | 50 | 51 | 0.6285 | 55.0 | +8.5% |
| Constant-pH MD | 100 | 101 | 0.6613 | 52.3 | +14.1% |

> [!NOTE]
> **GPU base overhead optimizations (`openmm` `04556c7`)**: Guarding `phiBuffer` computation and `ATOMIC_ADD`s with `isTitratable` / warp-uniform `tileHasTitratable` across direct-space, PME, Ewald, exclusions, and 1-4 kernels, registering `electrostaticPotential` with `addAutoclearBuffer`, and replacing per-step full-system `computeParamsKernel`/`computeExclusionParamsKernel` with sparse titratable-only updates reduced Metal overhead on 9,720 atoms from `+35.2–39.5%` to `+13.2–13.6%` (`1–10` sites) and `+24.9–25.2%` (`50–100` sites), and to `+1.8%` (`1` site) / `+6.9%` (`10` sites) on 18,090 atoms.

---

## 2. Personal GitHub Fork Workflow (`openmm` Core Fork)

The OpenMM fork at `/Users/Spencer/Documents/scratch/omm_cph/openmm` is configured with:
- **`origin`**: `https://github.com/spencercguo/openmm.git` (personal fork — push here)
- **`upstream`**: `https://github.com/openmm/openmm.git` (push disabled via `no_push` — **never** open a PR to upstream during development)
- **Active branch**: `cphmd-aho2022`

### Checking Remotes and Pushing Updates
If setting up on a fresh machine or verifying remotes:
```bash
cd /Users/Spencer/Documents/scratch/omm_cph/openmm
git remote -v
# Expected:
# origin    https://github.com/spencercguo/openmm.git (fetch)
# origin    https://github.com/spencercguo/openmm.git (push)
# upstream  https://github.com/openmm/openmm.git (fetch)
# upstream  no_push (push)

# If setting up from scratch:
# git remote set-url --push upstream no_push
# git checkout -b cphmd-aho2022

git push -u origin cphmd-aho2022
```

> [!IMPORTANT]
> Always keep `upstream` push disabled (`git remote set-url --push upstream no_push`) so accidental pushes or upstream PRs cannot happen.

---

## 3. Building & Testing CUDA on Google Colab / GCP GPU Instances

Because macOS does not have NVIDIA CUDA hardware, CUDA verification and GPU $\mathcal{O}(1)$ scaling benchmarks are run on a Linux GPU instance (Google Colab T4/L4/A100 or GCP VM with CUDA Toolkit installed).

### 3.1 Clone & Environment Setup (Colab / Ubuntu Linux)
Pixi manages the entire C++ and Python toolchain (`cmake`, `ninja`, `swig`, `doxygen`, `cython`, `numpy`, `scipy`, `pytest`, `setuptools`, `wheel`, `pip`, and editable `omm_cph`) without requiring `apt-get`, `venv`, or `virtualenv`:

```bash
# Check GPU and CUDA toolkit
nvidia-smi
nvcc --version

# Clone openmm-constantph
git clone -b main https://github.com/spencercguo/openmm-constantph.git
cd openmm-constantph

# Install Pixi and resolve the locked environment (.pixi/envs/default)
curl -fsSL https://pixi.sh/install.sh | bash
export PATH="$HOME/.pixi/bin:$PATH"
pixi install
```

### 3.2 Configure, Build, and Install OpenMM with CUDA
```bash
# Clone openmm (cphmd-aho2022) if absent, configure with CUDA=ON (auto-detected via nvcc),
# build C++ libraries + Python bindings, and install directly into $CONDA_PREFIX (.pixi/envs/default)
pixi run build

# Optional: configure with OpenCL, CTest suites, C/Fortran wrappers, or custom job count
# BUILD_OPENCL=ON BUILD_TESTING=ON BUILD_C_FORTRAN_WRAPPERS=ON BUILD_JOBS=$(nproc) pixi run configure
# pixi run build-openmm   # Fast incremental C++ + PythonInstall rebuild
```

*(Pixi activation automatically sets `OPENMM_PLUGIN_DIR="$CONDA_PREFIX/lib/plugins"` and prepends `$CONDA_PREFIX/lib` to `LD_LIBRARY_PATH` on `linux-64`.)*

### 3.3 Automated Colab / GCP Script (`scripts/colab_cuda_verify.sh`)
The repository ships an automated end-to-end Pixi verification script (`scripts/colab_cuda_verify.sh`) that checks `nvidia-smi` / `nvcc`, bootstraps Pixi (no `apt-get`, `venv`, or `virtualenv`), runs `pixi install`, syncs `openmm` (`cphmd-aho2022`), runs `pixi run build`, runs `pixi run verify-platforms` and `OMM_CPH_PLATFORMS=Reference,CPU,CUDA pixi run test`, and executes `pixi run benchmark` on `CUDA`:

```bash
# Default run (3000 waters, 2000 timed steps)
bash scripts/colab_cuda_verify.sh

# Or customize water count / steps / parallel build jobs / OpenCL / CTest:
BENCH_WATERS=3000 BENCH_STEPS=2000 BUILD_JOBS=$(nproc) bash scripts/colab_cuda_verify.sh
```

Or run the verification commands manually after building:
```bash
# Verify CUDA platform is detected
pixi run verify-platforms

# Run full core + end-to-end suite on Reference, CPU, and CUDA
OMM_CPH_PLATFORMS=Reference,CPU,CUDA pixi run test

# Also verify OpenMM's native CUDA nonbonded & PME tests (if configured with BUILD_TESTING=ON)
pixi run ctest --test-dir openmm/build -R "CudaNonbonded|CudaPme" --output-on-failure
```

### 3.4 $\mathcal{O}(1)$ Scaling Benchmark Protocol (`scripts/benchmark_scaling.py`)
`scripts/benchmark_scaling.py` builds a deterministic explicit TIP3P + 7-atom solute + `BUF` ($M=20$) PME box with identical total atom counts for fixed-charge MD (verifying zero overhead from `#ifdef COMPUTE_ELECTROSTATIC_POTENTIAL` compile-time guards) and CpHMD across `--site-counts 1 10 50 100`:

```bash
pixi run benchmark -- \
  --n-waters 3000 \
  --steps 2000 \
  --warmup-steps 200 \
  --site-counts 1 10 50 100 \
  --json-out cuda_scaling_benchmark.json
```

**Verification checks**:
- Throughput remains flat ($\mathcal{O}(1)$) from `1` to `100` titratable sites.
- Record base overhead vs. fixed-charge MD (compare with Metal's ~35–39% base offset prior to `isTitratable` atomic guards).
- Run `tests/test_cphmd_core.py` on `CUDA` to verify analytical $\partial V / \partial \lambda$ vs. numerical finite differences and multi-step dynamics parity with `Reference` (including native `double` `cph_df` arithmetic under `__CUDA_ARCH__`/`USE_HIP` in `constantPH.cc` under `--use_fast_math`).
