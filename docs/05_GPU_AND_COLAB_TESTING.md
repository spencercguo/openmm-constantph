# 05 — Multi-Platform Testing, GitHub Fork Setup, and GPU / Colab CUDA Verification

This guide covers:
1. Local testing on Apple Silicon macOS (`Reference`, `CPU`, `OpenCL`, `Metal`) and measured $O(1)$ scaling results
2. Managing the personal OpenMM GitHub fork (`cphmd-aho2022`)
3. Building and running CUDA verification tests and $\mathcal{O}(1)$ scaling benchmarks on Google Colab or GCP GPU instances

---

## 1. Local Apple Silicon macOS Testing

The local build (`openmm/build/`) compiles `Reference`, `CPU`, `OpenCL`, and `Metal` platforms along with Python 3.13 SWIG bindings installed into `/Users/Spencer/Documents/scratch/omm_cph/.venv/`.

> [!WARNING]
> The macOS sandbox blocks `OpenCL` and `Metal` GPU device access. Run `OpenCL` / `Metal` pytest runs and GPU benchmarks outside the sandbox (standard terminal or `BypassSandbox=true`).

### Selecting Platforms via `OMM_CPH_PLATFORMS`
`tests/test_cphmd_core.py` and `tests/test_end_to_end_workflow.py` parameterize their physics, finite-difference, constraint, conservation, calibration, and titration tests over the comma-separated environment variable `OMM_CPH_PLATFORMS` (default: `Reference`).

```bash
# Reference only (double precision, fastest compile/test loop)
OMM_CPH_PLATFORMS=Reference \
  /Users/Spencer/Documents/scratch/omm_cph/.venv/bin/pytest \
  /Users/Spencer/Documents/scratch/omm_cph/tests/ -v

# Full local Apple Silicon suite (84/84 tests: 54 core + 16 end-to-end + 14 workflow unit tests)
OMM_CPH_PLATFORMS=Reference,CPU,OpenCL,Metal \
  /Users/Spencer/Documents/scratch/omm_cph/.venv/bin/pytest \
  /Users/Spencer/Documents/scratch/omm_cph/tests/ -v
```

### Precision & Apple Silicon Metal Kernel Notes
- `Reference` executes nonbonded + PME math in `double` precision (`fd` step $h = 10^{-5}$, tolerance $10^{-6}$).
- `CPU`, `OpenCL`, `Metal`, `CUDA`, and `HIP` execute nonbonded + PME accumulation in single (`float32` / 64-bit fixed-point) precision by default, so finite-difference checks automatically adjust step size ($h = 5 \times 10^{-3}$ for electrostatic FD, $10^{-4}$ for lambda-space FD) and tolerances ($10^{-3}$).
- **Metal double-float `cph_df`**: Apple Silicon Metal shaders do not support raw `double`. `platforms/common/src/kernels/constantPH.cc` uses portable double-float (`float2` `cph_df`) arithmetic when `USE_DOUBLE_PRECISION` is unset, achieving $\sim 10^{-14}$ precision in $\lambda$-space integration, Gram constraint projection, and $V^{\text{MM}}/V^{\text{pH}}/V^{\text{dwp}}$.
- **Metal `rewriteKernelArgs` constraint**: `platforms/common/src/kernels/pme.cc` uses nested `#ifdef COMPUTE_ELECTROSTATIC_POTENTIAL` / `#ifndef USE_LJPME` in `gridInterpolateForce`'s parameter list because `MetalContext::rewriteKernelArgs` (`MetalContext.cpp:344-345`) parses kernel arguments with regex `KERNEL void[\s\S]*?\(([\s\S]*?)\)` and truncates at `)`.
- **Current `CUDA` / `HIP` status**: `nonbonded.cu`, `nonbonded.hip`, `Cuda*`, and `Hip*` integration (`3e35bda`) mirrors `OpenCL` and `Metal` symmetrically, but has **not yet been compiled or tested on NVIDIA/AMD hardware**.
- Verify active plugin discovery with:
  ```bash
  /Users/Spencer/Documents/scratch/omm_cph/.venv/bin/python -c \
    "import openmm; print(openmm.__file__, [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())])"
  ```

### Measured Local $O(1)$ Scaling Results (`scripts/benchmark_scaling.py`)

Both `CPU` and `Metal` benchmarks run explicit TIP3P PME boxes (`cutoff_nm = 0.9`, `dt = 0.002 ps`, `n_buffers = 20`) with identical particle counts across fixed-charge baseline and $N_{\text{sites}} \in \{1, 10, 50, 100\}$:

```bash
# Metal GPU benchmark (9,720 atoms, 1,000 steps + 100 warmup)
/Users/Spencer/Documents/scratch/omm_cph/.venv/bin/python \
  /Users/Spencer/Documents/scratch/omm_cph/scripts/benchmark_scaling.py \
  --platform Metal --n-waters 3000 --steps 1000 --warmup-steps 100 \
  --site-counts 1 10 50 100 --json-out docs/benchmark_metal.json

# CPU benchmark (3,720 atoms, 200 steps + 20 warmup)
/Users/Spencer/Documents/scratch/omm_cph/.venv/bin/python \
  /Users/Spencer/Documents/scratch/omm_cph/scripts/benchmark_scaling.py \
  --platform CPU --n-waters 1000 --steps 200 --warmup-steps 20 \
  --site-counts 1 10 50 100 --json-out docs/benchmark_cpu.json
```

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
```bash
# Check GPU and CUDA toolkit
nvidia-smi
nvcc --version

# Install build tools (Ubuntu/Colab)
sudo apt-get update && sudo apt-get install -y cmake ninja-build swig doxygen python3-venv

# Clone personal OpenMM fork (cphmd-aho2022) and outer omm_cph repo
git clone -b cphmd-aho2022 https://github.com/spencercguo/openmm.git
# (Also copy or clone tests/test_cphmd_core.py and omm_cph/ into the workspace)

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip cython numpy scipy pytest wheel setuptools
```

### 3.2 Configure, Build, and Install OpenMM with CUDA
```bash
mkdir -p openmm/build openmm/install
cmake -S openmm -B openmm/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=$PWD/openmm/install \
  -DPYTHON_EXECUTABLE=$PWD/.venv/bin/python \
  -DSWIG_EXECUTABLE=$(which swig) \
  -DOPENMM_BUILD_CUDA_LIB=ON \
  -DOPENMM_BUILD_OPENCL_LIB=ON \
  -DOPENMM_BUILD_CPU_LIB=ON \
  -DOPENMM_BUILD_PME_PLUGIN=ON \
  -DOPENMM_BUILD_PYTHON_WRAPPERS=ON

cmake --build openmm/build --target install -j$(nproc)
cmake --build openmm/build --target PythonInstall -j$(nproc)
```

*(Note: on Colab/Linux, ensure OpenMM's `install/lib` is on `LD_LIBRARY_PATH` if needed: `export LD_LIBRARY_PATH=$PWD/openmm/install/lib:$LD_LIBRARY_PATH`.)*

### 3.3 Automated Colab / GCP Script (`scripts/colab_cuda_verify.sh`)
The repository ships an automated end-to-end CUDA verification script (`scripts/colab_cuda_verify.sh`) that checks `nvidia-smi` / `nvcc`, installs build dependencies, checks out `cphmd-aho2022`, builds `OpenMMCUDA` + `OpenMMOpenCL` + `OpenMMCPU` + `PythonInstall`, runs `OMM_CPH_PLATFORMS=Reference,CPU,CUDA pytest -v tests/`, and executes `scripts/benchmark_scaling.py` on `CUDA`:

```bash
# Default run (3000 waters, 2000 timed steps)
bash scripts/colab_cuda_verify.sh

# Or customize water count / steps / parallel build jobs:
BENCH_WATERS=3000 BENCH_STEPS=2000 BUILD_JOBS=$(nproc) bash scripts/colab_cuda_verify.sh
```

Or run the verification commands manually after building:
```bash
# Verify CUDA platform is detected
python -c "import openmm; print([openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())])"

# Run full core + end-to-end suite on Reference, CPU, OpenCL, and CUDA
OMM_CPH_PLATFORMS=Reference,CPU,OpenCL,CUDA pytest tests/ -v

# Also verify OpenMM's native CUDA nonbonded & PME tests still pass
ctest --test-dir openmm/build -R "CudaNonbonded|CudaPme" --output-on-failure
```

### 3.4 $\mathcal{O}(1)$ Scaling Benchmark Protocol (`scripts/benchmark_scaling.py`)
`scripts/benchmark_scaling.py` builds a deterministic explicit TIP3P + 7-atom solute + `BUF` ($M=20$) PME box with identical total atom counts for fixed-charge MD (verifying zero overhead from `#ifdef COMPUTE_ELECTROSTATIC_POTENTIAL` compile-time guards) and CpHMD across `--site-counts 1 10 50 100`:

```bash
python scripts/benchmark_scaling.py \
  --platform CUDA \
  --n-waters 3000 \
  --steps 2000 \
  --warmup-steps 200 \
  --site-counts 1 10 50 100 \
  --json-out cuda_scaling_benchmark.json
```

**Verification checks**:
- Throughput remains flat ($\mathcal{O}(1)$) from `1` to `100` titratable sites.
- Record base overhead vs. fixed-charge MD (compare with Metal's ~35–39% base offset prior to `isTitratable` atomic guards).
- Run `tests/test_cphmd_core.py` on `CUDA` to verify analytical $\partial V / \partial \lambda$ vs. numerical finite differences and multi-step dynamics parity with `Reference`.
