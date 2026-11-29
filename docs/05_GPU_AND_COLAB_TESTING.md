# 05 — Multi-Platform Testing, GitHub Fork Setup, and GPU / Colab CUDA Verification

This guide covers:
1. Local testing on Apple Silicon macOS (`Reference`, `CPU`, `OpenCL`, `Metal`)
2. Managing the personal OpenMM GitHub fork (`cphmd-aho2022`)
3. Building and running CUDA verification tests and $\mathcal{O}(1)$ scaling benchmarks on Google Colab or GCP GPU instances

---

## 1. Local Apple Silicon macOS Testing

The local build (`openmm/build/`) compiles `Reference`, `CPU`, `OpenCL`, and `Metal` platforms along with Python 3.13 SWIG bindings installed into `/Users/Spencer/Documents/scratch/omm_cph/.venv/`.

### Selecting Platforms via `OMM_CPH_PLATFORMS`
`tests/test_cphmd_core.py` parameterizes its physics, finite-difference, constraint, conservation, and parameter-update tests over the comma-separated environment variable `OMM_CPH_PLATFORMS` (default: `Reference`).

```bash
# Reference only (double precision, fastest compile/test loop)
OMM_CPH_PLATFORMS=Reference \
  /Users/Spencer/Documents/scratch/omm_cph/.venv/bin/pytest \
  /Users/Spencer/Documents/scratch/omm_cph/tests/test_cphmd_core.py -v

# Reference + CPU
OMM_CPH_PLATFORMS=Reference,CPU \
  /Users/Spencer/Documents/scratch/omm_cph/.venv/bin/pytest \
  /Users/Spencer/Documents/scratch/omm_cph/tests/test_cphmd_core.py -v

# Full local Apple Silicon suite (Reference, CPU, OpenCL, Metal)
OMM_CPH_PLATFORMS=Reference,CPU,OpenCL,Metal \
  /Users/Spencer/Documents/scratch/omm_cph/.venv/bin/pytest \
  /Users/Spencer/Documents/scratch/omm_cph/tests/test_cphmd_core.py -v
```

### Precision Note (`Reference` vs. `CPU` / GPU)
- `Reference` executes nonbonded + PME math in `double` precision (`fd` step $h = 10^{-5}$, tolerance $10^{-6}$).
- `CPU`, `OpenCL`, `Metal`, `CUDA`, and `HIP` execute nonbonded + PME accumulation in single (`float32` / fixed-point) precision by default, so finite-difference checks automatically adjust step size ($h = 5 \times 10^{-3}$ for electrostatic FD, $10^{-4}$ for lambda-space FD) and tolerances ($10^{-3}$).
- On OpenMM `Metal`/`OpenCL` on macOS, ensure `OPENMM_PLUGIN_DIR` is not pointing to an older system OpenMM install—`.venv/bin/python` loads plugins from `/Users/Spencer/Documents/scratch/omm_cph/openmm/install/lib/plugins` via its compiled rpath/config. Verify with:
  ```bash
  /Users/Spencer/Documents/scratch/omm_cph/.venv/bin/python -c \
    "import openmm; print(openmm.__file__, [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())])"
  ```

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

### 3.3 Run CUDA Verification Suite
```bash
# Verify CUDA platform is detected
python -c "import openmm; print([openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())])"

# Run full core physics & dynamics suite on Reference, CPU, OpenCL, and CUDA
OMM_CPH_PLATFORMS=Reference,CPU,OpenCL,CUDA pytest tests/test_cphmd_core.py -v

# Also verify OpenMM's native CUDA nonbonded & PME tests still pass
ctest --test-dir openmm/build -R "CudaNonbonded|CudaPme" --output-on-failure
```

### 3.4 $\mathcal{O}(1)$ Scaling Benchmark Protocol (Step 8)
To verify Aho et al.'s (JCTC 2022) $\mathcal{O}(1)$ scaling claim on GPU (`CUDA` on Linux, `Metal` on macOS):
1. Construct a solvated PME benchmark box (~30,000–50,000 atoms, e.g., solvated protein/peptide + TIP3P water, 2 fs timestep with `HBonds` constraints).
2. Measure **baseline fixed-charge MD** throughput ($\text{ns/day}$) without `ConstantPHForce` (verifying 0% overhead from `#ifdef COMPUTE_ELECTROSTATIC_POTENTIALS` compile-time guards).
3. Measure **CpHMD** throughput ($\text{ns/day}$) as titratable site count scales across:
   $$N_{\text{sites}} \in \{1,\; 5,\; 10,\; 25,\; 50,\; 100\}$$
   plus a collective `BUF` site ($M = 20$).
4. **Acceptance criterion**:
   - Throughput remains flat ($\mathcal{O}(1)$) from $1 \to 100$ titratable sites.
   - Net CpHMD overhead relative to fixed-charge MD stays within **~1–5%** on GPU (`CUDA` / `Metal`).
   - Run cross-platform parity check comparing `CUDA` vs. `Reference` single-step $\partial V/\partial\lambda$ and $\phi_i$ on the benchmark snapshot (expected relative agreement $\sim 10^{-5}$ to $10^{-4}$ due to `float32` vs `float64`).
