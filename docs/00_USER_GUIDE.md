# OpenMM constant-pH user guide

This guide explains how to build the experimental OpenMM 8.7.0 constant-pH fork (`spencercguo/openmm`, branch `cphmd-aho2022`), install the `omm_cph` Python workflow package, run constant-pH simulations and calibrations in Python, and resolve common build and runtime errors.

## Prerequisites

The workspace defines a locked [Pixi](https://pixi.sh) environment in `pyproject.toml` (`[tool.pixi.workspace]`) and `pixi.lock` using `conda-forge` (`osx-arm64`, `osx-64`, and `linux-64`). Pixi installs Python (`>=3.11,<3.14`), `cmake`, `ninja`, `swig`, `doxygen`, `cython`, `numpy`, `scipy`, `pytest`, `setuptools`, `wheel`, `pip`, and an editable install of `omm_cph` automatically—no `brew` build packages, `apt-get`, `python3 -m venv`, or `pip` setup is needed.

Only minimal system prerequisites are required before running `pixi install`:

| Component | macOS (Apple Silicon) | Linux (NVIDIA CUDA) | Notes |
| :--- | :--- | :--- | :--- |
| **C++ compiler** | Apple `clang++` (`xcode-select --install`) | `g++` ≥ 8 | Requires C++17 support and GCC 8+ (the AVX headers use `_mm256_setr_m128i`, missing in older GCC; preinstalled on Colab). Check with `g++ --version`; the build fails with "`_mm256_setr_m128i` was not declared in this scope" on GCC 7 or older |
| **GPU toolchain** | Apple `Metal` & `OpenCL` frameworks (Xcode CLT) | NVIDIA driver (`nvidia-smi`) & CUDA Toolkit (`nvcc`) | `scripts/colab_cuda_verify.sh` checks `nvidia-smi` and `nvcc` |
| **Package & task runner** | `pixi` (`brew install pixi` or `install.sh`) | `pixi` (`curl -fsSL https://pixi.sh/install.sh \| bash`) | Provisions all build & Python tools in `.pixi/envs/default` |
| **Pixi-managed tools** | `cmake`, `ninja`, `swig`, `doxygen`, `cython`, Python 3.11–3.13, `numpy`, `scipy`, `pytest`, `omm_cph` | Same | Locked in `pixi.lock` (`conda-forge`); no manual `venv` or `pip` needed |

## Install from source

`pixi install` creates the `.pixi/envs/default` environment and installs `omm_cph` in editable mode. `pixi run build` invokes `scripts/build_openmm.sh` to clone the OpenMM 8.7.0 fork (`cphmd-aho2022`) into `openmm/` if absent, configure CMake/Ninja for your OS and GPU, and install the C++ libraries, plugins, and Python SWIG bindings directly into `$CONDA_PREFIX` (`.pixi/envs/default`). Pixi activation (`[tool.pixi.activation.env]`) automatically sets `OPENMM_PLUGIN_DIR` (and prepends `$CONDA_PREFIX/lib` to `LD_LIBRARY_PATH` on `linux-64`), so no manual environment exports are required inside `pixi run` or `pixi shell`.

### Option A: macOS Apple Silicon (Reference, CPU, OpenCL, and Metal)

Follow these steps to compile OpenMM with `Reference`, `CPU` (including `cpupme`), `OpenCL`, and `Metal` support on Apple Silicon macOS.

1. Install Xcode Command Line Tools (if not already present) and Pixi:

   ```bash
   xcode-select --install
   brew install pixi
   ```

   *(Alternatively, install Pixi via `curl -fsSL https://pixi.sh/install.sh | bash`.)*

2. Clone `openmm-constantph` and create the locked Pixi environment:

   ```bash
   git clone https://github.com/spencercguo/openmm-constantph.git
   cd openmm-constantph
   pixi install
   ```

3. Clone (if absent), configure, build, and install OpenMM (`Reference`, `CPU`, `OpenCL`, `Metal`, `PME`, and Python SWIG bindings) into `.pixi/envs/default`:

   ```bash
   pixi run build
   ```

4. Optional incremental rebuilds and custom CMake options:

   - After editing OpenMM C++ or kernel source files under `openmm/`, run a fast incremental rebuild:

     ```bash
     pixi run build-openmm
     ```

   - To reconfigure CMake with custom flags (for example, enabling OpenMM's CTest suite, C/Fortran wrappers, or capping parallel jobs), pass environment overrides to `pixi run configure` and rebuild:

     ```bash
     BUILD_TESTING=ON BUILD_JOBS=8 pixi run configure
     pixi run build-openmm
     ```

     Supported overrides in `scripts/build_openmm.sh` include `OPENMM_REPO`, `OPENMM_BRANCH`, `OPENMM_DIR`, `BUILD_DIR`, `INSTALL_DIR`, `BUILD_JOBS`, `BUILD_TESTING`, `BUILD_C_FORTRAN_WRAPPERS`, `BUILD_OPENCL`, `BUILD_CUDA`, and `BUILD_METAL`.

### Option B: Linux NVIDIA GPU or Google Colab (Reference, CPU, and CUDA)

On a Linux GPU host or Google Colab runtime with `g++`, `nvidia-smi`, and `nvcc` available, you can run the automated Pixi-powered verification script or execute the Pixi tasks directly.

To run the automated setup, build, test, and `CUDA` scaling benchmark script (`scripts/colab_cuda_verify.sh` auto-installs `pixi` and runs `pixi install`, `pixi run build`, `pixi run verify-platforms`, `pixi run test`, and `pixi run benchmark`):

```bash
# From inside a cloned openmm-constantph repository:
bash scripts/colab_cuda_verify.sh

# Or from a fresh Colab / cloud runtime without cloning first:
bash <(curl -fsSL https://raw.githubusercontent.com/spencercguo/openmm-constantph/main/scripts/colab_cuda_verify.sh)
```

The script accepts environment overrides including `CPH_REPO`, `CPH_BRANCH` (default `main`), `OPENMM_REPO`, `OPENMM_BRANCH` (default `cphmd-aho2022`), `BUILD_JOBS`, `BUILD_TESTING` (default `OFF`), `BUILD_OPENCL` (default `OFF` on Linux), `BENCH_WATERS` (default `3000`), and `BENCH_STEPS` (default `2000`).

To run the Pixi workflow manually on Linux:

1. Ensure `g++` (version 8 or newer) and the CUDA Toolkit (`nvcc`) are installed, then install Pixi if not already present:

   ```bash
   curl -fsSL https://pixi.sh/install.sh | bash
   export PATH="$HOME/.pixi/bin:$PATH"
   ```

2. Clone `openmm-constantph`, resolve the Pixi environment, and build OpenMM:

   ```bash
   git clone https://github.com/spencercguo/openmm-constantph.git
   cd openmm-constantph
   pixi install
   pixi run build
   ```

   On Linux, `scripts/build_openmm.sh` automatically sets `BUILD_CUDA=ON` when `nvcc` is found (on `PATH` or at `/usr/local/cuda/bin/nvcc`), with `BUILD_OPENCL=OFF` and `BUILD_METAL=OFF`. To also enable OpenCL on Linux, run `BUILD_OPENCL=ON pixi run configure && pixi run build-openmm`. Because `[tool.pixi.activation.env]` sets `OPENMM_PLUGIN_DIR` and `[tool.pixi.target.linux-64.activation.env]` sets `LD_LIBRARY_PATH`, no manual `export` commands are needed inside `pixi run` or `pixi shell`.

### Verify your installation

Confirm that Pixi's Python loads the newly built OpenMM 8.7.0 package from `.pixi/envs/default` and detects every compiled platform, then run the `pytest` suite and optional $O(1)$ scaling benchmark.

1. Inspect the loaded OpenMM path and platform list:

   ```bash
   pixi run verify-platforms
   ```

2. Run the test suite (`tests/test_cphmd_core.py`, `tests/test_end_to_end_workflow.py`, and `tests/test_workflow_units.py`) or scaling benchmark:

   ```bash
   # Fast pure-Python workflow unit tests
   pixi run test-unit

   # Full multi-platform test suite (Reference,CPU,OpenCL,Metal on macOS arm64; Reference,CPU,CUDA on Linux)
   pixi run test

   # Override target platforms explicitly
   OMM_CPH_PLATFORMS=Reference pixi run test

   # Run the GPU O(1) scaling benchmark (Metal on macOS arm64; CUDA on Linux)
   pixi run benchmark
   ```

   On macOS Apple Silicon, run `pixi run test` and `pixi run benchmark` in a standard interactive terminal outside macOS app sandboxes so `OpenCL` and `Metal` can query GPU devices. To run custom Python scripts interactively in the environment, enter `pixi shell` or prefix commands with `pixi run python ...`.

   On Apple Silicon macOS, all 84 tests (54 core kernel tests, 16 end-to-end workflow tests, and 14 workflow unit tests) pass across `Reference`, `CPU`, `OpenCL`, and `Metal`.

## Worked Python examples

The examples below cover both the low-level `openmm.ConstantPHForce` C++ wrapper API and the high-level `omm_cph` workflow modules.

### Example 1: Use the low-level `openmm.ConstantPHForce` API

Use `openmm.ConstantPHForce` directly when you want full manual control over group types, atom indices, initial $\lambda$ coordinates, scaled 1–4 exceptions, and `Context` queries (`getLambdas`, `getDvdl`, and `getDvdlComponents`).

```python
import openmm
import openmm.unit as unit

# Build a minimal system containing:
# - 2-state site (atoms 0, 1, 2; Q(lam=0)=0, Q(lam=1)=-1 e)
# - 3-state multisite residue (atoms 3, 4, 5; states Q=[+1, 0, 0] e)
# - 2 collective buffer particles (atoms 6, 7; q_min=-0.5 e, q_max=+0.5 e)
system = openmm.System()
for _ in range(8):
    system.addParticle(12.011)

nb = openmm.NonbondedForce()
nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
# Initial charges match initial lambdas: site0=0 ([0.6, -0.3, -0.3]),
# site1=[1,0,0] ([0.5, 0.5, 0.0]), and 2 buffers at lam=0 (q=-0.5 each) -> Q_tot = 0
init_charges = [0.6, -0.3, -0.3, 0.5, 0.5, 0.0, -0.5, -0.5]
for q in init_charges:
    nb.addParticle(q, 0.34, 0.30)

# Ensure a 1-4 exception exists even if initial chargeProd is zero
nb.addException(0, 2, 0.5 * 0.6 * (-0.3), 0.25, 0.05)
system.addForce(nb)

cph = openmm.ConstantPHForce()
cph.setPH(4.5)
cph.setTemperature(300.0 * unit.kelvin)
cph.setLambdaMass(5.0 * unit.kilojoule_per_mole * unit.picosecond**2)
cph.setThermostatTau(2.0 * unit.picosecond)
cph.setUseMultiStateConstraints(True)
cph.setUseChargeConstraints(True)
cph.setRandomNumberSeed(2025)

# Register a 2-state group type
g_two = cph.addGroupType("TWO_STATE", 1, [0.6, -0.3, -0.3])
cph.setGroupTypeStateParameters(
    g_two, 0, [0.4, -0.7, -0.7], 3.65, [-30.711, 557.15, -150.29, 178.81]
)

# Register a 3-state multisite group type (reference state tracks simulation pH)
g_three = cph.addGroupType("THREE_STATE", 3, [0.0, 0.0, 0.0])
cph.setGroupTypeStateParameters(g_three, 0, [0.5, 0.5, 0.0], 4.5, [0.0])
cph.setGroupTypeStateParameters(g_three, 1, [0.3, -0.3, 0.0], 6.92, [0.0])
cph.setGroupTypeStateParameters(g_three, 2, [-0.3, 0.3, 0.0], 6.53, [0.0])

# Register the collective buffer group type
g_buf = cph.addGroupType("BUF", 1, [-0.5])
cph.setGroupTypeStateParameters(g_buf, 0, [0.5], 4.5, [0.0])

# Add concrete site instances and register the 1-4 pair involving titratable atoms
cph.addSite(g_two, [0, 1, 2], [0.0], barrier=5.0, chargeConstraintGroup=0)
cph.addSite(g_three, [3, 4, 5], [1.0, 0.0, 0.0], barrier=5.0, chargeConstraintGroup=0)
cph.addSite(
    g_buf,
    [6, 7],
    [0.0],
    barrier=0.0,
    chargeConstraintGroup=0,
    isBuffer=True,
    bufferMultiplier=2,
)
cph.addScaled14Exception(0, 2, 0.5)
system.addForce(cph)

positions = [openmm.Vec3(0.4 * i, 0.0, 0.0) for i in range(8)] * unit.nanometer
integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
integrator.setRandomNumberSeed(2025)
context = openmm.Context(
    system, integrator, openmm.Platform.getPlatformByName("Reference")
)
context.setPositions(positions)
context.setVelocitiesToTemperature(300.0, 2025)

integrator.step(50)
context.getState(getForces=True)

lambdas = list(cph.getLambdas(context))
dvdl = cph.getDvdl(context).value_in_unit(unit.kilojoule_per_mole)
dvdl_elec, dvdl_mm, dvdl_ph, dvdl_dwp = cph.getDvdlComponents(context)
print("lambdas:", lambdas)
print("total dV/dlambda (kJ/mol):", list(dvdl))
print("dV_elec/dlambda (kJ/mol):", list(dvdl_elec.value_in_unit(unit.kilojoule_per_mole)))
```

### Example 2: Build and run a solvated system with `omm_cph`

`ConstantPHBuilder` automates residue registration, 1–4 exception discovery (including zero-charge dummy hydrogens), collective `BUF` particle insertion or water repurposing with Buslaev et al. (2022) Lennard-Jones parameters, `CustomNonbondedForce` exclusion synchronization, and carboxyl C–O–H dihedral barrier lowering. `ConstantPHSimulation` wraps `openmm.app.Simulation` with minimization (automatically freezing $\lambda$), equilibration, `LambdaReporter`, and ZIP checkpoints storing both Cartesian and $\lambda$ state.

```python
import openmm
import openmm.app as app
import openmm.unit as unit

from omm_cph import (
    ConstantPHBuilder,
    ConstantPHSimulation,
    LambdaReporter,
    default_charmm36m_library,
)

# Load a solvated PDB whose titratable residues contain protonated hydrogens
# (for example HD2 on ASP, HE2 on GLU, and HD1/HE2 on HSP)
pdb = app.PDBFile("solvated_protein.pdb")
forcefield = app.ForceField("charmm36.xml", "charmm36/water.xml")
modeller = app.Modeller(pdb.topology, pdb.positions)
system = forcefield.createSystem(
    modeller.topology,
    nonbondedMethod=app.PME,
    nonbondedCutoff=0.9 * unit.nanometer,
    constraints=app.HBonds,
)
nb_force = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))

builder = ConstantPHBuilder(
    library=default_charmm36m_library(),
    pH=5.0,
    temperature=300.0,
    lambda_mass=5.0,
    thermostat_tau=2.0,
    use_charge_constraints=True,
    use_multisite_constraints=True,
    random_seed=2025,
)

# Register ASP, GLU, and HIS residues
for res in modeller.topology.residues():
    if res.name in ("ASP", "ASPP", "ASH", "GLU", "GLUP", "GLUH", "HIS", "HSP", "HSD", "HSE"):
        builder.register_site_from_residue(modeller.topology, res)

# Compute recommended buffer count M and insert/repurpose BUF particles
n_buf = builder.recommended_buffer_count(nonbonded_force=nb_force)
buf_indices, _ = builder.add_buffer_particles(
    modeller,
    modeller.positions,
    system,
    nb_force,
    n_buffers=n_buf,
    min_solute_distance_nm=0.6,
    use_buslaev_water_lj=True,
)
print(f"Registered {len(buf_indices)} BUF particles")

# Cap ASP/GLU carboxyl C-O-H dihedral barriers at 4.0 kJ/mol for fast syn/anti sampling
n_torsions = builder.lower_carboxyl_dihedral_barriers(
    system, modeller.topology, target_barrier_kj=4.0
)
print(f"Lowered {n_torsions} carboxyl torsion terms")

# Build ConstantPHForce, discover 1-4 pairs, and synchronize CustomNonbondedForce exclusions
cph_force, site_metas = builder.build_constant_ph_force(
    system, modeller.topology, nb_force, coulomb14_scale=1.0
)

integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
integrator.setRandomNumberSeed(2025)
cph_sim = ConstantPHSimulation(
    modeller.topology,
    system,
    integrator,
    cph_force,
    platform=openmm.Platform.getPlatformByName("Metal"),
    positions=modeller.positions,
    multisite_ph_tracking_states=builder.ph_tracking_states,
)

# Minimize Cartesian coordinates with lambda frozen, then equilibrate and run production
cph_sim.minimize(tolerance=10.0, maxIterations=500)
cph_sim.equilibrate(steps=5000, freeze_lambda=True, temperature=300.0)

csv_reporter = LambdaReporter(
    "lambda_traj.csv",
    reportInterval=100,
    cph_force=cph_force,
    report_dvdl=True,
    report_energies=True,
)
cph_sim.reporters.append(csv_reporter)
cph_sim.run_production(steps=50000)
csv_reporter.close()

# Save and later restore full Cartesian + lambda checkpoint
cph_sim.save_checkpoint("cph_checkpoint.zip")
cph_sim.load_checkpoint("cph_checkpoint.zip")
```

### Example 3: Calibrate a model compound with thermodynamic integration

Before running production $\text{p}K_a$ predictions, calibrate `dvdl_coefficients` for your exact force field, water model, and electrostatic cutoff or PME settings. `run_ti_calibration_1d` sweeps fixed-$\lambda$ windows in `calibrationMode=True` and fits the polynomial; `inverse_boltzmann_refinement_1d` then flattens any residual PMF in free-$\lambda$ simulations at $\text{pH} = \text{p}K_{a,\text{ref}}$ with `barrier=0.0`.

```python
import numpy as np
import openmm

from omm_cph import (
    ConstantPHBuilder,
    ConstantPHSimulation,
    default_charmm36m_library,
    evaluate_1d_dvdl,
    inverse_boltzmann_refinement_1d,
    run_ti_calibration_1d,
    save_parameter_library,
)

# Assume modeller, system, and nb_force hold a solvated blocked model compound (for example ACE-ASP-NH2)
lib = default_charmm36m_library()
builder = ConstantPHBuilder(
    library=lib,
    pH=3.65,
    temperature=300.0,
    calibration_mode=True,
    use_charge_constraints=True,
    random_seed=42,
)
asp_res = next(r for r in modeller.topology.residues() if r.name in ("ASP", "ASPP", "ASH"))
builder.register_site_from_residue(modeller.topology, asp_res, barrier=0.0)
builder.add_buffer_particles(modeller, modeller.positions, system, nb_force, n_buffers=2)
builder.lower_carboxyl_dihedral_barriers(system, modeller.topology)
cph_force, _ = builder.build_constant_ph_force(system, modeller.topology, nb_force)

integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
cph_sim = ConstantPHSimulation(
    modeller.topology,
    system,
    integrator,
    cph_force,
    platform=openmm.Platform.getPlatformByName("CPU"),
    positions=modeller.positions,
)
cph_sim.minimize(maxIterations=200)
cph_sim.context.setVelocitiesToTemperature(300.0, 42)

# Reuse the pre-equilibrated Context across fixed-lambda windows (keep Q_tot == 0 via BUF lambda)
# For ASP (Q: 0 -> -1 e) with 2 BUFs (q: -0.5 -> +0.5 e each, total deltaQ = +2 e),
# q_buf_total(lam_buf) = -2 * 0.5 + 2 * lam_buf = lam_asp -> lam_buf = 0.5 + 0.5 * lam_asp
def create_context_fn(lam_asp: float):
    lam_buf = 0.5 + 0.5 * lam_asp
    cph_force.setLambdas(cph_sim.context, [float(lam_asp), float(lam_buf)])
    return cph_sim.simulation

lam_grid = np.linspace(-0.1, 1.1, 13)
cal_res = run_ti_calibration_1d(
    create_context_fn=create_context_fn,
    cph_force=cph_force,
    lambda_grid=lam_grid,
    equilibration_steps=5000,
    production_steps=25000,
    sample_interval=50,
    degree=6,
    n_blocks=5,
    site_index=0,
)
print("TI fit RMSD (kJ/mol):", cal_res.fit_rmsd)

# Install TI coefficients and run short free-lambda sampling for Inverse-Boltzmann refinement
cph_force.setGroupTypeStateParameters(
    0, 0, lib.residues["ASP"].ordered_state_charges(0), 3.65, cal_res.coefficients
)
cph_force.setSiteBarrier(0, 0.0)
cph_force.setCalibrationMode(False)
cph_force.updateParametersInContext(cph_sim.context)
cph_sim.set_lambdas([0.5, 0.75])

samples = []
for _ in range(5000):
    cph_sim.run_production(10)
    samples.append(float(cph_sim.get_lambdas()[0]))

refined_coeffs, flatness_kj = inverse_boltzmann_refinement_1d(
    lambda_samples=samples,
    temperature=300.0,
    current_coeffs=cal_res.coefficients,
    degree=6,
    n_bins=50,
    damping=0.5,
    lambda_range=(-0.05, 1.05),
    min_counts=5,
)
print("Residual PMF flatness error (kJ/mol):", flatness_kj)

# Persist the calibrated ParameterLibrary to JSON
lib.residues["ASP"].states[0].dvdl_coefficients = refined_coeffs
lib.residues["ASP"].calibrated = True
save_parameter_library(lib, "calibrated_charmm36m.json")
```

For $K$-state multisite residues such as 3-state `HIS`, pass your simplex grid and averaged $\langle \partial V_{\text{elec}} / \partial \lambda_k \rangle$ matrix to `fit_multisite_calibration_polynomial(lambda_grid, mean_dvdl_per_coord, num_states=3, max_degree=6)` to obtain conservative polynomial coefficients for all $K$ states.

### Example 4: Run a pH titration series and fit $\text{p}K_a$

Use `ConstantPHSimulation.run_ph_series` to sweep across target pH values (automatically updating `pH` and any multisite pH-tracking reference states via `updateParametersInContext`), then compute deprotonation fractions and fit Henderson–Hasselbalch or Hill curves.

```python
import numpy as np

from omm_cph import (
    compute_multisite_populations,
    compute_protonation_fraction,
    fit_titration_curve,
)

ph_values = [2.5, 3.5, 4.5, 5.5, 6.5]
series = cph_sim.run_ph_series(
    pH_values=ph_values,
    steps_per_ph=50000,
    equilibration_steps_per_ph=10000,
    report_interval=100,
    output_dir="titration_trajectories",
)

# Analyze coordinate 0 (for example a 2-state ASP residue)
deprot_fracs = []
stderrs = []
for ph in ph_values:
    traj_site0 = series[ph][:, 0]
    prot_res = compute_protonation_fraction(
        traj_site0, low_cutoff=0.2, high_cutoff=0.8, n_blocks=5
    )
    deprot_fracs.append(prot_res.deprot_fraction)
    stderrs.append(prot_res.deprot_stderr)
    print(
        f"pH {ph:.1f}: S_deprot={prot_res.deprot_fraction:.3f} +/- {prot_res.deprot_stderr:.3f}, "
        f"transitions={prot_res.n_transitions}"
    )

fit = fit_titration_curve(ph_values, deprot_fracs, stderrs=stderrs, fix_hill_n=False)
print(
    f"Fitted pKa = {fit.pka:.2f} +/- {fit.pka_stderr:.2f}, "
    f"Hill n = {fit.hill_n:.2f} +/- {fit.hill_n_stderr:.2f}, R^2 = {fit.r_squared:.4f}"
)

# For a 3-state multisite residue (for example coordinates 1..3 for HIS), compute state populations:
# his_pop = compute_multisite_populations(series[6.5][:, 1:4], low_cutoff=0.2, high_cutoff=0.8)
```

## Feature support matrix and known limitations

Review the detailed support matrix, force-field requirements, and parameter calibration status before designing production studies.

| Capability | Status | Details and caveats |
| :--- | :--- | :--- |
| **`Reference` platform** | Verified | Double-precision reference kernels for `NoCutoff`, `CutoffNonPeriodic`, `CutoffPeriodic`, and `PME` |
| **`CPU` platform (`cpupme`)** | Verified | SIMD `CpuNonbondedForceFvec` potential accumulation and `cpupme` charge derivatives (`includeChargeDerivatives=true`); zero overhead when `ConstantPHForce` is absent |
| **`OpenCL` and `Metal` platforms** | Verified | Unified `platforms/common` GPU kernels using portable double-float (`cph_df`) arithmetic so Apple Silicon `Metal` avoids raw `double` shaders |
| **`CUDA` platform** | Verified | Verified on Google Colab NVIDIA GPU (`67/67` tests passing across `Reference`/`CPU`/`CUDA`); `cph_df` uses native IEEE-754 `double` arithmetic under `__CUDA_ARCH__` to stay immune to `--use_fast_math` |
| **`HIP` platform** | Implemented, hardware-untested | Symmetric `platforms/common` + `platforms/hip` kernels (`USE_HIP` uses native `double` in `cph_df`); awaits AMD GPU hardware testing |
| **On-device GPU PME** | Supported | `useCpuPme` is automatically disabled in `CommonCalcNonbondedForce` whenever `ConstantPHForce` is present so PME potential gather stays on the GPU |
| **Scaled 1–4 exceptions** | Supported | Dynamically updates `chargeProd` for registered 1–4 pairs, including pairs with initial `chargeProd == 0` and `epsilon == 0` (dummy hydrogens) |
| **Multisite and charge constraints** | Supported | Enforces $\sum_k \lambda_k = 1$ per multisite residue and $\sum q_i(\lambda) = Q_{\text{tot}}$ per non-negative `chargeConstraintGroup` via Gram projection |
| **Non-electrostatic terms** | Not $\lambda$-interpolated | Lennard-Jones and bonded parameters remain fixed across protonation states, matching Aho et al. (2022) |
| **C and Fortran wrappers** | Supported | `OPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=ON` is supported (`ConstantPHForce::computeDwpParameters` is skipped in `openmm/wrappers/generateWrappers.py`); disabled by default in `scripts/build_openmm.sh` for faster builds |
| **pH-REMD and Amber templates** | Supported | Exact Metropolis pH-REMD (`PHReplicaExchange` in `omm_cph/remd.py`) and Amber ff14SB RESP charge library (`default_amber14sb_library()`, `coulomb14_scale = 1/1.2`, uncalibrated placeholders) are included |

### Force-field and water-model notes

- **CHARMM36 water Lennard-Jones (`charmm36/water.xml` versus `amber14/tip3p.xml`)**: In OpenMM, `charmm36/water.xml` places water Lennard-Jones interactions inside a `CustomNonbondedForce` (with `NonbondedForce` holding only electrostatics and solute Lennard-Jones), whereas `amber14/tip3p.xml` places water Lennard-Jones directly inside `NonbondedForce`. When `ConstantPHBuilder.build_constant_ph_force()` discovers 1–4 exceptions or inserts `BUF` particles, it automatically copies all `NonbondedForce` exceptions as exclusions into every `CustomNonbondedForce` in the `System` so OpenMM platform validation succeeds.
- **Protonated residue templates**: Ensure all titratable hydrogens (such as `HD2` on `ASP`, `HE2` on `GLU`, `HD1` and `HE2` on `HSP`, `HZ3` on `LYS`, `HH` on `TYR`, and `HG1` on `CYS`) are present in your input `Topology` before calling `register_site_from_residue()`.

### Calibration status of built-in residues

- `calibrated_charmm36m_library()` loads the bundled OpenMM CHARMM36m + TIP3P Metal-calibrated parameter set (`omm_cph/data/charmm36m_tip3p_calibrated.json`, `calibrated=True` for `BUF`, `ASP`, `GLU`, 3-state `HIS`, `LYS`, `TYR`, `CYS`; see `docs/calibration_charmm36m_report.json`). For tighter $\pm 0.1$ pH unit production polishing via multi-ns CUDA sampling, run `bash scripts/colab_calibrate_charmm36m.sh`.
- `default_charmm36m_library()` and `default_amber14sb_library()` provide uncalibrated charge templates (`calibrated=False`) for custom calibration workflows. For step-by-step instructions on calibrating Amber ff14SB, non-standard residues, or small-molecule ligands with `scripts/calibrate_compound.py` (Pixi task `calibrate-compound`), see [07_PARAMETERIZING_NEW_COMPOUNDS.md](07_PARAMETERIZING_NEW_COMPOUNDS.md).

| Group type | States | Reference $\text{p}K_a$ | Default `dvdl_coefficients` source | `calibrated` flag |
| :--- | :--- | :--- | :--- | :--- |
| `ASP` | 2-state (`ASPP` $\to$ `ASP`) | `3.65` | `gromacs-constantph` reference test coefficients | `False` |
| `GLU` | 2-state (`GLUP` $\to$ `GLU`) | `4.25` | `gromacs-constantph` reference test coefficients | `False` |
| `HIS` | 3-state (`HSP`, `HSD`, `HSE`) | `[None, 6.92, 6.53]` | `[0.0]` placeholder | `False` |
| `LYS` | 2-state (`LYS` $\to$ `LSN`) | `10.4` | `[0.0]` placeholder | `False` |
| `TYR` | 2-state (`TYR` $\to$ phenolate) | `9.8` | `[0.0]` placeholder | `False` |
| `CYS` | 2-state (`CYS` $\to$ `CYSD`) | `8.55` | `[0.0]` placeholder | `False` |
| `BUF` | Collective buffer (`[-0.5, +0.5]` e) | Tracks simulation `pH` | `[0.0]` placeholder | Not applicable |

## Troubleshooting

Use the following resolutions if you encounter build, platform initialization, or simulation errors.

### `Unable to determine number of GPU cores` on macOS

- **Symptom**: Running `OpenCL` or `Metal` tests or benchmarks raises `OpenMMException: Unable to determine number of GPU cores` (thrown by `MetalContext.cpp`).
- **Cause**: A macOS app sandbox or restricted subprocess environment is blocking Metal and OpenCL GPU device queries.
- **Fix**: Run your command from a standard interactive terminal session or outside the sandbox environment.

### `All Forces must have identical exclusions`

- **Symptom**: Creating an OpenMM `Context` throws `OpenMMException: All Forces must have identical exclusions` (for example from `CpuPlatform.cpp`).
- **Cause**: You added 1–4 exceptions to `NonbondedForce` (for instance for zero-charge dummy hydrogens) or added a `CustomNonbondedForce` (such as `charmm36/water.xml` or Buslaev `BUF` water Lennard-Jones), and the exclusion lists no longer match across every `NonbondedForce` and `CustomNonbondedForce` in the `System`.
- **Fix**: Use `ConstantPHBuilder.build_constant_ph_force()`, which synchronizes all `NonbondedForce` exceptions into every `CustomNonbondedForce` automatically. If you construct forces manually, call `custom_nb.addExclusion(p1, p2)` for every pair in `nonbonded_force.getExceptionParameters(i)` before creating the `Context`.

### `Lambda coordinate ... left parameterized bounds (-0.15, 1.15)`

- **Symptom**: During MD integration, `ConstantPHMath.cpp` raises an `OpenMMException` stating that a lambda coordinate left parameterized bounds `(-0.15, 1.15)`.
- **Cause**: The site is using uncalibrated `[0.0]` placeholder `dvdl_coefficients` (causing large uncompensated electrostatic forces $\partial V_{\text{elec}} / \partial \lambda$ that overwhelm the double-well walls), the simulation was not minimized or equilibrated before releasing $\lambda$, or `lambdaMass` is too small for the chosen timestep.
- **Fix**: Calibrate `dvdl_coefficients` for your force field and electrostatic settings via `omm_cph.calibration` before running free-$\lambda$ dynamics, minimize and equilibrate with `freeze_lambda=True` first, and verify that `BUF` buffer count $M$ is large enough (`recommended_buffer_count()`) to neutralize all protonation states without saturating $\lambda_{\text{buf}}$. For debugging only, you can disable the runtime guard with `cph_force.setCheckLambdaBounds(False)`.

### `PythonInstall` fails or CMake uses stale tool/prefix paths

- **Symptom**: Running `PythonInstall` fails during SWIG wrapper generation (for example complaining that `doxygen` or `swig` is missing), or CMake links against a previous `.venv` / system Python instead of `.pixi/envs/default`.
- **Cause**: OpenMM's SWIG wrapper generator requires `doxygen` and `swig` (both installed in `.pixi/envs/default`), or `openmm/build/CMakeCache.txt` still holds paths from an earlier build outside Pixi.
- **Fix**: Always configure and build through Pixi (`pixi run configure` / `pixi run build`) rather than bare system `cmake`. `scripts/build_openmm.sh` automatically clears `CMakeCache.txt` when the install prefix or Python path changes; if stale cache state persists, remove `openmm/build` and run `pixi run build` (or run `pixi run configure && pixi run build-openmm`).

### Wrong OpenMM installation or missing `ConstantPHForce`

- **Symptom**: `import openmm` succeeds, but `openmm.ConstantPHForce` is missing or expected platforms (`CPU`, `OpenCL`, `Metal`, `CUDA`) do not appear.
- **Cause**: You invoked a system or external `python` instead of the Pixi environment, `pixi run build` has not installed OpenMM into `.pixi/envs/default` yet, or an external `OPENMM_PLUGIN_DIR` / `PYTHONPATH` overrides Pixi's `[tool.pixi.activation.env]` setting (`$CONDA_PREFIX/lib/plugins`).
- **Fix**: Run commands with `pixi run ...` (or inside `pixi shell`), confirm `pixi run verify-platforms` shows `openmm.__file__` inside `.pixi/envs/default` and all compiled platforms are listed, and run `pixi run build` if OpenMM has not been built into the Pixi prefix yet. If you added a flag such as `BUILD_OPENCL=ON` on Linux, run `BUILD_OPENCL=ON pixi run configure && pixi run build-openmm`.
