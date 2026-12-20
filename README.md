# OpenMM scalable constant-pH MD (`omm_cph`)

`omm_cph` implements continuous extended-Lagrangian constant-pH molecular dynamics ($\lambda$-dynamics) from Aho et al. (*J. Chem. Theory Comput.* 2022), Buslaev et al. (*J. Chem. Theory Comput.* 2022), and Jansen et al. (*J. Chem. Inf. Model.* 2024) inside an experimental OpenMM 8.7.0 fork (`spencercguo/openmm`, branch `cphmd-aho2022`), paired with a Python workflow package (`omm_cph`).

By computing titratable-only direct-space electrostatic potentials $\phi_i = \partial V_{\text{elec}} / \partial q_i$ in a decoupled GPU kernel (`computeConstantPHDirectAndSelfPhi`, leaving OpenMM's main `computeNonbonded` kernel completely unmodified with `0.0 µs` overhead), reusing PME B-spline grid loads in `pme.cc`, and fusing $\lambda$-dynamics into 4 GPU kernel launches/step with zero per-step host–device syncs, the implementation achieves $O(1)$ scaling in the number of titratable sites and adds zero runtime overhead to standard fixed-charge simulations that do not contain a `ConstantPHForce`.

## What is supported and what is not

The following table summarizes verified capabilities, hardware status, and current limitations across the OpenMM fork and `omm_cph`.

| Area | Supported and verified | Not yet supported or limitations |
| :--- | :--- | :--- |
| **Platforms** | `Reference`, `CPU` (including `cpupme`), `OpenCL`, Apple Silicon `Metal` (**95/95 tests passing**), and NVIDIA `CUDA` (**all CUDA tests passing** on Google Colab; [docs/cuda_profile_report_opt3.json](docs/cuda_profile_report_opt3.json)) | `HIP` is implemented symmetrically in `platforms/{common,hip}` but not yet tested on AMD hardware |
| **Electrostatics** | `PME`, `CutoffPeriodic` (Reaction Field), `CutoffNonPeriodic`, `NoCutoff`, dynamic 1–4 scaled exceptions (including zero-charge and zero-LJ dummy hydrogens), and neutralizing plasma derivative | `useCpuPme` is automatically disabled on GPU platforms when `ConstantPHForce` is active so PME potential gather stays on the device |
| **Constant-pH dynamics** | Single-site 2-state residues, multisite constrained residues ($\sum_k \lambda_k = 1$, such as 3-state `HIS`), collective charge-neutralizing `BUF` buffer particles, `calibrationMode` for fixed-$\lambda$ TI, live pH switching via `updateParametersInContext`, exact Metropolis pH-REMD (`PHReplicaExchange`), and XML serialization | Lennard-Jones and bonded parameters are not $\lambda$-interpolated (matching Aho et al. 2022) |
| **Integrators and barostats** | `LangevinMiddleIntegrator`, `VerletIntegrator`, `LangevinIntegrator`, `BrownianIntegrator`, `NoseHooverIntegrator`, `CustomIntegrator`, `MTSIntegrator`, and `MonteCarloBarostat` | `OPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=ON` is supported (`ConstantPHForce::computeDwpParameters` is skipped in C/Fortran wrappers); disabled by default in `scripts/build_openmm.sh` for faster builds |
| **Built-in residue parameters** | Bundled multi-ns CUDA-calibrated OpenMM CHARMM36m + TIP3P library (`calibrated_charmm36m_library()` for `BUF`, `ASP`, `GLU`, 3-state `HIS`, `LYS`, `TYR`, `CYS`; validation: `ASP` `3.58` vs `3.65`, `LYS` `10.51` vs `10.40`, 3-state `HIS` `6.60` vs `6.38` with `65.7%` `HSE`, `GLU` `3.96` vs `4.25`, `CYS` `9.11` vs `8.55`, `TYR` TI RMSD `0.73 kJ/mol`; Cardiotoxin V `1CVO` pH-REMD `RMSE = 0.52`, `MAE = 0.51` pH units in [docs/pka_report_cardiotoxinv.json](docs/pka_report_cardiotoxinv.json)), plus uncalibrated CHARMM36m (`default_charmm36m_library()`) and Amber ff14SB (`default_amber14sb_library()`, `coulomb14_scale = 1/1.2`) templates | `TYR` awaits `--validate-only --resume`; Amber ff14SB ships with `[0.0]` placeholder coefficients |
| **Release status** | Experimental research fork (`spencercguo/openmm`, branch `cphmd-aho2022`) | Not an official upstream OpenMM release |

## Quickstart installation

Use [Pixi](https://pixi.sh) to provision the locked `conda-forge` build/runtime toolchain (Python 3.11–3.13, `cmake`, `ninja`, `swig`, `doxygen`, `cython`, `numpy`, `scipy`, `pytest`, and editable `omm_cph` via `pixi.lock`), compile the OpenMM 8.7.0 fork (`cphmd-aho2022`), and run the test suite—no `brew`, `apt-get`, `venv`, or `pip` setup needed. For system prerequisites, CMake overrides, and troubleshooting, see [docs/00_USER_GUIDE.md](docs/00_USER_GUIDE.md).

1. Ensure system prerequisites are installed (`xcode-select --install` on macOS; `g++` and CUDA Toolkit `nvcc` on Linux/Colab) and install [Pixi](https://pixi.sh):

   ```bash
   brew install pixi                                # macOS
   curl -fsSL https://pixi.sh/install.sh | bash     # macOS or Linux
   ```

2. Clone the workflow repository, create the locked Pixi environment, build OpenMM, and run the multi-platform verification suite:

   ```bash
   git clone https://github.com/spencercguo/openmm-constantph.git
   cd openmm-constantph
   pixi install
   pixi run build
   pixi run test
   ```

   - `pixi run build` clones the OpenMM fork (`cphmd-aho2022`) into `openmm/` if absent, configures CMake/Ninja for your OS/GPU (`Metal` + `OpenCL` + `CPU` on Apple Silicon macOS; `CUDA` + `CPU` on Linux), and installs the C++ libraries, plugins, and Python SWIG bindings directly into `.pixi/envs/default` (with `OPENMM_PLUGIN_DIR` and `LD_LIBRARY_PATH` configured automatically on activation).
   - `pixi run test` runs `pytest -v tests/` across `Reference,CPU,OpenCL,Metal` on Apple Silicon macOS or `Reference,CPU,CUDA` on Linux (override with `OMM_CPH_PLATFORMS=... pixi run test`).
   - Other useful tasks: `pixi run build-openmm` (incremental rebuild), `pixi run configure` (reconfigure CMake), `pixi run verify-platforms`, `pixi run test-unit`, and `pixi run benchmark`.

3. **Google Colab / Linux `CUDA` one-liner** (auto-installs Pixi, builds OpenMM with `CUDA`, verifies platforms, runs `pytest`, and runs the `CUDA` $O(1)$ scaling benchmark):

   ```bash
   bash <(curl -fsSL https://raw.githubusercontent.com/spencercguo/openmm-constantph/main/scripts/colab_cuda_verify.sh)
   ```

   Or from inside an existing clone: `bash scripts/colab_cuda_verify.sh`.

## Minimal Python example

This example prepares a solvated CHARMM36m peptide containing a titratable `ASP` residue, inserts collective `BUF` buffer particles for charge neutrality, runs a short constant-pH production trajectory, and computes the deprotonated fraction.

```python
import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit

from omm_cph import (
    ConstantPHBuilder,
    ConstantPHSimulation,
    LambdaReporter,
    compute_protonation_fraction,
    default_charmm36m_library,
)

# 1. Load a protonated structure (ensure titratable hydrogens such as HD2 are present)
pdb = app.PDBFile("solvated_peptide.pdb")
forcefield = app.ForceField("charmm36.xml", "charmm36/water.xml")
modeller = app.Modeller(pdb.topology, pdb.positions)
system = forcefield.createSystem(
    modeller.topology,
    nonbondedMethod=app.PME,
    nonbondedCutoff=0.9 * unit.nanometer,
    constraints=app.HBonds,
)
nb_force = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))

# 2. Register titratable residues, add BUF particles, lower carboxyl barriers, and build ConstantPHForce
builder = ConstantPHBuilder(
    library=default_charmm36m_library(),
    pH=4.5,
    temperature=300.0,
    lambda_mass=5.0,
    thermostat_tau=2.0,
    use_charge_constraints=True,
)
for res in modeller.topology.residues():
    if res.name in ("ASP", "ASPP", "ASH"):
        builder.register_site_from_residue(modeller.topology, res)

builder.add_buffer_particles(modeller, modeller.positions, system, nb_force)
builder.lower_carboxyl_dihedral_barriers(system, modeller.topology)
cph_force, _ = builder.build_constant_ph_force(system, modeller.topology, nb_force)

# 3. Minimize with frozen lambdas, equilibrate, and run production dynamics
integrator = openmm.LangevinMiddleIntegrator(
    300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond
)
cph_sim = ConstantPHSimulation(
    modeller.topology,
    system,
    integrator,
    cph_force,
    platform=openmm.Platform.getPlatformByName("CPU"),
    positions=modeller.positions,
    multisite_ph_tracking_states=builder.ph_tracking_states,
)
cph_sim.minimize(maxIterations=200)
cph_sim.equilibrate(steps=1000, freeze_lambda=True, temperature=300.0)

reporter = LambdaReporter("lambda_traj.npz", reportInterval=50, cph_force=cph_force)
cph_sim.reporters.append(reporter)
cph_sim.run_production(steps=10000)
reporter.close()

# 4. Compute protonation statistics for the first titratable coordinate
data = np.load("lambda_traj.npz")
result = compute_protonation_fraction(data["lambdas"][:, 0])
print(f"Deprotonated fraction: {result.deprot_fraction:.3f} +/- {result.deprot_stderr:.3f}")
```

## Measured O(1) scaling summary

`scripts/benchmark_scaling.py` measures wall-clock throughput and relative overhead versus fixed-charge MD on explicit TIP3P PME boxes containing a fixed total atom count as the number of titratable sites scales from `1` to `100` (with 20 collective `BUF` particles).

| Platform | System size | Fixed-charge MD (ns/day) | 1 site (ns/day / overhead) | 10 sites (ns/day / overhead) | 50 sites (ns/day / overhead) | 100 sites (ns/day / overhead) | Benchmark data |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `CUDA` Opt 3 (Google Colab NVIDIA GPU) | 3,000 waters + 120 `BUF`, 9,820 atoms, 2,000 steps | 764.0 | 657.4 (+16.2%) | 653.3 (+17.0%) | 632.1 (+20.9%) | 569.3 (+34.2%) | [docs/cuda_profile_report_opt3.json](docs/cuda_profile_report_opt3.json) |
| `CUDA` Opt 3 (Google Colab NVIDIA GPU) | 6,000 waters + 120 `BUF`, 18,820 atoms, 2,000 steps | 636.0 | 562.4 (+13.1%) | 553.9 (+14.8%) | 526.4 (+20.8%) | 487.6 (+30.4%) | [docs/cuda_profile_report_opt3.json](docs/cuda_profile_report_opt3.json) |
| `Metal` (Apple Silicon) | 3,000 waters, 9,720 atoms, 1,000 steps | 154.2 | 135.8 (+13.6%) | 136.2 (+13.2%) | 123.5 (+24.9%) | 123.2 (+25.2%) | [docs/benchmark_metal.json](docs/benchmark_metal.json) |
| `CPU` (Apple Silicon) | 1,000 waters, 3,720 atoms, 200 steps | 59.6 | 55.2 (+8.1%) | 56.6 (+5.4%) | 55.0 (+8.5%) | 52.3 (+14.1%) | [docs/benchmark_cpu.json](docs/benchmark_cpu.json) |

*(Note: Optimization 4 — `openmm` `0950088`, synced with `upstream/master` `efdc5bd` at `fa13852` — passed **95/95** local tests and improved Metal 3k-water `cph_full_1site` from `+12.7%` to **`+10.7%`**, and is pushed for Colab CUDA re-profiling in [docs/06_CUDA_OPTIMIZATION_PLAN.md](docs/06_CUDA_OPTIMIZATION_PLAN.md). Pre-optimization CUDA scaling is archived in [docs/benchmark_cuda.json](docs/benchmark_cuda.json).)*

## Documentation map

Use the following documents depending on whether you are running simulations, calibrating parameters, or modifying C++ and GPU kernels.

| Document | Audience | Contents |
| :--- | :--- | :--- |
| [docs/00_USER_GUIDE.md](docs/00_USER_GUIDE.md) | Users and computational chemists | Prerequisites, macOS and Linux/CUDA source installation, worked Python examples, support matrix, and troubleshooting |
| [HANDOFF.md](HANDOFF.md) | Developers and maintainers | Live workspace state, verified test counts, engineering invariants, and next workstreams |
| [docs/PROGRESS.md](docs/PROGRESS.md) | Developers and maintainers | Milestone tracker across Steps 1–8 and benchmark summaries |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | C++ core developers | `ConstantPHForce` C++ API specification and inventory of added or modified OpenMM files |
| [docs/01_THEORY_AND_GROMACS_EQUATIONS.md](docs/01_THEORY_AND_GROMACS_EQUATIONS.md) | Physicists and core developers | Mathematical derivation, PME potential decomposition, `init_lambda_dwp` solver, multisite polynomials, and GROMACS audit |
| [docs/02_OPENMM_ARCHITECTURE.md](docs/02_OPENMM_ARCHITECTURE.md) | C++ and GPU engineers | MD step lifecycle, Barostat/Minimizer/`forceGroups` interaction, and `Reference`/`CPU`/`Common` GPU kernels |
| [docs/03_IMPLEMENTATION_ROADMAP.md](docs/03_IMPLEMENTATION_ROADMAP.md) | Maintainers | Step-by-step build commands, pytest gates, and implementation phases |
| [docs/04_PYTHON_WORKFLOW_GUIDE.md](docs/04_PYTHON_WORKFLOW_GUIDE.md) | Computational chemists | Detailed `omm_cph` workflow design notes |
| [docs/05_GPU_AND_COLAB_TESTING.md](docs/05_GPU_AND_COLAB_TESTING.md) | Platform and CI engineers | Local macOS platform testing, fork remote hygiene, and Colab/GCP `CUDA` benchmarking |
| [docs/06_CUDA_OPTIMIZATION_PLAN.md](docs/06_CUDA_OPTIMIZATION_PLAN.md) | GPU performance engineers | `CUDA` ablation/`nsys` profiling, Optimizations 1–4 (`d736ff7`–`0950088`), `upstream/master` sync (`fa13852`), and `NVIDIA/cuPotential` roadmap |
