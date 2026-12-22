# OpenMM scalable constant-pH MD (`omm_cph`)

`omm_cph` implements continuous extended-Lagrangian constant-pH molecular dynamics ($\lambda$-dynamics) from Aho et al. (*J. Chem. Theory Comput.* 2022), Buslaev et al. (*J. Chem. Theory Comput.* 2022), and Jansen et al. (*J. Chem. Inf. Model.* 2024) inside an experimental OpenMM 8.7.0 fork (`spencercguo/openmm`, branch `cphmd-aho2022`), paired with a Python workflow package (`omm_cph`).

By computing titratable-only direct-space electrostatic potentials $\phi_i = \partial V_{\text{elec}} / \partial q_i$ in a decoupled GPU kernel (`computeConstantPHDirectAndSelfPhi`, leaving OpenMM's main `computeNonbonded` kernel completely unmodified with `0.0 µs` overhead), reusing PME B-spline grid loads in `pme.cc`, and fusing $\lambda$-dynamics into 4 GPU kernel launches/step with zero per-step host–device syncs, the implementation achieves $O(1)$ scaling in the number of titratable sites and adds zero runtime overhead to standard fixed-charge simulations that do not contain a `ConstantPHForce`.

## What is supported and what is not

The following table summarizes verified capabilities, hardware status, and current limitations across the OpenMM fork and `omm_cph`.

| Area | Supported and verified | Not yet supported or limitations |
| :--- | :--- | :--- |
| **Platforms** | `Reference`, `CPU` (including `cpupme`), `OpenCL`, Apple Silicon `Metal` (**95/95 tests passing**), and NVIDIA `CUDA` (**all CUDA tests passing** on Google Colab; Opt 4 + multi-warp direct $\phi_i$, `openmm` `5278ce7`, [docs/cuda_profile_report_opt4.json](docs/cuda_profile_report_opt4.json)) | `HIP` is implemented symmetrically in `platforms/{common,hip}` but not yet tested on AMD hardware |
| **Electrostatics** | `PME`, `CutoffPeriodic` (Reaction Field), `CutoffNonPeriodic`, `NoCutoff`, dynamic 1–4 scaled exceptions (including zero-charge and zero-LJ dummy hydrogens), and neutralizing plasma derivative | `useCpuPme` is automatically disabled on GPU platforms when `ConstantPHForce` is active so PME potential gather stays on the device |
| **Constant-pH dynamics** | Single-site 2-state residues, multisite constrained residues ($\sum_k \lambda_k = 1$, such as 3-state `HIS`), collective charge-neutralizing `BUF` buffer particles, `calibrationMode` for fixed-$\lambda$ TI, live pH switching via `updateParametersInContext`, exact Metropolis pH-REMD (`PHReplicaExchange`), and XML serialization | Lennard-Jones and bonded parameters are not $\lambda$-interpolated (matching Aho et al. 2022) |
| **Integrators and barostats** | `LangevinMiddleIntegrator`, `VerletIntegrator`, `LangevinIntegrator`, `BrownianIntegrator`, `NoseHooverIntegrator`, `CustomIntegrator`, `MTSIntegrator`, and `MonteCarloBarostat` | `OPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=ON` is supported (`ConstantPHForce::computeDwpParameters` is skipped in C/Fortran wrappers); disabled by default in `scripts/build_openmm.sh` for faster builds |
| **Built-in residue parameters** | Bundled multi-ns CUDA-calibrated OpenMM CHARMM36m + TIP3P library (`calibrated_charmm36m_library()` for `BUF`, `ASP`, `GLU`, 3-state `HIS`, `LYS`, `TYR`, `CYS`; validation: `ASP` `3.58` vs `3.65`, `LYS` `10.51` vs `10.40`, 3-state `HIS` `6.60` vs `6.38` with `65.7%` `HSE`, `GLU` `3.96` vs `4.25`, `CYS` `9.11` vs `8.55`, `TYR` TI RMSD `0.73 kJ/mol`; Cardiotoxin V `1CVO` pH-REMD `RMSE = 0.52`, `MAE = 0.51` pH units in [docs/pka_report_cardiotoxinv.json](docs/pka_report_cardiotoxinv.json)), plus uncalibrated CHARMM36m (`default_charmm36m_library()`) and complete Amber ff14SB (`default_amber14sb_library()`, `ASP`/`GLU`/`HIS`/`LYS`/`TYR`/`CYS`, `coulomb14_scale = 1/1.2`, `HIS` `default_barrier = 2.5`) templates and force-field-agnostic `scripts/calibrate_compound.py` | `TYR` awaits `--validate-only --resume`; Amber ff14SB awaits multi-ns CUDA calibration via `scripts/colab_calibrate_amber14sb.sh` (`calibrated_amber14sb_library()` loader ready) |
| **Release status** | Experimental research fork (`spencercguo/openmm`, branch `cphmd-aho2022`) | Not an official upstream OpenMM release |

## Quickstart installation

Use [Pixi](https://pixi.sh) to provision the locked `conda-forge` build/runtime toolchain (Python 3.11–3.13, `cmake`, `ninja`, `swig`, `doxygen`, `cython`, `numpy`, `scipy`, `pytest`, and editable `omm_cph` via `pixi.lock`), compile the OpenMM 8.7.0 fork (`cphmd-aho2022`), and run the test suite—no `brew`, `apt-get`, `venv`, or `pip` setup needed. For system prerequisites, CMake overrides, and troubleshooting, see [docs/00_USER_GUIDE.md](docs/00_USER_GUIDE.md).

1. Ensure system prerequisites are installed (`xcode-select --install` on macOS; `g++` ≥ 8 and CUDA Toolkit `nvcc` on Linux/Colab) and install [Pixi](https://pixi.sh):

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
| `CUDA` Opt 4 (Google Colab NVIDIA GPU) | 3,000 waters + 120 `BUF`, 9,820 atoms, 2,000 steps | 776.0 | 692.6 (+12.0%) | 682.3 (+13.7%) | 681.5 (+13.9%) | 628.0 (+23.6%) | [docs/cuda_profile_report_opt4.json](docs/cuda_profile_report_opt4.json) |
| `CUDA` Opt 4 (Google Colab NVIDIA GPU) | 6,000 waters + 120 `BUF`, 18,820 atoms, 2,000 steps | 634.3 | 574.6 (+10.4%) | 565.0 (+12.3%) | 552.1 (+14.9%) | 520.0 (+22.0%) | [docs/cuda_profile_report_opt4.json](docs/cuda_profile_report_opt4.json) |
| `Metal` (Apple Silicon) | 3,000 waters, 9,720 atoms, 1,000 steps | 154.2 | 135.8 (+13.6%) | 136.2 (+13.2%) | 123.5 (+24.9%) | 123.2 (+25.2%) | [docs/benchmark_metal.json](docs/benchmark_metal.json) |
| `CPU` (Apple Silicon) | 1,000 waters, 3,720 atoms, 200 steps | 59.6 | 55.2 (+8.1%) | 56.6 (+5.4%) | 55.0 (+8.5%) | 52.3 (+14.1%) | [docs/benchmark_cpu.json](docs/benchmark_cpu.json) |

*(Note: Optimizations 1–4 + adaptive multi-warp direct $\phi_i$ — `openmm` `d736ff7`–`5278ce7`, synced with `upstream/master` `efdc5bd` at `fa13852` — reduced CUDA full-CpHMD 1-site overhead from `+51.8%` to **`+12.0%`** on 3,000 waters and `+40.5%` to **`+10.4%`** on 6,000 waters (`-75%` to `-78%` delta vs. baseline), with single-digit **`+7.1%`–`+8.7%`** overhead in calibration/no-constraint modes and zero extra host–device syncs. Post-Opt-4 Metal 3k-water `cph_full_1site` improved from `+12.7%` to **`+10.7%`**. Previous profiles are archived in [docs/cuda_profile_report_opt3.json](docs/cuda_profile_report_opt3.json), [docs/cuda_profile_report.json](docs/cuda_profile_report.json), and [docs/benchmark_cuda.json](docs/benchmark_cuda.json).)*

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
| [docs/06_CUDA_OPTIMIZATION_PLAN.md](docs/06_CUDA_OPTIMIZATION_PLAN.md) | GPU performance engineers | `CUDA` ablation/`nsys` profiling, verified Optimizations 1–4 (`d736ff7`–`5278ce7`, [docs/cuda_profile_report_opt4.json](docs/cuda_profile_report_opt4.json)), `upstream/master` sync (`fa13852`), and `NVIDIA/cuPotential` roadmap |
| [docs/07_PARAMETERIZING_NEW_COMPOUNDS.md](docs/07_PARAMETERIZING_NEW_COMPOUNDS.md) | Computational chemists and developers | End-to-end guide for new residues, ligands, and force fields (including Amber ff14SB + TIP3P calibration via `scripts/calibrate_compound.py` and `scripts/colab_calibrate_amber14sb.sh`) |
