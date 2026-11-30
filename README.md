# OpenMM scalable constant-pH MD (`omm_cph`)

`omm_cph` implements continuous extended-Lagrangian constant-pH molecular dynamics ($\lambda$-dynamics) from Aho et al. (*J. Chem. Theory Comput.* 2022), Buslaev et al. (*J. Chem. Theory Comput.* 2022), and Jansen et al. (*J. Chem. Inf. Model.* 2024) inside an experimental OpenMM 8.7.0 fork (`spencercguo/openmm`, branch `cphmd-aho2022`), paired with a Python workflow package (`omm_cph`).

By accumulating per-particle electrostatic potentials $\phi_i = \partial V_{\text{elec}} / \partial q_i$ directly inside OpenMM's existing nonbonded and PME kernels, the implementation achieves $O(1)$ scaling in the number of titratable sites and adds zero runtime overhead to standard fixed-charge simulations that do not contain a `ConstantPHForce`.

## What is supported and what is not

The following table summarizes verified capabilities, hardware status, and current limitations across the OpenMM fork and `omm_cph`.

| Area | Supported and verified | Not yet supported or limitations |
| :--- | :--- | :--- |
| **Platforms** | `Reference`, `CPU` (including `cpupme`), `OpenCL`, and Apple Silicon `Metal` (84/84 tests passing) | `CUDA` and `HIP` kernels are implemented symmetrically in `platforms/common` and `platforms/{cuda,hip}`, but are not yet compiled or tested on NVIDIA or AMD hardware (use `scripts/colab_cuda_verify.sh` to verify) |
| **Electrostatics** | `PME`, `CutoffPeriodic` (Reaction Field), `CutoffNonPeriodic`, `NoCutoff`, dynamic 1–4 scaled exceptions (including zero-charge and zero-LJ dummy hydrogens), and neutralizing plasma derivative | `useCpuPme` is automatically disabled on GPU platforms when `ConstantPHForce` is active so PME potential gather stays on the device |
| **Constant-pH dynamics** | Single-site 2-state residues, multisite constrained residues ($\sum_k \lambda_k = 1$, such as 3-state `HIS`), collective charge-neutralizing `BUF` buffer particles, `calibrationMode` for fixed-$\lambda$ TI, live pH switching via `updateParametersInContext`, and XML serialization | Lennard-Jones and bonded parameters are not $\lambda$-interpolated (matching Aho et al. 2022); pH-REMD orchestration is not yet included |
| **Integrators and barostats** | `LangevinMiddleIntegrator`, `VerletIntegrator`, `LangevinIntegrator`, `BrownianIntegrator`, `NoseHooverIntegrator`, `CustomIntegrator`, `MTSIntegrator`, and `MonteCarloBarostat` | `OPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=ON` requires adding `'static std::vector<double> OpenMM::ConstantPHForce::computeDwpParameters'` to `skipMethods` in `openmm/wrappers/generateWrappers.py` |
| **Built-in residue parameters** | Residue definitions and charge templates for CHARMM36m `ASP`, `GLU`, `HIS` (3-state), `LYS`, `TYR`, `CYS`, and Buslaev `BUF` | `ASP` and `GLU` ship with GROMACS reference test coefficients (`calibrated=False`); `HIS`, `LYS`, `TYR`, `CYS`, and `BUF` ship with `[0.0]` placeholder coefficients and require model-compound TI calibration in OpenMM before production $\text{p}K_a$ predictions; Amber templates are not yet included |
| **Release status** | Experimental research fork (`spencercguo/openmm`, branch `cphmd-aho2022`) | Not an official upstream OpenMM release |

## Quickstart installation

Build the OpenMM 8.7.0 fork from source and install the `omm_cph` Python package into your virtual environment. For platform-specific prerequisites, CMake flags, and Google Colab or Linux `CUDA` setup, see [docs/00_USER_GUIDE.md](docs/00_USER_GUIDE.md).

1. Clone the workflow repository and the OpenMM fork (`cphmd-aho2022`):

   ```bash
   git clone https://github.com/spencercguo/openmm-constantph.git
   cd openmm-constantph
   git clone -b cphmd-aho2022 https://github.com/spencercguo/openmm.git
   ```

2. Create a Python virtual environment (Python 3.10 or newer; 3.13 is used locally) and install build and runtime dependencies:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip wheel setuptools
   python -m pip install cython numpy scipy pytest swig
   ```

3. Configure, build, and install OpenMM and its Python SWIG bindings (requires `cmake`, `ninja`, a C++17 compiler, and `doxygen`):

   ```bash
   cmake -S openmm -B openmm/build -G Ninja \
     -DCMAKE_BUILD_TYPE=Release \
     -DCMAKE_INSTALL_PREFIX="$PWD/openmm/install" \
     -DPYTHON_EXECUTABLE="$PWD/.venv/bin/python" \
     -DSWIG_EXECUTABLE="$PWD/.venv/bin/swig" \
     -DOPENMM_BUILD_CPU_LIB=ON \
     -DOPENMM_BUILD_OPENCL_LIB=ON \
     -DOPENMM_BUILD_METAL_LIB=ON \
     -DOPENMM_BUILD_PME_PLUGIN=ON \
     -DOPENMM_BUILD_PYTHON_WRAPPERS=ON

   cmake --build openmm/build --target install
   cmake --build openmm/build --target PythonInstall
   ```

   On Linux with NVIDIA GPUs, replace `-DOPENMM_BUILD_METAL_LIB=ON` with `-DOPENMM_BUILD_CUDA_LIB=ON`, or run `bash scripts/colab_cuda_verify.sh`.

4. Install `omm_cph` in editable mode and run the verification suite:

   ```bash
   python -m pip install --no-build-isolation --no-deps -e .
   OMM_CPH_PLATFORMS=Reference,CPU,OpenCL,Metal pytest -v tests/
   ```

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
| `Metal` (Apple Silicon) | 3,000 waters, 9,720 atoms, 1,000 steps | 154.2 | 135.8 (+13.6%) | 136.2 (+13.2%) | 123.5 (+24.9%) | 123.2 (+25.2%) | [docs/benchmark_metal.json](docs/benchmark_metal.json) |
| `CPU` (Apple Silicon) | 1,000 waters, 3,720 atoms, 200 steps | 59.6 | 55.2 (+8.1%) | 56.6 (+5.4%) | 55.0 (+8.5%) | 52.3 (+14.1%) | [docs/benchmark_cpu.json](docs/benchmark_cpu.json) |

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
