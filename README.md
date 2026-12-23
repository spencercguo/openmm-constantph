# OpenMM Constant pH (`openmm_constantph`)

OpenMM Constant pH implements scalable continuous constant-pH molecular dynamics (CpHMD) using extended-Lagrangian $\lambda$-dynamics from Aho et al. (*J. Chem. Theory Comput.* 2022), Buslaev et al. (*J. Chem. Theory Comput.* 2022), and Jansen et al. (*J. Chem. Inf. Model.* 2024).

This project spans two repositories:

- **Python workflow package (`omm_cph`):** [`spencercguo/openmm-constantph`](https://github.com/spencercguo/openmm-constantph)
- **OpenMM C++ and GPU fork:** [`spencercguo/openmm` (branch `cphmd-aho2022`)](https://github.com/spencercguo/openmm/tree/cphmd-aho2022)

By computing electrostatic potentials only for titratable atoms, reusing particle mesh Ewald (PME) B-spline grid interpolation, and fusing $\lambda$-dynamics on the GPU with zero per-step host-to-device synchronization, the implementation achieves $O(1)$ scaling in the number of titratable sites and adds zero overhead to fixed-charge simulations.

## Features and platform support

| Area | Supported | Notes and limitations |
| :--- | :--- | :--- |
| **Platforms** | `Reference`, `CPU` (including `cpupme`), `OpenCL`, Apple Silicon `Metal`, NVIDIA `CUDA` | `HIP` kernels are implemented symmetrically in `platforms/{common,hip}` |
| **Electrostatics** | `PME`, `CutoffPeriodic`, `CutoffNonPeriodic`, `NoCutoff`, dynamic 1–4 scaled exceptions, neutralizing plasma derivative | `useCpuPme` is disabled automatically on GPU platforms when `ConstantPHForce` is active |
| **Constant-pH dynamics** | Two-state residues, multisite constrained residues (such as three-state `HIS`), collective `BUF` buffer particles, fixed-$\lambda$ calibration mode, live pH switching, exact Metropolis pH replica-exchange molecular dynamics (`PHReplicaExchange`), XML serialization | Lennard-Jones and bonded parameters are not $\lambda$-interpolated |
| **Integrators and barostats** | `LangevinMiddleIntegrator`, `VerletIntegrator`, `LangevinIntegrator`, `BrownianIntegrator`, `NoseHooverIntegrator`, `CustomIntegrator`, `MTSIntegrator`, `MonteCarloBarostat` | `LocalEnergyMinimizer` and `MonteCarloBarostat` hold $\lambda$ fixed automatically |
| **Parameter libraries** | Calibrated CHARMM36m + TIP3P (`calibrated_charmm36m_library()`) and Amber ff14SB + TIP3P (`calibrated_amber14sb_library()`) for `BUF`, `ASP`, `GLU`, `HIS`, `LYS`, `TYR`, `CYS`, plus force-field-agnostic calibration (`scripts/calibrate_compound.py`) | Uncalibrated charge templates are also available via `default_charmm36m_library()` and `default_amber14sb_library()` |

## Quickstart installation

Install [Pixi](https://pixi.sh) to provision the locked `conda-forge` build and runtime toolchain, compile the [`spencercguo/openmm` (`cphmd-aho2022`)](https://github.com/spencercguo/openmm/tree/cphmd-aho2022) fork, and install `omm_cph`:

```bash
git clone https://github.com/spencercguo/openmm-constantph.git
cd openmm-constantph
pixi install
pixi run build
pixi run test
```

- `pixi run build` clones the OpenMM fork (`cphmd-aho2022`) into `openmm/` if absent, compiles the C++ libraries and platform plugins (`Metal`/`OpenCL`/`CPU` on Apple Silicon macOS; `CUDA`/`CPU` on Linux), and installs the Python bindings into `.pixi/envs/default`.
- On Google Colab or Linux GPU hosts with `g++` and `nvcc`, run `bash scripts/colab_cuda_verify.sh` for an automated CUDA build and verification run.
- For manual CMake/Conda installation without Pixi, prerequisites, and troubleshooting, see [docs/installation.rst](docs/installation.rst).

## Minimal Python example

```python
import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit

from omm_cph import (
    ConstantPHBuilder,
    ConstantPHSimulation,
    LambdaReporter,
    calibrated_charmm36m_library,
    compute_protonation_fraction,
)

pdb = app.PDBFile("solvated_peptide.pdb")
forcefield = app.ForceField("charmm36.xml", "charmm36/water.xml")
modeller = app.Modeller(pdb.topology, pdb.positions)
system = forcefield.createSystem(
    modeller.topology,
    nonbondedMethod=app.PME,
    nonbondedCutoff=1.2 * unit.nanometer,
    switchDistance=1.0 * unit.nanometer,
    constraints=app.HBonds,
)
nb_force = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))

builder = ConstantPHBuilder(
    library=calibrated_charmm36m_library(),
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

data = np.load("lambda_traj.npz")
result = compute_protonation_fraction(data["lambdas"][:, 0])
print(f"Deprotonated fraction: {result.deprot_fraction:.3f} +/- {result.deprot_stderr:.3f}")
```

## Documentation

The full Sphinx and Doxygen documentation lives in [`docs/`](docs/index.rst) and covers:

- [Installation and Build Guide](docs/installation.rst)
- [User Guide](docs/user_guide.rst)
- [Parameterizing New Compounds and Force Fields](docs/parameterization.rst)
- [Theory and Mathematical Formulation](docs/theory.rst)
- [OpenMM Core Architecture](docs/architecture.rst)
- [Python API Reference](docs/api/python.rst) and [C++ API Reference](docs/api/cpp.rst)

Build the HTML documentation locally with:

```bash
pixi run docs
```

Benchmark and calibration JSON reports are stored in [`benchmarks/`](benchmarks/).
