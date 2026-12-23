# OpenMM Constant pH

**OpenMM Constant pH** (`openmm_constantph`, Python package `omm_cph`) implements scalable continuous constant-pH molecular dynamics (CpHMD) using extended-Lagrangian $\lambda$-dynamics. The implementation pairs a native `ConstantPHForce` in an experimental OpenMM fork ([`spencercguo/openmm`](https://github.com/spencercguo/openmm/tree/cphmd-aho2022), branch `cphmd-aho2022`) with a Python workflow package for system setup, parameter calibration, production simulation, pH replica-exchange molecular dynamics (pH-REMD), and $\mathrm{p}K_a$ analysis.

The method follows the continuous constant-pH formalism of Aho et al. (*J. Chem. Theory Comput.* 2022), Buslaev et al. (*J. Chem. Theory Comput.* 2022), and Jansen et al. (*J. Chem. Inf. Model.* 2024). By computing electrostatic potentials only for titratable atoms, reusing particle mesh Ewald (PME) B-spline grid interpolation, and fusing $\lambda$-dynamics on the GPU without per-step host-to-device synchronization, the runtime cost scales as $O(1)$ with the number of titratable sites and adds zero overhead to standard fixed-charge simulations.

## Key capabilities

- **Cross-platform execution:** Supports the `Reference`, `CPU` (including `cpupme`), `OpenCL`, Apple Silicon `Metal`, and NVIDIA `CUDA` platforms. `HIP` kernels are implemented symmetrically in `platforms/{common,hip}` for AMD GPUs.
- **Electrostatics:** Supports `PME`, reaction-field cutoffs (`CutoffPeriodic` and `CutoffNonPeriodic`), `NoCutoff`, dynamic 1–4 scaled Coulomb exceptions (including zero-charge dummy hydrogens), and the neutralizing plasma derivative.
- **Titration models:** Supports single-site two-state residues, multisite coupled residues with simplex constraints (such as three-state `HIS`), collective charge-neutralizing buffer particles (`BUF`), fixed-$\lambda$ calibration mode, live pH switching, exact Metropolis pH-REMD (`PHReplicaExchange`), and XML serialization.
- **Integrators and barostats:** Works with `LangevinMiddleIntegrator`, `VerletIntegrator`, `LangevinIntegrator`, `BrownianIntegrator`, `NoseHooverIntegrator`, `CustomIntegrator`, `MTSIntegrator`, and `MonteCarloBarostat`. `LocalEnergyMinimizer` and `MonteCarloBarostat` hold $\lambda$ fixed automatically.
- **Built-in parameter libraries:** Includes calibrated CHARMM36m + TIP3P (`calibrated_charmm36m_library()`) and Amber ff14SB + TIP3P (`calibrated_amber14sb_library()`) libraries for `BUF`, `ASP`, `GLU`, three-state `HIS`, `LYS`, `TYR`, and `CYS`, plus a force-field-agnostic calibration workflow (`scripts/calibrate_compound.py`). Uncalibrated charge templates are also available via `default_charmm36m_library()` and `default_amber14sb_library()`.

## Repositories

- **Python workflow package (`omm_cph`):** [`spencercguo/openmm-constantph`](https://github.com/spencercguo/openmm-constantph)
- **OpenMM C++ and GPU fork:** [`spencercguo/openmm` (branch `cphmd-aho2022`)](https://github.com/spencercguo/openmm/tree/cphmd-aho2022)

Because `ConstantPHForce` modifies core OpenMM nonbonded and PME kernels, you must compile OpenMM from the `cphmd-aho2022` fork rather than using a standard upstream OpenMM package.

## Quickstart installation

[Pixi](https://pixi.sh) (recommended) provisions the locked `conda-forge` build and runtime toolchain defined in `pyproject.toml` and `pixi.lock`, compiles the OpenMM fork, and installs `omm_cph` in editable mode:

```bash
git clone https://github.com/spencercguo/openmm-constantph.git
cd openmm-constantph
pixi install
pixi run build
pixi run test
```

- `pixi run build` clones `spencercguo/openmm` (`cphmd-aho2022`) into `openmm/` if absent, compiles the C++ libraries and platform plugins (`Metal`/`OpenCL`/`CPU` on Apple Silicon macOS; `CUDA`/`CPU` on Linux), and installs the Python bindings into `.pixi/envs/default`.
- On Google Colab or Linux GPU hosts with `g++`, `nvidia-smi`, and `nvcc`, run `bash scripts/colab_cuda_verify.sh` to automate the CUDA build, platform verification, test suite, and scaling benchmark.
- For prerequisites, manual CMake/Conda installation without Pixi, and troubleshooting, see the [Installation and Build Guide](docs/installation.rst).

## Quickstart example

The following example loads a solvated, protonated CHARMM36m system, registers titratable residues, inserts collective `BUF` particles, equilibrates with frozen $\lambda$ coordinates, and runs production CpHMD:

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

# 1. Load a solvated, protonated structure and build the OpenMM System.
pdb = app.PDBFile("solvated_protein.pdb")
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

# 2. Configure ConstantPHBuilder and register titratable residues.
builder = ConstantPHBuilder(
    library=calibrated_charmm36m_library(),
    pH=5.0,
    temperature=300.0,
    lambda_mass=5.0,
    thermostat_tau=2.0,
    use_charge_constraints=True,
    use_multisite_constraints=True,
)
for residue in modeller.topology.residues():
    if residue.name in ("ASP", "ASPP", "ASH", "GLU", "GLUP", "GLUH", "HIS", "HSP"):
        builder.register_site_from_residue(modeller.topology, residue)

# 3. Add BUF buffer particles and lower carboxyl C-O-H torsion barriers.
n_buf = builder.recommended_buffer_count(nonbonded_force=nb_force)
builder.add_buffer_particles(
    modeller, modeller.positions, system, nb_force, n_buffers=n_buf
)
builder.lower_carboxyl_dihedral_barriers(system, modeller.topology)

# 4. Build ConstantPHForce and synchronize CustomNonbondedForce exclusions.
cph_force, _ = builder.build_constant_ph_force(system, modeller.topology, nb_force)

# 5. Minimize with frozen lambdas, equilibrate, and run production dynamics.
integrator = openmm.LangevinMiddleIntegrator(
    300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond
)
cph_sim = ConstantPHSimulation(
    modeller.topology,
    system,
    integrator,
    cph_force,
    platform=openmm.Platform.getPlatformByName("CUDA"),
    positions=modeller.positions,
    multisite_ph_tracking_states=builder.ph_tracking_states,
)
cph_sim.minimize(maxIterations=500)
cph_sim.equilibrate(steps=5000, freeze_lambda=True, temperature=300.0)

reporter = LambdaReporter("lambda_traj.npz", reportInterval=100, cph_force=cph_force)
cph_sim.reporters.append(reporter)
cph_sim.run_production(steps=50000)
reporter.close()

# 6. Compute the deprotonated fraction for the first coordinate.
data = np.load("lambda_traj.npz")
result = compute_protonation_fraction(data["lambdas"][:, 0])
print(f"Deprotonated fraction: {result.deprot_fraction:.3f} +/- {result.deprot_stderr:.3f}")
```

## Documentation

The full Sphinx and Doxygen documentation lives in [`docs/`](docs/index.rst) (also published on [GitHub Pages](https://spencercguo.github.io/openmm-constantph/)):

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

The compiled site is written to `docs/_build/html/index.html`. Benchmark and calibration JSON reports are stored in [`benchmarks/`](benchmarks/).
