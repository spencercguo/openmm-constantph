# 04 — Python Workflow Guide (`omm_cph`)

This guide documents the end-to-end Python workflow provided by the `omm_cph` package built on top of OpenMM's native `ConstantPHForce`. It replicates the `phbuilder` (Jansen et al., JCIM 2024) + Aho/Buslaev (JCTC 2022) protocol natively in OpenMM.

> [!NOTE]
> Use `calibrated_charmm36m_library()` for multi-ns CUDA-calibrated CHARMM36m + TIP3P parameters (`BUF`, `ASP`, `GLU`, 3-state `HIS`, `LYS`, `TYR`, `CYS`). `default_charmm36m_library()` and `default_amber14sb_library()` (including `TYR`, `HIS` `default_barrier=2.5`, and `coulomb14_scale = 1/1.2`) ship with uncalibrated templates (`calibrated=False`). For calibrating Amber ff14SB, new residues, or custom ligands, see [07_PARAMETERIZING_NEW_COMPOUNDS.md](07_PARAMETERIZING_NEW_COMPOUNDS.md) and `pixi run calibrate-compound`.

---

## Step A: Preparing a Protein / Peptide Topology (`ConstantPHBuilder`)

### What `ConstantPHBuilder` Automates
1. **Titratable residue parameterization (`omm_cph.parameters`)**:
   - Maps standard titratable residues (`ASP`/`ASPP`/`ASH`, `GLU`/`GLUP`/`GLUH`/`GLH`, 3-state `HIS` (`HSP`/`HSD`/`HSE`), `LYS`/`LSN`/`LYN`, `TYR`/`TYM`/`TYD`, `CYS`/`CYM`/`CYSD`/`CYH`) to their protonated/deprotonated partial-charge states, reference $\text{p}K_a$ values, and $V^{\text{MM}}$ `dvdl_coefficients`.
   - Requires protonated titratable hydrogens (e.g., `HD2` on `ASP`, `HE2` on `GLU`, `HD1`/`HE2` on `HIS`) to exist in the input `Topology` before setup.
2. **Buslaev et al. (2022) carboxyl dihedral barrier lowering (`lower_carboxyl_dihedral_barriers`)**:
   - Caps `PeriodicTorsionForce` barrier heights `k` on `ASP`/`GLU` carboxyl `C-O-H` torsions at `target_barrier_kj` (default `4.0` kJ/mol) so syn/anti rotamers interconvert rapidly.
3. **Automatic 1-4 scaled exception discovery (`discover_scaled_14_exceptions`)**:
   - Traverses topological bond distance 3 pairs touching any titratable atom, creates/preserves `NonbondedForce` exceptions (even when initial `chargeProd == 0` and `epsilon == 0`), and registers them via `ConstantPHForce.addScaled14Exception(p1, p2, coulomb14_scale)`.
4. **Charge-neutralizing `BUF` particle insertion (`add_buffer_particles`)**:
   - Repurposes bulk waters ($\ge$ `min_solute_distance_nm` from solute) or inserts new `BUF` particles with Buslaev et al. (2022) `BufferSpec` parameters:
     - `mass = 12.011` u, `q_min = -0.5` e, `q_max = +0.5` e ($\Delta q = +1.0$ e)
     - Non-water repulsive $C_{12} = 4 \cdot 0.400 \cdot 0.35^{12}$ ($\sigma = 0.35\text{ nm}, \epsilon = 0.400\text{ kJ/mol}, C_6 = 0$)
     - Explicit TIP3P water LJ via `CustomNonbondedForce` interaction group: `BUF-OT` ($\sigma = 0.28253\text{ nm}, \epsilon = 1.59548\text{ kJ/mol}$) and `BUF-HT` ($\sigma = 0.145\text{ nm}, \epsilon = 0.400\text{ kJ/mol}$).
   - Sets initial $\lambda_{\text{buf}}$ so total system charge $Q_{\text{tot}}(0) = 0$.
5. **`CustomNonbondedForce` exclusion synchronization (`build_constant_ph_force`)**:
   - Copies all `NonbondedForce` exceptions as exclusions into every `CustomNonbondedForce` in `system` (required by `CPU`/`OpenCL`/`Metal`/`CUDA`; e.g., CHARMM36 water LJ or Buslaev `BUF`-water LJ).

### Usage Example
```python
from openmm import app, unit
from omm_cph import ConstantPHBuilder, default_charmm36m_library

pdb = app.PDBFile("protein_solvated.pdb")
forcefield = app.ForceField("charmm36.xml", "charmm36/water.xml")
system = forcefield.createSystem(
    pdb.topology,
    nonbondedMethod=app.PME,
    nonbondedCutoff=1.2 * unit.nanometer,
    constraints=app.HBonds,
)
nb = next(f for f in system.getForces() if hasattr(f, "getNonbondedMethod"))

builder = ConstantPHBuilder(
    library=default_charmm36m_library(),
    pH=7.0,
    temperature=300.0,
    lambda_mass=5.0,
    thermostat_tau=2.0,
)
for res in pdb.topology.residues():
    if res.name in ("ASP", "GLU", "HIS", "LYS"):
        builder.register_site_from_residue(pdb.topology, res, barrier=5.0)

builder.lower_carboxyl_dihedral_barriers(system, pdb.topology, target_barrier_kj=4.0)
buf_indices, positions_nm = builder.add_buffer_particles(
    pdb.topology, pdb.positions, system, nb, n_buffers=None  # uses recommended_buffer_count()
)
cph_force, site_metadata = builder.build_constant_ph_force(
    system, pdb.topology, nb, coulomb14_scale=1.0
)
```

---

## Step B: Calibrating New Titratable Groups ($V^{\text{MM}}$ Polynomial & IBR)

To parameterize a titratable group for a given force field, water model, and electrostatic cutoff, calibrate $V^{\text{MM}}(\boldsymbol{\lambda})$ on a blocked model compound (e.g., `ACE-X-NH2` / `ACE-X-NME`) in explicit solvent so the net free-energy change vanishes at $\text{pH} = \text{p}K_a^{\text{ref}}$. For the complete guide covering topology conventions, JSON schema, Amber ff14SB, custom ligands, and `pixi run calibrate-compound`, see [07_PARAMETERIZING_NEW_COMPOUNDS.md](07_PARAMETERIZING_NEW_COMPOUNDS.md).

### B.1 1D Thermodynamic Integration (`run_ti_calibration_1d`)
Runs fixed-$\lambda$ windows (`cph.setCalibrationMode(True)`) across `lambda_grid`, records block-averaged $\langle \partial V_{\text{elec}} / \partial \lambda \rangle$ via `getDvdlComponents(context)[0]`, and fits `dvdl_coefficients` (descending powers of $\lambda$):

```python
from omm_cph.calibration import (
    run_ti_calibration_1d,
    inverse_boltzmann_refinement_1d,
)

# 1. Fixed-lambda TI sweep -> CalibrationResult(coefficients, fit_rmsd, delta_g_total, ...)
ti_res = run_ti_calibration_1d(
    create_context_fn=make_window_sim,  # lam -> Simulation, (Context, Integrator), or Context
    cph_force=model_cph,
    lambda_grid=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    equilibration_steps=5_000,
    production_steps=25_000,
    sample_interval=50,
    degree=6,
)
coeffs_ti = ti_res.coefficients
```

### B.2 Iterative Inverse-Boltzmann Refinement (`inverse_boltzmann_refinement_1d`)
Given `lambda_samples` from a free-$\lambda$ simulation at $\text{pH} = \text{p}K_a^{\text{ref}}$ and `barrier = 0.0`, computes $\Delta V(\lambda) = -k_B T \ln P(\lambda)$, fits a weighted degree `degree + 1` polynomial, differentiates it, and returns `(updated_coefficients, flatness_error_kj)`:

```python
# 2. Update coefficients from sampled histogram until flatness_error_kj is minimal
coeffs_refined, flatness_err = inverse_boltzmann_refinement_1d(
    lambda_samples=sampled_lambdas,
    temperature=300.0,
    current_coeffs=coeffs_ti,
    degree=6,
    n_bins=50,
    damping=0.5,
    subtract_dwp_walls=False,
)
```

### B.3 Multisite Polynomial Calibration (`fit_multisite_calibration_polynomial`)
For $K$-state coupled groups (such as 3-state `HIS` with independent variables $\lambda_0, \lambda_1$ and $\lambda_2 = 1 - \lambda_0 - \lambda_1$), fits a single conservative scalar potential $W(\lambda_0, \dots, \lambda_{K-2})$ to simplex-projected derivatives and exports per-state `dvdlCoefficients` in exact `ConstantPHMath::calcPowerComponents` order:

```python
from omm_cph.calibration import fit_multisite_calibration_polynomial

ms_res = fit_multisite_calibration_polynomial(
    lambda_grid=simplex_grid,           # shape (N_pts, K) or (N_pts, K - 1)
    mean_dvdl_per_coord=dvdl_means,     # shape (N_pts, K) or (N_pts, K - 1)
    num_states=3,
    max_degree=6,
)
# ms_res.coefficients_per_state[k] -> pass to setGroupTypeStateParameters(typeIdx, k, ...)
```

---

## Step C: Equilibration, Production CpHMD, and pH Titration Series

`ConstantPHSimulation` wraps `openmm.app.Simulation` while managing pH updates (including multisite pH-tracking reference states), frozen-$\lambda$ minimization/equilibration, ZIP checkpointing (`openmm.chk` + `cph_state.json`), and pH sweeps (`run_ph_series`), paired with `LambdaReporter` (CSV or NPZ):

```python
import openmm
from omm_cph import ConstantPHSimulation, LambdaReporter

integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
cph_sim = ConstantPHSimulation(
    topology=pdb.topology,
    system=system,
    integrator=integrator,
    cph_force=cph_force,
    positions=positions_nm,
    multisite_ph_tracking_states=builder.ph_tracking_states,
)

# 1. Minimize and equilibrate coordinates with lambda frozen (calibrationMode=True temporarily)
cph_sim.minimize(tolerance=10.0, maxIterations=200)
cph_sim.equilibrate(steps=50_000, freeze_lambda=True, temperature=300.0)

# 2. Production CpHMD with CSV or NPZ LambdaReporter
reporter = LambdaReporter(
    file="lambda_pH7.0.csv",
    reportInterval=500,
    cph_force=cph_force,
    report_dvdl=False,
    report_energies=False,
)
cph_sim.reporters.append(reporter)
cph_sim.run_production(steps=5_000_000, pH=7.0)
reporter.close()

# Save & restore combined Cartesian + lambda/velocity/pH checkpoint
cph_sim.save_checkpoint("cph_checkpoint.zip")

# Or run an automated pH titration series
trajs_by_ph = cph_sim.run_ph_series(
    pH_values=[2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
    steps_per_ph=500_000,
    equilibration_steps_per_ph=50_000,
    report_interval=500,
    output_dir="titration_out",
)
```

---

## Step D: Protonation Fractions, Tautomer Populations, and $\text{p}K_a$ Analysis (`omm_cph.analysis`)

Following Aho et al. (2022) and `phbuilder`, physical end-state populations use symmetric state cutoffs:
- **Protonated ($\lambda = 0$ state)**: $\lambda < 0.2$
- **Deprotonated ($\lambda = 1$ state)**: $\lambda > 0.8$
- **Transition region ($0.2 \le \lambda \le 0.8$)**: excluded from state counts when computing the deprotonated fraction $S(\text{pH})$:

$$S(\text{pH}) = \frac{N(\lambda > 0.8)}{N(\lambda < 0.2) + N(\lambda > 0.8)}$$

For **multisite ($K$-state)** groups (e.g., 3-state `HIS`), `compute_multisite_populations` assigns state $k$ whenever $\lambda_k > 0.8$ and all $\lambda_{m\ne k} < 0.2$.

### Fitting the Hill / Henderson–Hasselbalch Equation
```python
from omm_cph.analysis import (
    compute_protonation_fraction,
    compute_multisite_populations,
    fit_titration_curve,
)

# 1. Per-site protonation stats (includes n_transitions, n_0_to_1, n_1_to_0, deprot_stderr)
res = compute_protonation_fraction(
    lambda_traj, low_cutoff=0.2, high_cutoff=0.8, n_blocks=5
)
print(f"S_deprot = {res.deprot_fraction:.3f} +/- {res.deprot_stderr:.3f} ({res.n_transitions} transitions)")

# 2. Fit Henderson-Hasselbalch (fix_hill_n=True) or generalized Hill equation:
#    S(pH) = 1 / (1 + 10^(n * (pKa - pH)))
fit = fit_titration_curve(
    pH_values=pH_values,
    deprot_fractions=site_S_by_pH,
    stderrs=site_stderr_by_pH,
    fix_hill_n=False,
)
print(f"Estimated pKa = {fit.pka:.2f} +/- {fit.pka_stderr:.2f} (Hill n = {fit.hill_n:.2f}, R^2 = {fit.r_squared:.4f})")
```

### Diagnostic Checks for Converged CpHMD
- **Buffer sanity**: Verify $\lambda_{\text{buf}}$ stays comfortably inside $(0.1, 0.9)$ throughout the trajectory (never saturating at $0$ or $1$); if it approaches either boundary, increase `n_buffers` ($M$).
- **Transition frequency**: Check `res.n_transitions` for every titratable site to confirm reversible sampling between protonated and deprotonated basins.
- **Charge neutrality**: Confirm total system charge remains $0$ at every frame when `useChargeConstraints=True`.
