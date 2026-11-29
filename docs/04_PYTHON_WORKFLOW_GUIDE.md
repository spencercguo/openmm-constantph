# 04 — Python Workflow Guide (`omm_cph`)

This guide documents the practical end-to-end Python workflow provided by the `omm_cph` package (built in Step 7 on top of OpenMM's native `ConstantPHForce`). It replicates the `phbuilder` (Jansen et al., JCIM 2024) + Aho/Buslaev (JCTC 2022) protocol directly in OpenMM.

> [!NOTE]
> The `omm_cph/` package is implemented in **Step 7** of the [Implementation Roadmap](03_IMPLEMENTATION_ROADMAP.md). The API names and workflow stages below define the exact interface contract between `omm_cph` and `openmm.ConstantPHForce`.

---

## Step A: Preparing a Protein / Peptide Topology (`ConstantPHBuilder`)

### What `ConstantPHBuilder` Automates
1. **Titratable residue parameterization (CHARMM36m-CpHMD)**:
   - Maps standard titratable residues (`ASP`, `GLU`, `HIS` 3-state, `LYS`, `TYR`, `CYS`, plus N- and C-termini) to their protonated/deprotonated partial-charge states (`state0Charges` and `charges`), reference $\text{p}K_a$ values, and calibrated $V^{\text{MM}}$ polynomial coefficients.
   - Ensures dummy titratable hydrogens (e.g., `HD2` on `ASP`, `HE2` on `GLU`, `HD1`/`HE2` on `HIS`) are present in the starting topology even if simulation starts deprotonated.
2. **Buslaev et al. (2022) carboxyl dihedral barrier lowering**:
   - Lowers the `C-O-H` dihedral barrier on protonated `ASP` and `GLU` carboxylates so syn/anti hydrogen rotamers interconvert rapidly on the MD timescale rather than getting kinetically trapped during $\lambda$ transitions.
3. **Automatic 1-4 scaled exception discovery**:
   - Scans `NonbondedForce` exceptions and registers every 1-4 pair where at least one atom belongs to a titratable site via `cph.addScaled14Exception(p1, p2, s14)`.
   - Ensures dummy-H 1-4 pairs (which may start with `chargeProd == 0` and `epsilon == 0`) are preserved and dynamically updated.
4. **Charge-neutralizing `BUF` particle insertion**:
   - Inserts $M$ Buslaev-parameterized `BUF` buffer particles into the solvent box (displacing overlapping waters if needed), registers them as a collective buffer site (`isBuffer=True, bufferMultiplier=M`), and sets $\lambda_{\text{buf}}(0)$ so total system charge $Q_{\text{tot}}(0) = 0$.
   - Rule of thumb: choose $M$ large enough that the buffer's $[-0.5, +0.5]\,e$ charge window per particle ($M\Delta Q_{\text{buf}} = M\,e$ total span) comfortably absorbs the maximum total charge swing of all titratable residues across the pH range while keeping $\lambda_{\text{buf}} \in [0.1, 0.9]$.

### Conceptual Usage
```python
from openmm import app, unit
import openmm
from omm_cph import ConstantPHBuilder

pdb = app.PDBFile("protein_solvated.pdb")
forcefield = app.ForceField("charmm36.xml", "charmm36/water.xml")

builder = ConstantPHBuilder(pdb.topology, pdb.positions, forcefield)
builder.add_titratable_residues(
    residues=["ASP", "GLU", "HIS", "LYS"],  # or explicit chain/resid selection
    barrier=5.0 * unit.kilojoule_per_mole,
)
builder.lower_carboxyl_dihedral_barriers()  # Buslaev et al., 2022
builder.add_buffer_particles(
    num_buffers=20,                          # M copies sharing collective lambda_buf
    initial_pH=7.0,
)

system, topology, positions, cph_force = builder.build(
    nonbondedMethod=app.PME,
    nonbondedCutoff=1.2 * unit.nanometer,
    constraints=app.HBonds,
    pH=7.0,
    temperature=300.0 * unit.kelvin,
    lambdaMass=5.0,
    thermostatTau=2.0 * unit.picosecond,
)
```

---

## Step B: Calibrating New Titratable Groups ($V^{\text{MM}}$ Polynomial & IBR)

To parameterize a new chemical group (e.g., a non-canonical amino acid, small-molecule ligand, or custom force field variant), calibrate $V^{\text{MM}}(\boldsymbol{\lambda})$ on a blocked model compound (e.g., `ACE-X-NH2`) in water so that the net free energy change in solution vanishes when $\text{pH} = \text{p}K_a^{\text{ref}}$.

### B.1 1D Thermodynamic Integration (`run_ti_calibration_1d`)
Runs fixed-$\lambda$ calibration simulations (`cph.setCalibrationMode(True)`) across a grid $\lambda \in \{0.0, 0.1, \dots, 1.0\}$ (optionally extending slightly into $[-0.05, 1.05]$), records $\langle \partial V_{\text{elec}} / \partial \lambda \rangle_{\lambda}$ at each window, and fits a polynomial $P(\lambda) = \sum_{j=0}^{N-1} c_j \lambda^{N-1-j}$ (highest degree first):

```python
from omm_cph.calibration import (
    run_ti_calibration_1d,
    inverse_boltzmann_refinement_1d,
)

# 1. Fixed-lambda TI sweep -> initial dvdlCoefficients [c_{N-1}, ..., c_0]
coeffs_ti, ti_profile = run_ti_calibration_1d(
    system=model_system,
    positions=model_positions,
    cph_force=model_cph,
    lambdas=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    degree=3,                     # cubic dV/dl -> quartic V^MM (4 coeffs)
    steps_per_window=250_000,     # e.g. 500 ps at 2 fs
    platform_name="Metal",        # or "CPU", "CUDA", "OpenCL"
)
```

### B.2 Iterative Inverse-Boltzmann Refinement (`inverse_boltzmann_refinement_1d`)
Even after subtracting the TI polynomial, small sampling biases or $\text{erf}$ wall edge effects can leave residual curvature in the free-energy profile $F(\lambda)$ at $\text{pH} = \text{p}K_a^{\text{ref}}$ and `barrier = 0.0`. Running short unconstrained CpHMD at $\text{pH} = \text{p}K_a^{\text{ref}}$ with `barrier = 0.0` measures the empirical probability density $P(\lambda)$ and updates:

$$\Delta F(\lambda) = -k_B T \ln P(\lambda) \quad \Longrightarrow \quad \Delta c \leftarrow \text{fit}\!\left(\frac{d\,\Delta F(\lambda)}{d\lambda}\right)$$

```python
# 2. Iterative IBR at pH == ref_pKa with barrier=0.0 until F(lambda) is flat (< 0.5 kJ/mol)
coeffs_refined, history = inverse_boltzmann_refinement_1d(
    system=model_system,
    positions=model_positions,
    cph_force=model_cph,
    initial_coeffs=coeffs_ti,
    iterations=4,
    steps_per_iter=500_000,
    platform_name="Metal",
)
```

### B.3 Multisite Polynomial Calibration (`fit_multisite_calibration_polynomial`)
For $K$-state coupled groups (such as 3-state `HIS` with independent variables $\lambda_0, \lambda_1$ and $\lambda_2 = 1 - \lambda_0 - \lambda_1$):
1. Sample TI windows on a simplex grid $\{(\lambda_0, \lambda_1) : \lambda_0, \lambda_1 \ge 0,\; \lambda_0 + \lambda_1 \le 1\}$.
2. Record $\langle \partial V_{\text{elec}} / \partial \lambda_k \rangle$ for $k = 0, \dots, K-1$.
3. Fit multivariate coefficients ordered identically to `ConstantPHMath::calcPowerComponents` (descending total degree $d_{\max} \dots 0$, reverse-lexicographic monomials) so `setGroupTypeStateParameters(typeIndex, k, ...)` receives the exact coefficient vectors:

```python
from omm_cph.calibration import fit_multisite_calibration_polynomial

coeffs_by_state = fit_multisite_calibration_polynomial(
    lambda_points=simplex_grid,   # shape (N_pts, K - 1)
    mean_dvdl=dvdl_means,         # shape (N_pts, K)
    max_degree=3,                 # 10 coefficients for K=3 (2 independent vars)
)
```

---

## Step C: Equilibration, Production CpHMD, and pH Titration Series

`ConstantPHSimulation` wraps `openmm.app.Simulation` while exposing `ConstantPHForce` live state, checkpointing (saving both Cartesian coordinates/velocities and $\lambda, v_\lambda$), and `LambdaReporter`.

```python
from openmm import unit
import openmm
from omm_cph import ConstantPHSimulation, LambdaReporter

# 1. Equilibrate coordinates with lambda frozen (calibrationMode=True or barrier minimization)
cph_force.setCalibrationMode(True)
cph_force.updateParametersInContext(sim.context)
sim.minimizeEnergy()
sim.step(50_000)  # 100 ps NVT/NPT equilibration

# 2. Switch to production CpHMD
cph_force.setCalibrationMode(False)
cph_force.updateParametersInContext(sim.context)

sim.reporters.append(
    LambdaReporter(
        file="lambda_pH7.0.dat",
        reportInterval=500,       # every 1 ps at dt=2 fs
        cph_force=cph_force,
        include_velocities=False,
        include_dvdl=False,
    )
)
sim.step(5_000_000)               # 10 ns production
```

### Running a pH Titration Series
Reuse a single equilibrated topology/system across multiple pH replicas (either in parallel processes or sequentially via `cph.setPH(pH)` + `cph.updateParametersInContext(context)`):

```python
pH_values = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
for pH in pH_values:
    cph_force.setPH(pH)
    cph_force.updateParametersInContext(sim.context)
    # Re-equilibrate lambdas briefly, then record lambda_pH{pH}.dat
```

---

## Step D: Protonation Fractions, Tautomer Populations, and $\text{p}K_a$ Analysis (`omm_cph.analysis`)

Following Aho et al. (2022) and `phbuilder`, physical end-state populations use symmetric state cutoffs:
- **Protonated ($\lambda = 0$ state)**: $\lambda < 0.2$
- **Deprotonated ($\lambda = 1$ state)**: $\lambda > 0.8$
- **Transition region ($0.2 \le \lambda \le 0.8$)**: excluded from state counts when computing the deprotonated fraction $S(\text{pH})$:

$$S(\text{pH}) = \frac{N(\lambda > 0.8)}{N(\lambda < 0.2) + N(\lambda > 0.8)}$$

For **multisite ($K$-state)** groups (e.g., 3-state `HIS`), state $k$ is assigned whenever $\lambda_k > 0.8$ (and all other $\lambda_{j\ne k} < 0.2$), yielding tautomer fractions $f_{\text{HSP}}, f_{\text{HSD}}, f_{\text{HSE}}$ and macroscopic deprotonated fraction $S = \frac{f_{\text{HSD}} + f_{\text{HSE}}}{f_{\text{HSP}} + f_{\text{HSD}} + f_{\text{HSE}}}$.

### Fitting the Hill / Henderson–Hasselbalch Equation
```python
from omm_cph.analysis import (
    compute_protonation_fractions,
    compute_multisite_populations,
    count_transitions,
    fit_hill_equation,
)

# 1. Per-site fractions and transition counts at each pH
fractions = compute_protonation_fractions(
    lambda_trajectory, low_cutoff=0.2, high_cutoff=0.8
)
n_transitions = count_transitions(
    lambda_trajectory, low_cutoff=0.2, high_cutoff=0.8
)

# 2. Fit Henderson-Hasselbalch (Hill coefficient n=1) or generalized Hill equation:
#    S(pH) = 1 / (1 + 10^(n * (pKa - pH)))
pKa, hill_n, pKa_err = fit_hill_equation(
    pH_values=pH_values,
    deprotonated_fractions=site_S_by_pH,
    fix_hill_n=False,  # set True for strict Henderson-Hasselbalch (n = 1)
)
print(f"Estimated pKa = {pKa:.2f} +/- {pKa_err:.2f} (Hill n = {hill_n:.2f})")
```

### Diagnostic Checks for Converged CpHMD
- **Buffer sanity**: Verify $\lambda_{\text{buf}}$ stays comfortably inside $(0.1, 0.9)$ throughout the trajectory (never saturating at $0$ or $1$); if it approaches either boundary, increase `bufferMultiplier` $M$.
- **Transition frequency**: Check `count_transitions()` for every titratable site to confirm reversible sampling between protonated and deprotonated basins ($\ge 10\text{–}50$ transitions per trajectory is desirable; if too low, verify `barrier = 5.0` or lower slightly during equilibration).
- **Charge neutrality**: Confirm total system charge remains $0$ at every frame when `useChargeConstraints=True`.
