# 07 — Parameterizing New Compounds, Force Fields, and Ligands

This guide provides an end-to-end workflow for adding new titratable amino acids, non-standard residues, small-molecule ligands, or alternative force fields (such as **Amber ff14SB + TIP3P**) to `omm_cph` and OpenMM's native `ConstantPHForce`.

Use the bundled calibrated library (`calibrated_charmm36m_library()`) whenever your system uses standard **CHARMM36m + TIP3P** with the calibration cutoff/switching settings (`cutoff = 1.2` nm, `switch = 1.0` nm, `ewaldErrorTolerance = 5e-4`). You need to parameterize or recalibrate when you:

- Switch force fields (e.g., **Amber ff14SB + TIP3P**), water models, or electrostatic cutoff/switching settings.
- Add a non-standard amino acid (e.g., phosphorylated residue, modified side chain) or a small-molecule ligand with a titratable group.
- Add a custom multi-tautomer / multisite ($K$-state) protonation scheme.

---

## 1. Protonated Topology & Dummy-Hydrogen Conventions

Following **Aho et al. (JCTC 2022)** and **Buslaev et al. (JCTC 2022)**, `ConstantPHForce` interpolates **only partial charges** across protonation states—bonded terms and Lennard-Jones ($\sigma$, $\epsilon$) parameters stay fixed:

1. **Always build the topology in the fully protonated state.**
   - Every titratable proton (e.g., `HD2` on `ASP`/`ASH`, `HE2` on `GLU`/`GLH`, `HD1` and `HE2` on `HIS`/`HSP`/`HIP`, `HZ3` on `LYS`, `HH` on `TYR`, `HG`/`HG1` on `CYS`) must be present as a real atom in the `Topology`.
   - In deprotonated states ($\lambda = 1$ for 2-state residues), set the departing hydrogen's partial charge to `0.0`, while keeping its bond, angle, torsion, and LJ parameters intact (zero-LJ dummy hydrogens remain valid).
2. **Preserve 1–4 scaled exceptions for zero-charge dummy hydrogens.**
   - OpenMM omits `NonbondedForce` exceptions whose initial `chargeProd == 0` and `epsilon == 0`, which would break dynamic $\lambda$-dependent 1–4 electrostatics. `ConstantPHBuilder.discover_scaled_14_exceptions()` traverses all topological bond-distance-3 pairs touching titratable atoms, creates/preserves the exception in `NonbondedForce`, and registers it with `ConstantPHForce.addScaled14Exception(p1, p2, coulomb14_scale)`.
3. **Force-field capping & atom-naming differences.**
   - **CHARMM36m** (`charmm36.xml`, `charmm36/water.xml`): Capped model compounds (`ACE-X-CT3` / `ACE-X-CT2`) are single-residue patches (`HN`, `HB1/HB2`, `HG1/HG2`, `HD1/HD2`, `HE1/HE2`, `CYS:HG1`).
   - **Amber ff14SB** (`amber14/protein.ff14SB.xml`, `amber14/tip3p.xml`): Capped model compounds (`ACE-X-NME` / `ACE-X-NHE`) are **3 separate residues** (`ACE`, middle residue `ASH`/`GLH`/`HIP`/`LYS`/`TYR`/`CYS`, and `NME`/`NHE`) using PDB v3 atom names (`H`, `HB2/HB3`, `HG2/HG3`, `HD2/HD3`, `HE2/HE3`, `CYS:HG`).
   - `ConstantPHBuilder._resolve_residue_atoms()` automatically aliases methylene pairs (`H*1/H*2 <-> H*2/H*3`), thiol hydrogen (`HG1 <-> HG`), and backbone amide hydrogen (`H <-> HN`) without mapping two logical atoms to the same particle index.
   - **Amber ff14SB fixed-backbone sidechain-only rule**: Unlike CHARMM36, raw `amber14/protein.ff14SB.xml` RESP templates alter backbone (`N`, `H`, `CA`, `HA`, `C`, `O`) charges between protonated and deprotonated states ($\sum \Delta q_{\text{NHCO}} = -0.1536\ e$ for `ASP`/`GLU`, $-0.1859\ e$ for `HIS`/`LYS`). In an `ACE-X-NME` model compound, `X.N` has 1–4 electrostatic interactions (`scale = 1/1.2`) with `ACE.HH31/32/33` (`+0.3369 e`), artificially stabilizing deprotonation by `-27.45 kJ/mol`, whereas in proteins those 1–4 partners are `(i-1).N/CB/HA` (`~ -0.52 e`, opposite sign) — causing a `~ +18 kJ/mol` (`+3.16 pH unit`) transferability shift in direct MD (`ACE-ASH-NME` vs `ACE-ALA-ASH-ALA-NME`). Therefore, `default_amber14sb_library()` keeps backbone atoms (`N`, `H`, `CA`, `HA`, `C`, `O`) **fixed** at their protonated `ff14SB` values (omitted from `atom_names`) and absorbs the small backbone residual into `CB` so $\Delta Q = -1.0000\ e$ is strictly confined to the side chain (matching Amber `constph.lib` and Sequeira et al., *J. Chem. Theory Comput.* 2024, `st-AMBER 14SB`). This also keeps terminal titratable residues consistent with internal residues.

---

## 2. State Charge Definitions & `coulomb14_scale`

- **2-state residues ($K = 1$ coordinate)**:
  - `state0_charges` holds the protonated ($\lambda = 0$) partial charges.
  - `states[0].charges` holds the deprotonated ($\lambda = 1$) partial charges.
  - `states[0].reference_pka` holds the experimental model-compound $\text{p}K_a$ (e.g., `3.65` for `ASP`, `4.25` for `GLU`, `10.4` for `LYS`, `9.8` for `TYR`, `8.55` for `CYS`).
- **Multisite residues ($K \ge 2$ constrained coordinates, $\sum_k \lambda_k = 1$)**:
  - `state0_charges` is set to `0.0` for all atoms in `atom_names`.
  - `states[0..K-1]` store the full partial charges of each tautomer/protonation state (e.g., `HSP`/`HIP`, `HSD`/`HID`, `HSE`/`HIE` for 3-state `HIS`).
  - The reference state (e.g., `HSP`/`HIP`) sets `reference_pka: null` (`None`) so it tracks simulation `pH` via `ConstantPHSimulation.set_pH()` and `PHReplicaExchange`.
  - Use `default_barrier = 2.5` kJ/mol per coordinate for 3-state residues because crossing an edge `(1,0,0) -> (0,0,1)` traverses two coordinates simultaneously (`2.5 × 2 = 5.0` kJ/mol effective edge barrier).
- **Exact net-charge invariance**:
  - Verify `sum(state0_charges.values())` and `sum(st.charges.values())` are exact integers (within `1e-4` e) so charge-neutrality constraints (`useChargeConstraints=True`) keep total box charge strictly zero.
- **`coulomb14_scale`**:
  - Stored at the top level of `ParameterLibrary` and automatically propagated by `ConstantPHBuilder.build_constant_ph_force(..., coulomb14_scale=None)`.
  - Use `1.0` for **CHARMM36m**, `0.8333333333333334` (`1.0 / 1.2`) for **Amber ff14SB**, or your ligand force field's exact `coulomb14scale` attribute.
- **Deriving charges for new compounds**:
  - *Amber-family / GAFF2*: Run QM optimization + electrostatic potential + RESP fitting (e.g., HF/6-31G* via `antechamber`/`resp`) on **both** protonation states with identical atom ordering (keeping departing H atoms as `q = 0` in the deprotonated state), or AM1-BCC with manual zeroing + charge redistribution if rapid prototyping.
  - *CHARMM / CGenFF*: Parameterize both states in CGenFF/ParamChem and keep bonded/LJ parameters from the protonated state.
  - *Amber ff14SB `TYR` note*: OpenMM's `amber14/protein.ff14SB.xml` defines protonated `TYR` (`q = 0.0000` e) but omits deprotonated `TYM`. In `default_amber14sb_library()`, `TYR` uses exact `amber14/protein.ff14SB.xml` RESP charges for `state0_charges` and phenolate-delocalized charges (`HH = 0.0`, backbone + `CB/HB2/HB3` unchanged, `-1.0000` e delocalized symmetrically across the ring) for `TYR_deprot`. Replace with custom RESP `TYM` charges if desired.

---

## 3. `ParameterLibrary` JSON Schema

All built-in and custom parameter libraries serialize to a single JSON file loaded via `load_parameter_library()` and written via `save_parameter_library()`.

```json
{
  "forcefield_name": "Custom_FF",
  "coulomb14_scale": 0.8333333333333334,
  "buffer": {
    "name": "BUF",
    "mass": 12.011,
    "q_min": -0.5,
    "q_max": 0.5,
    "sigma_nonwater": 0.35,
    "epsilon_nonwater": 0.4,
    "c12_nonwater": 5.406752812890621e-06,
    "sigma_ot": 0.28253,
    "epsilon_ot": 1.59548,
    "sigma_ht": 0.145,
    "epsilon_ht": 0.4,
    "dvdl_coefficients": [0.0],
    "calibrated": false
  },
  "residues": {
    "LIG": {
      "name": "LIG",
      "atom_names": ["O1", "H1", "C1"],
      "state0_charges": {"O1": -0.55, "H1": 0.43, "C1": 0.12},
      "states": [
        {
          "name": "LIG_deprot",
          "charges": {"O1": -0.92, "H1": 0.0, "C1": -0.08},
          "reference_pka": 6.8,
          "dvdl_coefficients": [0.0]
        }
      ],
      "residue_names": ["LIG", "LGP"],
      "default_barrier": 5.0,
      "calibrated": false
    },
    "HIS": {
      "name": "HIS",
      "atom_names": ["CB", "HB2", "HB3", "CG", "ND1", "HD1", "CE1", "HE1", "NE2", "HE2", "CD2", "HD2"],
      "state0_charges": {"CB": 0.0, "...": 0.0},
      "states": [
        {"name": "HIP", "charges": {"...": 0.0}, "reference_pka": null, "dvdl_coefficients": [0.0]},
        {"name": "HSD", "charges": {"...": 0.0}, "reference_pka": 6.92, "dvdl_coefficients": [0.0]},
        {"name": "HSE", "charges": {"...": 0.0}, "reference_pka": 6.53, "dvdl_coefficients": [0.0]}
      ],
      "residue_names": ["HIS", "HIP", "HID", "HIE"],
      "default_barrier": 2.5,
      "calibrated": false
    }
  },
  "metadata": {
    "water_model": "tip3p",
    "nonbonded_cutoff_nm": 1.0,
    "switch_distance_nm": null
  }
}
```

Key fields:
- `dvdl_coefficients`: Descending-power polynomial coefficients for $dV^{\text{MM}}/d\lambda_k$ in kJ/mol. For $K$-state multisite residues, state $K - 1$ coefficients are identically zeros because $\lambda_{K-1} = 1 - \sum_{k=0}^{K-2} \lambda_k$.
- `calibrated`: Automatically set to `true` by `scripts/calibrate_compound.py` after TI + IBR completes.

---

## 4. Proton Buffer (`BUF`) Calibration

`BufferSpec` defaults to the Buslaev et al. (JCTC 2022) TIP3P proton-buffer Lennard-Jones parameters (`mass = 12.011` u, `q_min = -0.5` e, `q_max = +0.5` e, purely repulsive non-water $C_{12}$, explicit `BUF-OT` / `BUF-HT` LJ via a `CustomNonbondedForce` interaction group).

**When to recalibrate `BUF`:** Any time you change water model (e.g., `TIP3P` $\to$ `OPC`/`SPC/E`), PME cutoff/switching (`1.2/1.0` nm vs `1.0/None`), `ewaldErrorTolerance`, or temperature.

`scripts/calibrate_compound.py` calibrates `BUF` in a strictly charge-neutral 2-`BUF` pure-water box (`lam_0 = lam`, `lam_1 = 1 - lam`, combining both sites by symmetry across 11 windows):

```bash
pixi run calibrate-compound -- \
  --forcefield amber14sb \
  --platform CUDA \
  --residues BUF \
  --box-nm 3.2 \
  --ti-equil-steps 15000 \
  --ti-prod-steps 100000 \
  --degree-buf 4
```

*(For a custom water XML, pass `--forcefield custom --ff-xml path/to/water.xml --input-lib my_lib.json --residues BUF`.)*

---

## 5. 1D & Multisite TI + IBR Calibration Workflow

`ConstantPHBuilder` uses **constrained** calibration with collective `BUF` particles so the box stays strictly neutral ($Q_{\text{tot}} = 0$) at every $\lambda$:

1. **Phase A — Fixed-$\lambda$ Thermodynamic Integration (TI)** (`calibrationMode=True`):
   - **1D (2-state)**: 11 evenly spaced windows $\lambda \in [0, 1]$, with buffer coordinate coupled as $\lambda_{\text{buf}}(\lambda) = \lambda_{\text{buf}}(0) + \alpha \lambda$, $\alpha = -\Delta Q / (M \Delta q_{\text{buf}})$. The exact constrained derivative includes the buffer residual:
     $$\left\langle \frac{\partial V}{\partial \lambda} \right\rangle_{\text{eff}} = \left\langle \frac{\partial V_{\text{elec}}}{\partial \lambda} \right\rangle + \alpha \left\langle \frac{\partial V_{\text{elec}}}{\partial \lambda_{\text{buf}}} + \frac{\partial V_{\text{MM}}}{\partial \lambda_{\text{buf}}} \right\rangle.$$
     Fits a degree-5 polynomial (`--degree-1d 5`) to `mean_dvdl`.
   - **Multisite ($K$-state)**: Generates a regular barycentric simplex grid (`generate_simplex_grid(K, step=0.2)`, 21 windows for `K=3`) and fits a single conservative scalar potential $W(\lambda_0, \dots, \lambda_{K-2})$ (`--degree-multisite 3`) via `run_ti_calibration_multisite()`.
2. **Phase B — Free-$\lambda$ Inverse-Boltzmann Refinement (IBR)** (`barrier = 0.0`, `pH = ref_pKa` or equal `ref_pka = 7.0` for multisite):
   - **1D**: Uses 5-point bin-averaged Boltzmann DWP wall quadrature (`subtract_dwp_walls=True`) and a conservative residual degree (`--ibr-degree 3`) with damped updates (`0.5`, `0.35`, `0.25`) over 3 rounds.
   - **Multisite**: Uses permutation-symmetric equal-area barycentric triangle binning (`--ibr-degree-multisite 2`) so all corners are treated symmetrically without edge overfitting.
3. **Reusable Python Box Builders (`omm_cph.models`)**:
   - `build_capped_amino_acid(..., forcefield="charmm36m" | "amber14sb")`: Builds `ACE-X-CT3`/`CT2` (CHARMM36m) or 3-residue `ACE-X-NME`/`NHE` (Amber ff14SB).
   - `build_buffer_calibration_box(..., forcefield="charmm36m" | "amber14sb")`: Pure water box for `BUF` TI.
   - `build_solvated_solute_box(forcefield_files=..., solute_path=..., box_nm=3.2, ...)`: Loads any user-supplied protonated PDB or PDBx/mmCIF file (or `(topology, positions)`), minimizes in vacuum, centers in a cubic box (or uses `padding_nm`), solvates, and creates a PME `System`.

---

## 6. Torsion-Barrier Tuning

In **CHARMM36m** and **Amber ff14SB**, protonated `ASP`/`ASH` and `GLU`/`GLH` carboxyl `C-O-H` torsions have high barriers that trap `syn`/`anti` rotamers on sub-nanosecond timescales:

- `ConstantPHBuilder.lower_carboxyl_dihedral_barriers(system, topology, target_barrier_kj=2.0)` caps `PeriodicTorsionForce` barrier heights on `CG-OD1/2-HD1/2` and `CD-OE1/2-HE1/2` torsions.
- Both `scripts/calibrate_charmm36m.py` and `scripts/calibrate_compound.py` apply `--carboxyl-barrier-kj 2.0` by default (pass `--no-lower-carboxyl` to disable for ligands without carboxyl groups or to keep force-field torsions untouched).
- For custom ligands containing carboxylic acids, phenols, or thiols with slow proton-orientation switching, inspect `PeriodicTorsionForce` terms touching the departing hydrogen and lower the barrier only during CpHMD sampling if `syn`/`anti` trapping causes bimodal $\lambda$ equilibration.

---

## 7. Convergence Criteria & Validation Checks

Before promoting a calibrated JSON library to production simulations, run 3-point validation (`pH = ref_pKa - 1, ref_pKa, ref_pKa + 1`) with the production double-well barrier (`barrier = 5.0` kJ/mol for 2-state, `2.5` kJ/mol per coordinate for 3-state) and verify:

| Diagnostic | Target | Action if not met |
| :--- | :--- | :--- |
| TI polynomial fit RMSD | `< 1.0–1.5` kJ/mol (1D), `< 2.0` kJ/mol (3-state) | Increase `--ti-prod-steps` or polynomial degree |
| IBR PMF flatness error | `< 1.0–1.5` kJ/mol across populated bins | Add an IBR round or increase `--ibr-prod-steps` |
| IBR $S(\text{pH}=\text{p}K_a^{\text{ref}})$ | `0.50 ± 0.05` (or equal tautomer/protonated balance) | Run additional free-$\lambda$ IBR sampling |
| Validation $\text{p}K_a$ error ($\text{p}K_a^{\text{fit}} - \text{p}K_a^{\text{ref}}$) | `|err| <= 0.1–0.2` pH units | Use longer `--val-prod-steps` (e.g., `2 ns/pH`); check slow sidechain torsions (`CYS`, `TYR`, `GLU`) |
| Validation midpoint resets | Enabled automatically in `calibrate_compound.py` | Avoids basin memory between pH windows; fit with unweighted Henderson–Hasselbalch (`stderrs=None`) |
| Buffer $\lambda_{\text{buf}}$ range | Stays inside `(0.1, 0.9)` | Increase `--n-buffers` ($M$) if approaching `0` or `1` |
| Transition count `n_transitions` | `>= 10–20` per pH near $\text{p}K_a$ | Check `barrier`, `lambda_mass`, and `thermostat_tau` |

---

## 8. Worked Examples

### A. Custom Small-Molecule Ligand

Suppose you have a protonated ligand PDB (`lig_prot.pdb`), OpenMM ForceField XML (`lig.xml`, plus `amber14/tip3p.xml`), and an initial `ParameterLibrary` JSON (`lig_init.json`) defining `LIG` with `coulomb14_scale = 0.8333333333333334` and uncalibrated `dvdl_coefficients = [0.0]`:

```bash
pixi run calibrate-compound -- \
  --forcefield custom \
  --ff-xml amber14/tip3p.xml lig.xml \
  --solute-pdb lig_prot.pdb \
  --target-residue-index 0 \
  --input-lib lig_init.json \
  --output-lib lig_calibrated.json \
  --report-json lig_calibration_report.json \
  --residues BUF LIG \
  --cutoff-nm 1.0 \
  --switch-nm none \
  --no-lower-carboxyl \
  --box-nm 3.2 \
  --ti-equil-steps 15000 \
  --ti-prod-steps 100000 \
  --ibr-rounds 3 \
  --ibr-prod-steps 500000 \
  --val-prod-steps 1000000 \
  --platform CUDA \
  --resume
```

*(If `BUF` is already calibrated for the same water model and cutoff inside `lig_init.json`, omit `BUF` from `--residues`.)*

### B. Full Amber ff14SB + TIP3P Calibration & Protein Benchmarks

Run locally or on a CUDA GPU via Pixi:

```bash
# 1. Calibrate & validate BUF + all 6 standard titratable residues (ASP, GLU, LYS, TYR, CYS, 3-state HIS)
pixi run calibrate-compound -- \
  --forcefield amber14sb \
  --platform CUDA \
  --box-nm 3.2 \
  --npt-equil-steps 25000 \
  --ti-equil-steps 15000 \
  --ti-prod-steps 100000 \
  --ibr-rounds 3 \
  --ibr-equil-steps 15000 \
  --ibr-prod-steps 500000 \
  --val-equil-steps 25000 \
  --val-prod-steps 1000000 \
  --resume

# 2. Benchmark Amber ff14SB protein pKa recovery with pH-REMD
pixi run benchmark-protein -- \
  --forcefield amber14sb \
  --benchmark cardiotoxinv \
  --platform CUDA \
  --mode remd \
  --library omm_cph/data/amber14sb_tip3p_calibrated.json \
  --output-dir amber_1cvo_out
```

Or run the turnkey Google Colab / Linux CUDA script (with automatic Google Drive checkpointing):

```bash
# Calibrate Amber ff14SB + TIP3P only:
bash scripts/colab_calibrate_amber14sb.sh

# Calibrate + run 1CVO, BBL, and HEWL pH-REMD benchmarks:
RUN_PROTEIN_BENCHMARKS=1 bash scripts/colab_calibrate_amber14sb.sh
```
