Parameterizing New Compounds and Force Fields
=============================================

This guide explains how to calibrate reference potentials
:math:`V^{\mathrm{MM}}(\boldsymbol{\lambda})` for new titratable amino acids,
non-standard residues, small-molecule ligands, or alternative force fields and
solvent models.

Recalibrate whenever you change the force field, water model, nonbonded cutoff
or switching distance, particle mesh Ewald (PME) error tolerance, or
temperature, or when you introduce a new titratable chemical group.

Topology and dummy-hydrogen conventions
---------------------------------------

``ConstantPHForce`` interpolates partial charges across protonation states while
keeping bonded terms and Lennard-Jones (:math:`\sigma`, :math:`\epsilon`)
parameters fixed:

1. **Build the input topology in the fully protonated state.** Every titratable
   hydrogen (such as ``HD2`` on ``ASP``, ``HE2`` on ``GLU``, ``HD1`` and ``HE2``
   on ``HIS``, ``HZ3`` on ``LYS``, ``HH`` on ``TYR``, and ``HG`` or ``HG1`` on
   ``CYS``) must be present as a real atom. In deprotonated states, set the
   departing hydrogen's partial charge to ``0.0`` while keeping its bonded and
   Lennard-Jones parameters intact.
2. **Preserve 1--4 scaled exceptions for dummy hydrogens.** OpenMM normally
   prunes ``NonbondedForce`` exceptions whose initial ``chargeProd`` and
   ``epsilon`` are both zero.
   :meth:`~omm_cph.builder.ConstantPHBuilder.discover_scaled_14_exceptions`
   identifies all topological 1--4 pairs touching titratable atoms, preserves
   their exceptions in ``NonbondedForce``, and registers them with
   ``ConstantPHForce.addScaled14Exception()``.
3. **Follow force-field capping and backbone conventions.**

   - **CHARMM36m:** Capped model compounds (``ACE-X-CT3`` or ``ACE-X-CT2``) are
     single-residue patches.
   - **Amber ff14SB:** Capped model compounds (``ACE-X-NME`` or ``ACE-X-NHE``)
     consist of three residues. Because raw Amber restrained electrostatic
     potential (RESP) templates alter backbone charges between protonation
     states, ``default_amber14sb_library()`` holds backbone atoms (``N``, ``H``,
     ``CA``, ``HA``, ``C``, ``O``) fixed at their protonated values and absorbs
     the small residual into ``CB`` so :math:`\Delta Q = -1.0\,e` stays strictly
     on the side chain. This ensures transferability between blocked model
     compounds and internal or terminal protein residues.

State charges and ``coulomb14_scale``
-------------------------------------

- **Two-state residues (:math:`K = 1`):** Store protonated (:math:`\lambda = 0`)
  charges in ``state0_charges`` and deprotonated (:math:`\lambda = 1`) charges
  in ``states[0].charges``, together with the experimental model-compound
  ``reference_pka``.
- **Multisite residues (:math:`K \ge 2`, :math:`\sum_k \lambda_k = 1`):** Set
  ``state0_charges`` to ``0.0`` for all atoms and store full partial charges in
  each entry of ``states``. Set ``reference_pka`` to ``None`` (``null`` in JSON)
  for the reference state so it tracks simulation pH automatically. Use
  ``default_barrier = 2.5`` kJ/mol per coordinate for three-state residues so
  edge transitions cross an effective 5.0 kJ/mol barrier.
- **Net-charge invariance:** Verify that the sum of partial charges in each
  state is an exact integer (within :math:`10^{-4}\,e`) so charge-neutrality
  constraints maintain :math:`Q_{\mathrm{tot}} = 0`.
- **1--4 electrostatic scaling:** Set ``coulomb14_scale`` at the top level of
  :class:`~omm_cph.parameters.ParameterLibrary` (``1.0`` for CHARMM36m,
  ``1.0 / 1.2`` for Amber ff14SB, or the exact value defined by your ligand
  force field).

``ParameterLibrary`` JSON schema
--------------------------------

Parameter libraries serialize to JSON via
:func:`~omm_cph.parameters.save_parameter_library` and load via
:func:`~omm_cph.parameters.load_parameter_library`:

.. code-block:: json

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
       }
     },
     "metadata": {
       "water_model": "tip3p",
       "nonbonded_cutoff_nm": 1.0,
       "switch_distance_nm": null
     }
   }

Calibrate proton buffer (``BUF``) particles
-------------------------------------------

:class:`~omm_cph.parameters.BufferSpec` defaults to the Buslaev et al. (2022)
TIP3P proton-buffer Lennard-Jones parameters. Recalibrate ``BUF`` whenever you
change the water model, PME cutoff or switching distance, error tolerance, or
temperature.

``scripts/calibrate_compound.py`` calibrates ``BUF`` in a charge-neutral pure
water box containing two coupled buffer particles
(:math:`\lambda_0 = \lambda`, :math:`\lambda_1 = 1 - \lambda`):

.. code-block:: bash

   pixi run calibrate-compound -- \
     --forcefield amber14sb \
     --platform CUDA \
     --residues BUF \
     --box-nm 3.2 \
     --ti-equil-steps 15000 \
     --ti-prod-steps 100000 \
     --degree-buf 4

Thermodynamic integration and inverse Boltzmann refinement
----------------------------------------------------------

Calibration proceeds in two stages under charge neutrality
(:math:`Q_{\mathrm{tot}} = 0` via collective ``BUF`` particles):

1. **Fixed-:math:`\lambda` thermodynamic integration (TI):** With
   ``calibrationMode=True``, sweep fixed :math:`\lambda` windows while coupling
   the buffer coordinate as
   :math:`\lambda_{\mathrm{buf}}(\lambda) = \lambda_{\mathrm{buf}}(0) + \alpha \lambda`,
   where :math:`\alpha = -\Delta Q / (M \Delta q_{\mathrm{buf}})`. The effective
   constrained derivative is

   .. math::

      \left\langle \frac{\partial V}{\partial \lambda} \right\rangle_{\mathrm{eff}}
      = \left\langle \frac{\partial V_{\mathrm{elec}}}{\partial \lambda} \right\rangle
      + \alpha \left\langle \frac{\partial V_{\mathrm{elec}}}{\partial \lambda_{\mathrm{buf}}}
      + \frac{\partial V^{\mathrm{MM}}}{\partial \lambda_{\mathrm{buf}}} \right\rangle.

   For two-state residues, :func:`~omm_cph.calibration.run_ti_calibration_1d`
   fits a 1D polynomial to these means. For :math:`K`-state multisite residues,
   :func:`~omm_cph.calibration.run_ti_calibration_multisite` samples a regular
   barycentric simplex grid and fits a single conservative scalar potential
   :math:`W(\lambda_0, \dots, \lambda_{K-2})`.

2. **Free-:math:`\lambda` inverse Boltzmann refinement (IBR):** With
   ``barrier=0.0`` at :math:`\mathrm{pH} = \mathrm{p}K_a^{\mathrm{ref}}`, run
   free :math:`\lambda`-dynamics and flatten the residual potential of mean
   force (PMF), :math:`\Delta V(\lambda) = -k_B T \ln P(\lambda)`, over two to
   three damped refinement rounds using
   :func:`~omm_cph.calibration.inverse_boltzmann_refinement_1d` or
   :func:`~omm_cph.calibration.inverse_boltzmann_refinement_multisite`.

Torsion-barrier tuning
----------------------

Protonated ``ASP`` and ``GLU`` carboxyl ``C-O-H`` torsions can trap ``syn`` and
``anti`` rotamers on sub-nanosecond timescales.
:meth:`~omm_cph.builder.ConstantPHBuilder.lower_carboxyl_dihedral_barriers` caps
those ``PeriodicTorsionForce`` barriers at ``target_barrier_kj`` (2.0--4.0
kJ/mol). Pass ``--no-lower-carboxyl`` to ``scripts/calibrate_compound.py`` for
ligands without carboxyl groups.

Convergence criteria
--------------------

After TI and IBR, validate each calibrated residue at three pH values
(:math:`\mathrm{p}K_a^{\mathrm{ref}} - 1`, :math:`\mathrm{p}K_a^{\mathrm{ref}}`,
and :math:`\mathrm{p}K_a^{\mathrm{ref}} + 1`) using the production double-well
barrier:

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Diagnostic
     - Target
     - Recommended action if not met
   * - TI polynomial fit RMSD
     - < 1.0--1.5 kJ/mol (1D), < 2.0 kJ/mol (3-state)
     - Increase ``--ti-prod-steps`` or polynomial degree
   * - IBR PMF flatness error
     - < 1.0--1.5 kJ/mol across populated bins
     - Add an IBR round or increase ``--ibr-prod-steps``
   * - Deprotonated fraction at :math:`\mathrm{pH} = \mathrm{p}K_a^{\mathrm{ref}}`
     - :math:`0.50 \pm 0.05`
     - Run additional free-:math:`\lambda` IBR sampling
   * - Validation :math:`|\mathrm{p}K_a^{\mathrm{fit}} - \mathrm{p}K_a^{\mathrm{ref}}|`
     - :math:`\le 0.1\text{--}0.2` pH units
     - Increase ``--val-prod-steps`` (for example, 2 ns per pH)
   * - Buffer :math:`\lambda_{\mathrm{buf}}` range
     - Remains inside :math:`(0.1, 0.9)`
     - Increase ``--n-buffers``
   * - Transition count
     - :math:`\ge 10\text{--}20` per pH near :math:`\mathrm{p}K_a`
     - Check ``barrier``, ``lambda_mass``, and ``thermostat_tau``

Worked example: calibrate a custom ligand
-----------------------------------------

Given a protonated ligand structure (``lig_prot.pdb``), a force-field XML file
(``lig.xml``), and an initial JSON library (``lig_init.json``), run:

.. code-block:: bash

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
