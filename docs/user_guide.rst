User Guide
==========

This guide explains how to prepare a molecular system for constant-pH molecular
dynamics (CpHMD), run simulations with the high-level ``omm_cph`` workflow or
the low-level ``openmm.ConstantPHForce`` API, perform pH replica-exchange
molecular dynamics (pH-REMD), and analyze titration curves.

Overview of the Python workflow
-------------------------------

The ``omm_cph`` package automates the four stages of a constant-pH study:

1. **System preparation** (:class:`~omm_cph.builder.ConstantPHBuilder`):
   Registers titratable residues from a
   :class:`~omm_cph.parameters.ParameterLibrary`, inserts or repurposes
   charge-neutralizing proton buffer particles (``BUF``), lowers carboxyl
   ``C-O-H`` torsion barriers for fast ``syn``/``anti`` sampling, discovers
   1--4 scaled exceptions (including zero-charge dummy hydrogens), and
   synchronizes exclusions across any ``CustomNonbondedForce`` instances.
2. **Simulation execution** (:class:`~omm_cph.simulation.ConstantPHSimulation`
   and :class:`~omm_cph.simulation.LambdaReporter`): Wraps
   ``openmm.app.Simulation`` with frozen-:math:`\lambda` energy minimization and
   equilibration, CSV/NPZ trajectory reporting, combined Cartesian and
   :math:`\lambda` ZIP checkpoints, and automated pH sweeps.
3. **Enhanced sampling** (:class:`~omm_cph.remd.PHReplicaExchange`): Runs exact
   Metropolis pH replica exchange across multiple target pH values.
4. **Analysis** (:mod:`omm_cph.analysis`): Computes protonation fractions,
   transition counts, block-averaged standard errors, multisite tautomer
   populations, and Henderson--Hasselbalch or Hill :math:`\mathrm{p}K_a` fits.

Prepare and simulate a solvated system
--------------------------------------

Input structures must contain all protonated titratable hydrogens (such as
``HD2`` on ``ASP``, ``HE2`` on ``GLU``, ``HD1`` and ``HE2`` on ``HIS``, ``HZ3``
on ``LYS``, ``HH`` on ``TYR``, and ``HG1`` or ``HG`` on ``CYS``).

The following example loads a solvated CHARMM36m system, registers titratable
residues, inserts collective ``BUF`` particles, equilibrates with frozen
:math:`\lambda` coordinates, and runs production CpHMD:

.. code-block:: python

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
   nb_force = next(
       f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)
   )

   # 2. Configure ConstantPHBuilder and register titratable residues.
   builder = ConstantPHBuilder(
       library=calibrated_charmm36m_library(),
       pH=5.0,
       temperature=300.0,
       lambda_mass=5.0,
       thermostat_tau=2.0,
       use_charge_constraints=True,
       use_multisite_constraints=True,
       random_seed=2025,
   )
   for residue in modeller.topology.residues():
       if residue.name in ("ASP", "ASPP", "ASH", "GLU", "GLUP", "GLUH", "HIS", "HSP"):
           builder.register_site_from_residue(modeller.topology, residue)

   # 3. Add charge-neutralizing BUF particles and lower carboxyl C-O-H barriers.
   n_buf = builder.recommended_buffer_count(nonbonded_force=nb_force)
   builder.add_buffer_particles(
       modeller,
       modeller.positions,
       system,
       nb_force,
       n_buffers=n_buf,
       min_solute_distance_nm=0.6,
       use_buslaev_water_lj=True,
   )
   builder.lower_carboxyl_dihedral_barriers(
       system, modeller.topology, target_barrier_kj=4.0
   )

   # 4. Build ConstantPHForce and synchronize CustomNonbondedForce exclusions.
   cph_force, site_metadata = builder.build_constant_ph_force(
       system, modeller.topology, nb_force
   )

   # 5. Minimize with frozen lambdas, equilibrate, and run production dynamics.
   integrator = openmm.LangevinMiddleIntegrator(
       300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond
   )
   integrator.setRandomNumberSeed(2025)
   cph_sim = ConstantPHSimulation(
       modeller.topology,
       system,
       integrator,
       cph_force,
       platform=openmm.Platform.getPlatformByName("CUDA"),
       positions=modeller.positions,
       multisite_ph_tracking_states=builder.ph_tracking_states,
   )
   cph_sim.minimize(tolerance=10.0, maxIterations=500)
   cph_sim.equilibrate(steps=5000, freeze_lambda=True, temperature=300.0)

   reporter = LambdaReporter(
       "lambda_traj.npz",
       reportInterval=100,
       cph_force=cph_force,
       report_dvdl=True,
       report_energies=True,
   )
   cph_sim.reporters.append(reporter)
   cph_sim.run_production(steps=50000)
   reporter.close()

   # Save and restore a combined Cartesian + lambda checkpoint.
   cph_sim.save_checkpoint("cph_checkpoint.zip")
   cph_sim.load_checkpoint("cph_checkpoint.zip")

   # 6. Compute deprotonated fraction for the first coordinate.
   data = np.load("lambda_traj.npz")
   result = compute_protonation_fraction(data["lambdas"][:, 0])
   print(f"Deprotonated fraction: {result.deprot_fraction:.3f} +/- {result.deprot_stderr:.3f}")

Run a pH titration series and fit :math:`\mathrm{p}K_a`
-------------------------------------------------------

Use :meth:`~omm_cph.simulation.ConstantPHSimulation.run_ph_series` to sweep
across target pH values. Calling :meth:`~omm_cph.simulation.ConstantPHSimulation.set_pH`
updates both the simulation pH and any multisite reference states that track pH.

.. code-block:: python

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

   deprot_fracs = []
   stderrs = []
   for ph in ph_values:
       stats = compute_protonation_fraction(
           series[ph][:, 0], low_cutoff=0.2, high_cutoff=0.8, n_blocks=5
       )
       deprot_fracs.append(stats.deprot_fraction)
       stderrs.append(stats.deprot_stderr)

   fit = fit_titration_curve(ph_values, deprot_fracs, stderrs=stderrs, fix_hill_n=False)
   print(
       f"pKa = {fit.pka:.2f} +/- {fit.pka_stderr:.2f}, "
       f"Hill n = {fit.hill_n:.2f} +/- {fit.hill_n_stderr:.2f}, "
       f"R^2 = {fit.r_squared:.4f}"
   )

Physical state populations follow symmetric cutoffs:

- **Protonated state:** :math:`\lambda < 0.2`
- **Deprotonated state:** :math:`\lambda > 0.8`
- **Transition region:** :math:`0.2 \le \lambda \le 0.8` (excluded from state
  counts)

For :math:`K`-state multisite residues (such as three-state ``HIS``),
:func:`~omm_cph.analysis.compute_multisite_populations` assigns state :math:`k`
whenever :math:`\lambda_k > 0.8` and all :math:`\lambda_{m \ne k} < 0.2`.

Diagnostic checks for converged trajectories
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Buffer range:** Confirm that :math:`\lambda_{\mathrm{buf}}` remains within
  :math:`(0.1, 0.9)`. If it approaches ``0`` or ``1``, increase the number of
  ``BUF`` particles.
- **Transition count:** Inspect ``stats.n_transitions`` near :math:`\mathrm{p}K_a`
  to verify reversible sampling between protonated and deprotonated basins.
- **Charge neutrality:** When ``use_charge_constraints=True``, total system
  charge remains zero at every step.

Run pH replica-exchange molecular dynamics (pH-REMD)
----------------------------------------------------

For proteins with coupled titratable residues or slow conformational
rearrangements, :class:`~omm_cph.remd.PHReplicaExchange` exchanges target pH
values between replicas using the exact Metropolis criterion on
:math:`V^{\mathrm{pH}}(\boldsymbol{\lambda})`:

.. code-block:: python

   from omm_cph import PHReplicaExchange

   # Construct one ConstantPHSimulation replica per target pH value.
   ph_ladder = [2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
   remd = PHReplicaExchange(
       replicas=replicas,
       pH_values=ph_ladder,
       temperature=300.0,
       seed=2025,
   )
   remd_result = remd.run(n_cycles=2000, steps_per_cycle=500)
   print("Replica exchange acceptance rates:", remd_result.acceptance_rates)

Use the low-level ``openmm.ConstantPHForce`` API
------------------------------------------------

Use ``openmm.ConstantPHForce`` directly when you want manual control over group
types, atom indices, initial :math:`\lambda` coordinates, scaled 1--4
exceptions, and ``Context`` queries.

.. code-block:: python

   import openmm
   import openmm.unit as unit

   system = openmm.System()
   for _ in range(8):
       system.addParticle(12.011)

   nb = openmm.NonbondedForce()
   nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
   init_charges = [0.6, -0.3, -0.3, 0.5, 0.5, 0.0, -0.5, -0.5]
   for q in init_charges:
       nb.addParticle(q, 0.34, 0.30)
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

   # Two-state group type
   g_two = cph.addGroupType("TWO_STATE", 1, [0.6, -0.3, -0.3])
   cph.setGroupTypeStateParameters(
       g_two, 0, [0.4, -0.7, -0.7], 3.65, [-30.711, 557.15, -150.29, 178.81]
   )

   # Three-state multisite group type
   g_three = cph.addGroupType("THREE_STATE", 3, [0.0, 0.0, 0.0])
   cph.setGroupTypeStateParameters(g_three, 0, [0.5, 0.5, 0.0], 4.5, [0.0])
   cph.setGroupTypeStateParameters(g_three, 1, [0.3, -0.3, 0.0], 6.92, [0.0])
   cph.setGroupTypeStateParameters(g_three, 2, [-0.3, 0.3, 0.0], 6.53, [0.0])

   # Collective charge-neutralizing buffer group type
   g_buf = cph.addGroupType("BUF", 1, [-0.5])
   cph.setGroupTypeStateParameters(g_buf, 0, [0.5], 4.5, [0.0])

   cph.addSite(g_two, [0, 1, 2], [0.0], barrier=5.0, chargeConstraintGroup=0)
   cph.addSite(g_three, [3, 4, 5], [1.0, 0.0, 0.0], barrier=2.5, chargeConstraintGroup=0)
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

Built-in parameter libraries and limitations
--------------------------------------------

- :func:`~omm_cph.parameters.calibrated_charmm36m_library`: Calibrated
  CHARMM36m + TIP3P parameters for ``BUF``, ``ASP``, ``GLU``, three-state
  ``HIS``, ``LYS``, ``TYR``, and ``CYS`` (calibrated with 1.2 nm cutoff and
  1.0 nm Lennard-Jones switching).
- :func:`~omm_cph.parameters.calibrated_amber14sb_library`: Calibrated Amber
  ff14SB + TIP3P parameters for ``BUF`` and all six standard titratable
  residues (``coulomb14_scale = 1/1.2``).
- :func:`~omm_cph.parameters.default_charmm36m_library` and
  :func:`~omm_cph.parameters.default_amber14sb_library`: Uncalibrated charge
  templates (``calibrated=False``) for custom calibration workflows.
- **Force-field water models:** In OpenMM, ``charmm36/water.xml`` stores water
  Lennard-Jones interactions in a ``CustomNonbondedForce``, whereas
  ``amber14/tip3p.xml`` stores them directly in ``NonbondedForce``.
  :meth:`~omm_cph.builder.ConstantPHBuilder.build_constant_ph_force` handles
  both layouts automatically.
- **Non-electrostatic terms:** Lennard-Jones and bonded parameters are not
  :math:`\lambda`-interpolated, matching Aho et al. (2022).
