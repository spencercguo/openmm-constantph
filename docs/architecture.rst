OpenMM Core Architecture
========================

This document describes how ``ConstantPHForce`` integrates into the OpenMM fork
(`spencercguo/openmm <https://github.com/spencercguo/openmm/tree/cphmd-aho2022>`__,
branch ``cphmd-aho2022``) across ``openmmapi``, XML serialization, Python SWIG
wrappers, and the ``Reference``, ``CPU``, and ``Common`` GPU platforms.

Single-step lifecycle and subsystem interactions
------------------------------------------------

Standard OpenMM integrators (``VerletIntegrator``, ``LangevinMiddleIntegrator``,
``LangevinIntegrator``, ``BrownianIntegrator``, ``NoseHooverIntegrator``,
``CustomIntegrator``, and ``MTSIntegrator``) execute four stages per molecular
dynamics step:

.. code-block:: text

   Integrator::step(1)
     1. context->updateContextState()
        - Runs MonteCarloBarostat trial volume moves at fixed lambda.
     2. context->calcForcesAndEnergy(includeForces, includeEnergy, groups)
        - beginComputation(): zeroes forces, energy, and per-atom phi_i buffers.
        - NonbondedForceImpl: computes Lennard-Jones, Coulomb, PME, and 1-4
          forces; accumulates phi_i = dV_elec/dq_i for titratable atoms.
        - ConstantPHForceImpl: reduces dV_elec/dlambda_k and evaluates
          V^MM, V^pH, and V^dwp.
        - finishComputation(): finalizes reductions.
     3. stepKernel.execute(*context, *this)
        - Advances Cartesian positions and velocities.
     4. context->postStepUpdate()
        - ConstantPHForceImpl: advances lambda and v_lambda (unless
          calibrationMode is true), applies Gram constraints and bounds checks,
          scatters updated charges and 1-4 exceptions into NonbondedForce, and
          calls context.systemChanged().

Key architectural invariants
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Force add-order independence:** ``ConstantPHForce`` and ``NonbondedForce``
  can be added to a ``System`` in either order. If ``ConstantPHForce`` precedes
  ``NonbondedForce``, ``ConstantPHForce`` evaluates :math:`V^{\mathrm{MM}} + V^{\mathrm{pH}} + V^{\mathrm{dwp}}`
  during ``execute()`` and defers the :math:`\phi_i \to \partial V_{\mathrm{elec}} / \partial \lambda`
  reduction until ``NonbondedForce`` completes.
- **Barostat compatibility:** ``MonteCarloBarostat`` calls ``getState(Energy)``
  for trial box moves without triggering ``postStepUpdate()``, keeping
  :math:`\lambda` coordinates fixed during volume trials while recomputing
  scaled PME energies.
- **Energy minimization compatibility:** ``LocalEnergyMinimizer`` calls
  ``calcForcesAndEnergy()`` without ``postStepUpdate()``, minimizing Cartesian
  coordinates at fixed :math:`\lambda`.
- **Force-group isolation:** ``NonbondedForce`` and ``ConstantPHForce`` can live
  in separate force groups. Querying only the ``NonbondedForce`` group returns
  pure physical potential energy :math:`V_{\mathrm{phys}}(\mathbf{r}, \mathbf{q}(\boldsymbol{\lambda}))`;
  querying all groups includes :math:`V^{\mathrm{MM}} + V^{\mathrm{pH}} + V^{\mathrm{dwp}}`.

Platform implementations
------------------------

Reference platform
~~~~~~~~~~~~~~~~~~

``ReferencePlatform::PlatformData`` owns a shared ``ConstantPHContextData``
structure used by both ``ReferenceCalcNonbondedForceKernel`` and
``ReferenceCalcConstantPHForceKernel``. ``ReferenceLJCoulombIxn`` accumulates
direct-space, exclusion, scaled 1--4, self, and neutralizing plasma potentials,
while ``ReferencePME`` gathers reciprocal B-spline potentials for all titratable
atoms (including those with :math:`q_i = 0`). All math executes in double
precision via ``ConstantPHMath``.

CPU platform
~~~~~~~~~~~~

``CpuNonbondedForceFvec<FVEC>`` uses a compile-time ``COMPUTE_POTENTIALS``
template parameter so standard fixed-charge simulations incur zero overhead.
Reciprocal PME potentials reuse ``CpuCalcPmeReciprocalForceKernel`` charge
derivatives (``includeChargeDerivatives = true``). Thread-local potential
buffers are reduced in ``finishComputation()``, and ``CpuCalcNonbondedForceKernel``
adds exclusions, scaled 1--4, self, and plasma terms.

Common GPU platform (CUDA, OpenCL, Metal, and HIP)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A unified implementation in ``platforms/common/`` serves ``CUDA``, ``OpenCL``,
Apple Silicon ``Metal``, and ``HIP``:

1. **Zero modification to ``computeNonbonded``:** OpenMM's main nonbonded kernel
   is untouched, keeping overhead at zero when ``ConstantPHForce`` is absent.
2. **Decoupled direct-space, 1--4, self, and plasma potential kernel:**
   ``computeConstantPHDirectAndSelfPhi`` computes :math:`\phi_i` only for
   titratable atoms, culling 32-atom blocks with ``NonbondedUtilities`` bounding
   boxes and traversing per-titratable-atom compressed sparse row (CSR)
   exclusion and 1--4 tables updated automatically on atom reordering. On CUDA,
   one warp (32 lanes) processes each titratable atom with zero shared memory
   and zero block barriers.
3. **On-device PME reciprocal gather:** When ``ConstantPHForce`` is active,
   ``CommonCalcNonbondedForceKernel`` disables ``useCpuPme`` so PME stays on the
   GPU. ``gridInterpolateForce`` in ``pme.cc`` reuses its B-spline grid loads
   to accumulate :math:`\phi_i^{\mathrm{rec}}` for all titratable atoms,
   including :math:`q_i = 0`.
4. **Fused :math:`\lambda`-dynamics with zero per-step host--device transfers:**
   Each step launches four fused GPU kernels:

   - ``computeConstantPHDirectAndSelfPhi`` (direct-space, 1--4, self, and plasma
     :math:`\phi_i`),
   - ``finalizeConstantPHPostPme`` (:math:`\phi_i \to \partial V_{\mathrm{elec}}/\partial \lambda`
     reduction and :math:`V^{\mathrm{MM}}`, :math:`V^{\mathrm{pH}}`,
     :math:`V^{\mathrm{dwp}}` evaluation),
   - ``integrateAndConstrainLambda`` (leap-frog update, collective Bussi
     thermostat, Gram-inverse constraint projection, bounds check, and charge
     computation), and
   - ``scatterAndUpdateTitratableParameters`` (single-block update of atomic
     charges, total system charge, scaled 1--4 ``chargeProd``, and titratable
     exclusions).

5. **Portable extended precision (``cph_df``):** In ``constantPH.cc``, platforms
   with native double precision (``CUDA``, ``HIP``, and ``cl_khr_fp64`` OpenCL
   devices) execute :math:`\lambda`-space arithmetic in IEEE-754 ``double``.
   Apple Silicon ``Metal`` and single-precision ``OpenCL`` devices use pure
   ``float2`` double-float Dekker/Knuth arithmetic with zero raw ``double``
   shader types.

Dynamic 1--4 exception preservation
-----------------------------------

During ``NonbondedForce`` initialization, OpenMM normally prunes exceptions
whose initial ``chargeProd`` and ``epsilon`` are both zero, retaining them only
as exclusions. For titratable dummy hydrogens whose deprotonated charge and
Lennard-Jones :math:`\epsilon` are zero, pruning would permanently drop their
1--4 Coulomb interactions whenever :math:`\lambda` moves away from the
deprotonated state.

To prevent this across all platforms, ``NonbondedForce`` checks for a
``ConstantPHForce`` during initialization and retains every exception matching a
pair registered via ``ConstantPHForce::addScaled14Exception()``, even when
initial ``chargeProd == 0`` and ``epsilon == 0``. Whenever :math:`\lambda`
changes, ``chargeProd`` is updated in place to :math:`s_{14}\,q_i(\boldsymbol{\lambda})\,q_j(\boldsymbol{\lambda})`.

Serialization and Python bindings
---------------------------------

- **XML serialization:** ``ConstantPHForceProxy`` serializes and deserializes
  all global parameters, group types, state parameters, sites, and scaled 1--4
  exceptions through ``openmm.XmlSerializer``.
- **Python SWIG units:** ``swigInputConfig.py`` maps C++ arguments and return
  values to ``openmm.unit.Quantity`` objects (``kelvin``,
  ``kilojoule_per_mole``, ``picosecond``, ``elementary_charge``, and derived
  units).

Measured scaling summary
------------------------

Wall-clock throughput measured with ``scripts/benchmark_scaling.py`` on explicit
TIP3P PME water boxes (fixed total atom count, 20 or 120 collective ``BUF``
particles) confirms :math:`O(1)` scaling across 1 to 100 titratable sites
(raw JSON reports are stored in ``benchmarks/``):

.. list-table::
   :header-rows: 1
   :widths: 18 22 12 12 12 12 12

   * - Platform
     - System size
     - Fixed (ns/day)
     - 1 site
     - 10 sites
     - 50 sites
     - 100 sites
   * - NVIDIA CUDA
     - 9,820 atoms (3,000 waters)
     - 776.0
     - 692.6 (+12.0%)
     - 682.3 (+13.7%)
     - 681.5 (+13.9%)
     - 628.0 (+23.6%)
   * - NVIDIA CUDA
     - 18,820 atoms (6,000 waters)
     - 634.3
     - 574.6 (+10.4%)
     - 565.0 (+12.3%)
     - 552.1 (+14.9%)
     - 520.0 (+22.0%)
   * - Apple Metal
     - 9,720 atoms (3,000 waters)
     - 154.2
     - 135.8 (+13.6%)
     - 136.2 (+13.2%)
     - 123.5 (+24.9%)
     - 123.2 (+25.2%)
   * - Apple CPU
     - 3,720 atoms (1,000 waters)
     - 59.6
     - 55.2 (+8.1%)
     - 56.6 (+5.4%)
     - 55.0 (+8.5%)
     - 52.3 (+14.1%)
