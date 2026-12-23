OpenMM Constant pH
==================

**OpenMM Constant pH** (``openmm_constantph``, Python package ``omm_cph``)
implements scalable continuous constant-pH molecular dynamics (CpHMD) using
extended-Lagrangian :math:`\lambda`-dynamics. The implementation pairs a native
``ConstantPHForce`` in an experimental OpenMM fork
(`spencercguo/openmm <https://github.com/spencercguo/openmm/tree/cphmd-aho2022>`__,
branch ``cphmd-aho2022``) with a Python workflow package for system setup,
parameter calibration, production simulation, pH replica-exchange molecular
dynamics (pH-REMD), and :math:`\mathrm{p}K_a` analysis.

The method follows the continuous constant-pH formalism of Aho et al.
(*J. Chem. Theory Comput.* 2022), Buslaev et al. (*J. Chem. Theory Comput.*
2022), and Jansen et al. (*J. Chem. Inf. Model.* 2024). By computing
electrostatic potentials only for titratable atoms, reusing particle mesh Ewald
(PME) B-spline grid interpolation, and fusing :math:`\lambda`-dynamics on the
GPU without per-step host-to-device synchronization, the runtime cost scales as
:math:`O(1)` with the number of titratable sites and adds zero overhead to
standard fixed-charge simulations.

Key capabilities
----------------

- **Cross-platform execution:** Supports the ``Reference``, ``CPU`` (including
  ``cpupme``), ``OpenCL``, Apple Silicon ``Metal``, and NVIDIA ``CUDA``
  platforms. ``HIP`` kernels are implemented symmetrically for AMD GPUs.
- **Electrostatics:** Supports PME, reaction-field cutoffs
  (``CutoffPeriodic`` and ``CutoffNonPeriodic``), ``NoCutoff``, dynamic 1--4
  scaled Coulomb exceptions (including zero-charge dummy hydrogens), and the
  neutralizing plasma derivative.
- **Titration models:** Supports single-site two-state residues, multisite
  coupled residues with simplex constraints (such as three-state histidine),
  collective charge-neutralizing buffer particles (``BUF``), fixed-:math:`\lambda`
  calibration mode, live pH switching, exact Metropolis pH-REMD, and XML
  serialization.
- **Built-in parameter libraries:** Includes calibrated CHARMM36m + TIP3P and
  Amber ff14SB + TIP3P parameter libraries for ``BUF``, ``ASP``, ``GLU``,
  three-state ``HIS``, ``LYS``, ``TYR``, and ``CYS``, plus a force-field-agnostic
  calibration workflow for new residues and small-molecule ligands.

.. toctree::
   :maxdepth: 2
   :caption: Guides

   installation
   user_guide
   parameterization
   theory
   architecture

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/python
   api/cpp
