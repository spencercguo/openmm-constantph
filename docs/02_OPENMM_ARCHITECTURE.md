# 02 — OpenMM 8.7.0 Core Architecture

This document explains how `ConstantPHForce` is integrated into OpenMM 8.7.0's `openmmapi`, `serialization`, Python SWIG wrappers, and `Reference`, `CPU`, and `Common` GPU (`CUDA`, `OpenCL`, `HIP`, `Metal`) platforms.

---

## 1. Single MD Step Lifecycle and OpenMM Subsystem Interactions

Every standard OpenMM integrator (`VerletIntegrator`, `LangevinMiddleIntegrator`, `BrownianIntegrator`, `NoseHooverIntegrator`, `CustomIntegrator`, etc.) executes the following 4-stage loop per step:

```
Integrator::step(1)
  ├── 1. context->updateContextState()
  │      └─ Runs MonteCarloBarostat (proposes ΔV, calls getState(Energy), may accept/reject).
  ├── 2. context->calcForcesAndEnergy(includeForces=true, includeEnergy=false, groups)
  │      ├─ CalcForcesAndEnergyKernel::beginComputation()  ──► zeroes forces, energy, & φ_i buffers
  │      ├─ NonbondedForceImpl::calcForcesAndEnergy()      ──► computes LJ + Coulomb + PME + 1-4;
  │      │                                                     accumulates φ_i = ∂V_elec/∂q_i if CPH active
  │      ├─ ConstantPHForceImpl::calcForcesAndEnergy()     ──► reduces dV_elec/dλ_k, evaluates V^MM, V^pH, V^dwp
  │      │                                                     and returns (V^MM + V^pH + V^dwp) if in groups
  │      └─ CalcForcesAndEnergyKernel::finishComputation() ──► finalizes force/energy/φ_i reductions
  ├── 3. stepKernel.execute(*context, *this)
  │      └─ Advances Cartesian r(t) -> r(t+dt), v(t) -> v(t+dt)
  └── 4. context->postStepUpdate()
         └─ ConstantPHForceImpl::postStepUpdate()          ──► advances λ & v_λ (if !calibrationMode),
                                                               applies Gram constraints & bounds check,
                                                               scatters new q(λ) & s14*q_i*q_j to NonbondedForce,
                                                               calls context.systemChanged()
```

### Key Architectural Invariants
1. **Add-order independence (`nb_first = True` vs. `False`)**:
   - Whether `NonbondedForce` is added to `System` before or after `ConstantPHForce`, `NonbondedForce::execute()` populates the shared per-atom $\phi_i$ buffer (`ConstantPHContextData` on Reference/CPU, `ComputeContext` GPU buffer on Common), and `ConstantPHForce::execute()` reads $\phi_i$ **either** directly (if `NonbondedForce` ran earlier in the force loop) **or** lazily / after `NonbondedForce` finishes. More specifically, if `ConstantPHForce` precedes `NonbondedForce` in `forceImpls`, `ConstantPHForce::execute()` evaluates $V^{\text{MM}} + V^{\text{pH}} + V^{\text{dwp}}$ immediately and finishes the $\phi_i \to dV_{\text{elec}}/d\lambda$ reduction in `postStepUpdate()` / on query (`getDvdl*`) once `NonbondedForce` has completed!
2. **`MonteCarloBarostat` compatibility**:
   - `MonteCarloBarostatImpl::updateContextState()` evaluates `getState(State::Energy, false, groups)` before and after a trial box-volume scaling. Because `getState()` does **not** invoke `postStepUpdate()`, $\lambda$ coordinates and charges remain frozen during the trial MC move, while `NonbondedForce` recomputes PME reciprocal/plasma/direct energies at the scaled box vectors cleanly.
3. **`LocalEnergyMinimizer` compatibility**:
   - `ContextImpl::minimize()` calls `calcForcesAndEnergy()` without `postStepUpdate()`, so Cartesian geometry minimization runs at fixed $\lambda$ without advancing $\lambda$-dynamics.
4. **`getState()` and `forceGroups` isolation**:
   - `NonbondedForce` (direct + reciprocal) and `ConstantPHForce` can reside in separate `forceGroup`s (e.g., `nb` in group 0, `cph` in group 1).
   - Querying `context.getState(getEnergy=True, groups=1<<0)` returns pure physical potential energy $V_{\text{phys}}(\mathbf{r}, \mathbf{q}(\boldsymbol{\lambda}))$ (used in finite-difference tests of $\partial V_{\text{elec}}/\partial\lambda$), while querying `groups=-1` includes $V^{\text{MM}} + V^{\text{pH}} + V^{\text{dwp}}$.
   - Because `ConstantPHForceImpl::postStepUpdate()` calls `context.systemChanged()` whenever `!calibrationMode`, integrators with cached force/energy state (like `VerletIntegrator` or `LangevinMiddleIntegrator`) know the Hamiltonian state changed due to updated charges.

---

## 2. Core C++ API, Math Module, Serialization, and SWIG

### 2.1 `ConstantPHForce` (`openmmapi/include/openmm/ConstantPHForce.h`)
Public `Force` subclass storing:
- **Global settings**: `pH`, `temperature` (300.0 K), `lambdaMass` (5.0), `thermostatTau` (2.0 ps; $\le 0$ disables), `calibrationMode` (`false`), `useMultiStateConstraints` (`true`), `useChargeConstraints` (`true`), `randomNumberSeed` (0), `checkLambdaBounds` (`true`).
- **Chemical group types**: `addGroupType(name, numStates, state0Charges)` + `setGroupTypeStateParameters(typeIndex, stateIndex, charges, referencePka, dvdlCoefficients)`.
- **Titratable & buffer sites**: `addSite(typeIndex, particles, initialLambdas, barrier=5.0, chargeConstraintGroup=0, isBuffer=false, bufferMultiplier=1)` + `setSiteBarrier(siteIndex, barrier)`.
- **Dynamic 1-4 exceptions**: `addScaled14Exception(particle1, particle2, coulomb14Scale)`.
- **Live `Context` accessors/mutators**: `getLambdas`, `setLambdas`, `getLambdaVelocities`, `setLambdaVelocities`, `getDvdl`, `getDvdlComponents`, `getLambdaPotentialEnergies`, `getElectrostaticPotentials`, `updateParametersInContext`.
- **Static helper**: `ConstantPHForce::computeDwpParameters(barrier)`.

- `ConstantPHMath` (`openmmapi/include/openmm/internal/ConstantPHMath.h`, `src/ConstantPHMath.cpp`):
  - `ConstantPHCoordinateState` & `ConstantPHSystemState` structs (including precomputed `C`, `C0`, `A_inv`, `titratableAtoms`, `particleToTitratableIndex`, `scaled14Exceptions`, and `std::mt19937_64 rng`).
  - Exact implementations of `initLambdaDwp` (matching GROMACS single-precision `float` iterative solver), `dwpPotential`, `dwpDvdl`, `pHPotential`, `pHDvdl`, `calcPowerComponents`, `calcIntPowerComponents`, `eval1DPolynomial`, `eval1DIntPolynomial`, `evalMultisitePolynomial`, `evalMultisiteIntPolynomial` (and Euler's homogeneous ray line integral for conservative multisite $V^{\text{MM}}$ without double-counting cross-terms), `computeMultisiteMaxPolyDegree`, `initializeSystemState`, `computeAtomCharges`, `evaluateLambdaForcesAndEnergies`, and `stepLambdaDynamics`.

### 2.3 Serialization & SWIG Python Units
- `serialization/include/openmm/serialization/ConstantPHForceProxy.h` & `serialization/src/ConstantPHForceProxy.cpp`, registered in `SerializationProxyRegistration.cpp`: full XML roundtrip for all global settings, group types, state parameters, sites, and scaled 1-4 exceptions.
- `wrappers/python/src/swig_doxygen/swigInputBuilder.py` (line 675): fixed `NO_OUTPUT_ARGS` lookup to check the 3-tuple `(shortClassName, methName, pName)`. *(Note: if `OPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=ON` is enabled in the future, `'static std::vector<double> OpenMM::ConstantPHForce::computeDwpParameters'` must be added to `skipMethods` in `wrappers/generateWrappers.py`.)*
- `wrappers/python/src/swig_doxygen/swigInputConfig.py`:
  - Hides `CalcConstantPHForceKernel` from Python SWIG exposure.
  - Marks `context`-accepting methods (`getLambdas`, `setLambdas`, `getLambdaVelocities`, `setLambdaVelocities`, `getDvdl`, `getDvdlComponents`, `getLambdaPotentialEnergies`, `getElectrostaticPotentials`, `updateParametersInContext`).
  - Wraps OpenMM `unit` Quantities cleanly:
    - `temperature` $\leftrightarrow$ `unit.kelvin`
    - `lambdaMass` $\leftrightarrow$ `unit.kilojoule_per_mole * unit.picosecond**2`
    - `thermostatTau` $\leftrightarrow$ `unit.picosecond`
    - `charges` $\leftrightarrow$ `unit.elementary_charge`
    - `dvdlCoefficients`, `barrier`, `dvdl*`, `energy*` $\leftrightarrow$ `unit.kilojoule_per_mole`
    - `velocities` $\leftrightarrow$ `unit.picosecond**-1`
    - `electrostaticPotentials` $\leftrightarrow$ `unit.kilojoule_per_mole / unit.elementary_charge`

---

## 3. Platform Architecture

### 3.1 `CalcConstantPHForceKernel` (`olla/include/openmm/kernels.h`)
Defines the platform kernel interface (`"CalcConstantPHForce"`):
- `initialize(system, force)`
- `execute(context, includeForces, includeEnergy)`
- `postStepUpdate(context)`
- `copyParametersToContext(context, force)`
- Live query/set hooks: `getLambdas`, `setLambdas`, `getLambdaVelocities`, `setLambdaVelocities`, `getDvdl`, `getDvdlComponents`, `getLambdaPotentialEnergies`, `getElectrostaticPotentials`.

### 3.2 Reference Platform (`platforms/reference/`)
- `ReferencePlatform::PlatformData` hosts a shared `ConstantPHContextData` pointer (created/owned cleanly so `ReferenceCalcNonbondedForceKernel` and `ReferenceCalcConstantPHForceKernel` communicate without ABI fragility).
- `ReferenceCalcNonbondedForceKernel`:
  - Registers titratable 1-4 exception indices and exposes `updateNonbondedChargesAndExceptions(charges, scaled14Exceptions)`.
  - Accumulates per-atom $\phi_i$ in `ReferenceLJCoulombIxn` (direct-space Coulomb, exclusions, scaled 1-4, Ewald/PME self + neutralizing plasma) and `ReferencePME` (B-spline grid gather **for all atoms, including $q_i = 0$**).
- `ReferenceCalcConstantPHForceKernel` delegates math to `ConstantPHMath` in double precision.

### 3.3 CPU Platform (`platforms/cpu/`)
- **Zero-overhead templating**: `CpuNonbondedForceFvec<FVEC>` (`platforms/cpu/include/CpuNonbondedForceFvec.h`) adds a compile-time `bool COMPUTE_POTENTIALS` template parameter (or helper dispatch). Standard MD instantiates `COMPUTE_POTENTIALS = false` so SIMD loops remain bit-for-bit unencumbered.
- **PME via `plugins/cpupme/`**: OpenMM 8.7.0's `CpuCalcPmeReciprocalForceKernel` (`plugins/cpupme/src/CpuPmeKernels.h`) already supports `beginComputation(..., bool includeChargeDerivatives)` which evaluates $\sum \theta_x \theta_y \theta_z \Phi_{\text{grid}}$ for explicit atom indices (regardless of $q_i = 0$).
- Thread-local $\phi_i$ buffers are reduced across OpenMP/thread-pool workers in `finishComputation()`, and `CpuCalcNonbondedForceKernel` adds exclusions, scaled 1-4, self, and neutralizing plasma contributions.

### 3.4 Common GPU Platform (`platforms/common/` + `cuda`, `opencl`, `hip`, `metal`)
A single implementation in `platforms/common/` covers **CUDA**, **OpenCL**, **HIP**, and **Apple Silicon Metal**:

1. **Shared `ComputeContext` state**:
   - `ComputeContext` (`platforms/common/include/openmm/common/ComputeContext.h`) holds shared ConstantPH state (`hasConstantPH`, `electrostaticPotential` / `phiBuffer` in 64-bit fixed-point `mm_ulong`, `isTitratableAtom` / `isTitratable`, `updateNonbondedFromGpuTitratableChargesCallback`, `finalizeNonbondedPhiCallback`, `finalizeConstantPHPostPmeCallback`) so `CommonCalcNonbondedForceKernel` and `CommonCalcConstantPHForceKernel` share device memory directly.
   - `CommonCalcNonbondedForceKernel::commonInitialize` (`CommonCalcNonbondedForce.cpp:516`) disables `useCpuPme` whenever `hasConstantPH` is true so PME reciprocal $\phi_i$ gather always stays on-device in `pme.cc`.
2. **Direct-space Coulomb + $\phi_i$ (`coulombLennardJones.cc` + `nonbonded.{cu,cl,nonbonded_cpu.cl,hip,metal}`)**:
   - Guarded by `#ifdef COMPUTE_ELECTROSTATIC_POTENTIAL`: inside the fused LJ+Coulomb tile loop, accumulate $\phi_i \mathrel{+}= f_{\text{el}} q_j \frac{\operatorname{erfc}(\alpha r)}{r}$ (or RF / NoCutoff) into thread-local registers (`localPhi`) and flush atomically into `phiBuffer` once per tile.
3. **PME Reciprocal B-spline Gather (`pme.cc`)**:
   - `gridInterpolateForce` computes `yzValue` ($= \sum_{i_y, i_z} \theta_y \theta_z \Phi_{\text{grid}}$) alongside `yzDerivY`, `yzDerivZ`.
   - When `COMPUTE_ELECTROSTATIC_POTENTIAL` is active (and `!USE_LJPME`), `gridInterpolateForce` skips the `q == 0` guard when `isTitratable[atom] != 0` and reuses `dx * yzValue` from the same `pmeGrid` loads to accumulate $\phi_i^{\text{rec}} = f_{\text{el}} \sum_{i_x} \theta_x\, \text{yzValue}$.
   - **Metal `rewriteKernelArgs` constraint**: `gridInterpolateForce`'s parameter list (`pme.cc:263-267`) uses nested `#ifdef COMPUTE_ELECTROSTATIC_POTENTIAL` / `#ifndef USE_LJPME` rather than `#if defined(...)` because `MetalContext::rewriteKernelArgs` (`MetalContext.cpp:344-345`) matches `KERNEL void[\s\S]*?\(([\s\S]*?)\)` and truncates at `)`.
4. **PME Exclusions & Scaled 1-4 (`pmeExclusions.cc`, `nonbondedParameters.cc`, `ewald.cc`)**:
   - Accumulate $-f_{\text{el}} q_j \frac{\operatorname{erf}(\alpha r)}{r}$ for exclusions, $+f_{\text{el}} \frac{s_{14} q_j}{r}$ for scaled 1-4 pairs, plus self and neutralizing plasma contributions for titratable atoms.
5. **Zero-PCIe-sync GPU $\lambda$-dynamics (`CommonCalcConstantPHForceKernel` + `platforms/common/src/kernels/constantPH.cc`)**:
   - **Portable double-float math (`cph_df`)**: `constantPH.cc` uses native `double` only when `USE_DOUBLE_PRECISION` is defined and portable double-float (`float2` `cph_df`) otherwise—with **zero raw `double`**—because Apple Silicon Metal does not support `double` in shaders.
   - During production MD (`postStepUpdate`), GPU kernels:
     1. Reduce $\phi_i \cdot \Delta q_i$ over titratable/buffer atoms (handling OpenMM's spatial atom reordering via `atomIndexDevice`).
     2. Evaluate $V^{\text{MM}}$ (using Euler's homogeneous ray integral for multisite residues), $V^{\text{pH}}$, $V^{\text{dwp}}$ and their derivatives.
     3. Step $\lambda, v_\lambda$, apply collective Bussi thermostat + precomputed Gram-inverse constraint projection, and check bounds.
     4. Scatter updated charges $q_a(\boldsymbol{\lambda})$ and updated $s_{14} q_i q_j$ directly on-device into `NonbondedForce` buffers — **zero host–device transfer per MD step!**

---

## 4. Dynamic 1-4 Scaled Exceptions: Preventing Dummy-H Pruning

In OpenMM's `NonbondedForce` initialization (`ReferenceKernels.cpp:905`, `CommonCalcNonbondedForce.cpp:247`, `CpuNonbondedForce`), any exception with `chargeProd == 0.0 && epsilon == 0.0 && no exceptionParameterOffsets` is **pruned** from the active 1-4 exception list (and kept only as an exclusion).

**The problem for Constant-pH MD**:
A titratable dummy hydrogen (e.g., `HD1`/`HD2` on protonated `ASP`/`GLU` when $\lambda = 1$ deprotonated, or `HE2` on `HSD`) has $q_H = 0.0$ and $\epsilon_H = 0.0$ in its deprotonated state! If the simulation starts at $\lambda = 1$, `chargeProd = s14 * 0 * q_j = 0.0` and `epsilon14 = 0.0`, causing `NonbondedForce` to prune the 1-4 exception permanently at `Context` creation — so when $\lambda$ later moves toward $0$ ($q_H \ne 0$), the 1-4 Coulomb interaction would stay missing!

**The OpenMM core solution**:
1. Register every 1-4 pair involving at least one titratable atom via `ConstantPHForce::addScaled14Exception(p1, p2, s14)`.
2. During `NonbondedForce` kernel initialization on **all platforms** (Reference, CPU, Common GPU), check if a `ConstantPHForce` exists in the `System` and build the set of registered `(min(p1,p2), max(p1,p2))` 1-4 pairs.
3. Retain any `NonbondedForce` exception matching a registered `ConstantPHForce` scaled 1-4 pair in the active `exceptions` list **even when initial `chargeProd == 0.0` and `epsilon == 0.0`**.
4. Whenever $\lambda$ updates (`setLambdas`, `postStepUpdate`), update `exception.chargeProd = s14 * q[p1] * q[p2]` in `NonbondedForce` on-device / in-kernel.
