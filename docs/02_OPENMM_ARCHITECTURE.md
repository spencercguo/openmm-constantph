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
- `wrappers/python/src/swig_doxygen/swigInputBuilder.py` (line 675): fixed `NO_OUTPUT_ARGS` lookup to check the 3-tuple `(shortClassName, methName, pName)`. `OPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=ON` is supported (`49d5f01`): `'static std::vector<double> OpenMM::ConstantPHForce::computeDwpParameters'` is registered in `skipMethods` in `wrappers/generateWrappers.py`.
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
   - `CommonCalcNonbondedForceKernel::commonInitialize` disables `useCpuPme` whenever `hasConstantPH` is true so PME reciprocal $\phi_i$ gather always stays on-device in `pme.cc`; `execute()` also guards `if (useCpuPme && pmeio != NULL)` (following `upstream/master` `#5617` merged in `fa13852`).
2. **Decoupled Direct-Space, Scaled 1-4, Self & Plasma $\phi_i$ (`nonbondedParameters.cc`)**:
   - Upstream `computeNonbonded` (`coulombLennardJones.cc`, `*NonbondedUtilities.cpp`, and `nonbonded.{cu,cl,nonbonded_cpu.cl,hip,metal}`) is **unmodified** (`0.0 µs` overhead on the main nonbonded kernel).
   - Instead, standalone `computeConstantPHDirectAndSelfPhi` computes titratable-only direct-space pairs (culling 32-atom blocks via `NonbondedUtilities::getBlockCenters()` / `getBlockBoundingBoxes()` when `CPH_USE_BLOCK_BOUNDS` is enabled, plus per-titratable-atom CSR exclusions with O(1) block-range skip and CSR scaled 1-4 tables updated on atom reorder by `ConstantPHReorderListener`), fusing self and neutralizing plasma contributions into one `ATOMIC_ADD(&phiBuffer[atom1], ...)`.
   - On `CUDA` (`CPH_USE_CUDA_WARP_PHI`, Opt 4 `0950088`), the kernel assigns 1 warp (32 lanes) per titratable atom with **zero shared memory** and **zero `SYNC_THREADS`**, adaptive block size (`32`/`64`/`128`/`256`), `__ballot_sync`/`__ffs` block culling, inner-loop `real phiAcc` accumulation, and `ONE_4PI_EPS0` factored out until lane `0`. On `OpenCL`, `Metal`, and `HIP`, it uses a portable 64-thread workgroup with `LOCAL real tempPhi` and factored `ONE_4PI_EPS0`.
3. **PME Reciprocal B-spline Gather (`pme.cc`)**:
   - `gridInterpolateForce` computes `yzValue` ($= \sum_{i_y, i_z} \theta_y \theta_z \Phi_{\text{grid}}$) alongside `yzDerivY`, `yzDerivZ`.
   - When `COMPUTE_ELECTROSTATIC_POTENTIAL` is active (and `!USE_LJPME`), `gridInterpolateForce` skips the `q == 0` guard when `isTitratable[atom] != 0` and reuses `dx * yzValue` from the same `pmeGrid` loads to accumulate $\phi_i^{\text{rec}} = f_{\text{el}} \sum_{i_x} \theta_x\, \text{yzValue}$.
   - **Metal `rewriteKernelArgs` constraint**: `gridInterpolateForce`'s parameter list (`pme.cc:263-267`) uses nested `#ifdef COMPUTE_ELECTROSTATIC_POTENTIAL` / `#ifndef USE_LJPME` rather than `#if defined(...)` because `MetalContext::rewriteKernelArgs` (`MetalContext.cpp:344-345`) matches `KERNEL void[\s\S]*?\(([\s\S]*?)\)` and truncates at `)`.
4. **PME Exclusions, Ewald Reciprocal, & Fused Nonbonded Parameter Scatter (`pmeExclusions.cc`, `ewald.cc`, `nonbondedParameters.cc`)**:
   - `pmeExclusions.cc` subtracts $-f_{\text{el}} q_j \frac{\operatorname{erf}(\alpha r)}{r}$ for excluded pairs on titratable atoms, and `ewald.cc` gathers Ewald reciprocal $\phi_i$ when `Ewald` is selected.
   - `nonbondedParameters.cc` hosts `computeConstantPHDirectAndSelfPhi`, fused single-block `scatterAndUpdateTitratableParameters` (charge scatter + total-charge sum via 1-barrier CUDA warp-shuffle + dynamic 1-4 exception and exclusion updates), and `addConstantPHEwaldEnergy`.
5. **Fused Zero-PCIe-Sync GPU $\lambda$-Dynamics (`CommonCalcConstantPHForceKernel` + `platforms/common/src/kernels/constantPH.cc`)**:
   - **Dual-mode `cph_df` precision**: `constantPH.cc` uses native `typedef double cph_df` when `USE_DOUBLE_PRECISION` or `CPH_USE_NATIVE_DOUBLE` (`cc.getSupportsDoublePrecision()` — `CUDA`, `HIP`, and `cl_khr_fp64`-capable `OpenCL`, immune to CUDA `--use_fast_math` and eliminating the 11-inst/op `float2 <-> double` emulation bottleneck), and portable pure-`float2` Dekker/Knuth arithmetic (**zero raw `double`**) otherwise for Apple Silicon `Metal` and fp32-only `OpenCL`.
   - **4 fused GPU kernel launches/step** (down from 15):
     1. `computeConstantPHDirectAndSelfPhi` (`nonbondedParameters.cc`): direct-space + scaled 1-4 + self + plasma $\phi_i$.
     2. `finalizeConstantPHPostPme` (`constantPH.cc`): cooperative block-parallel `phi -> dvdlElec` reduction for large/buffer coordinates (`> 16` atoms), 1D/multisite $V^{\text{MM}}$ (precomputed `poly1DEnergyCoeffsDev` zero-division Horner evaluation for 1D; Euler's homogeneous ray integral for multisite), $V^{\text{pH}}$, $V^{\text{dwp}}$ (far-tail `df_exp`/`df_erfc` guards + precomputed `1/s^2`/`1/a^2`), and combined 1-barrier CUDA warp-shuffle energy reduction.
     3. `integrateAndConstrainLambda` (`constantPH.cc`): zero-division leap-frog (`invLambdaMass`, `coordInvBufferMultDev`), collective Bussi thermostat, cooperative `computeConstraintDiff` (`numConstraints <= 8`) with Gram-inverse projection, bounds check, and titratable charge calculation (`workGroupSize = min(128, maxBlock)`, 1-barrier CUDA warp-shuffle `df_reduce_block` with explicit `localId` for Metal compatibility).
     4. `scatterAndUpdateTitratableParameters` (`nonbondedParameters.cc`): single-block GPU scatter of updated $q_a(\boldsymbol{\lambda})$, `totalChargeBuffer[0]`, scaled 1-4 `chargeProd`, and titratable exclusions — **zero host–device transfer per MD step!**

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
