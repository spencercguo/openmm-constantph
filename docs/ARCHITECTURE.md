# OpenMM Scalable Constant pH (Aho et al., JCTC 2022) — Architecture Specification

## 1. Overview & Design Goals
Implement Aho et al.'s (JCTC 2022) scalable $\lambda$-dynamics constant-pH MD natively inside **OpenMM 8.7.0** with:
1. **Exact mathematical fidelity** to `reference/gromacs-constantph` (`constant_ph.cpp`, `nbnxm`, `pme`, `pairs.cpp`), while fixing the GROMACS CUDA $q_i = 0$ PME gather bug and including OpenMM's exact neutralizing plasma derivative so analytical $\partial V/\partial \lambda$ matches numerical finite differences to machine precision.
2. **$O(1)$ scaling in titratable site count**: on GPU, direct-space $\phi_i$ runs in a decoupled titratable-only kernel (`computeConstantPHDirectAndSelfPhi`, leaving upstream `computeNonbonded` unmodified with `0.0 µs` overhead) while PME B-spline gather reuses grid loads in `pme.cc`; $\lambda$-dynamics executes in 4 fused ConstantPH GPU kernel launches/step with zero per-step host–device sync.
3. **Zero overhead for standard OpenMM simulations**: all $\phi_i$ accumulation is compile-time/template guarded when no `ConstantPHForce` is present in the `System`.
4. **Compatibility with all standard OpenMM integrators and barostats**: works natively with `LangevinMiddleIntegrator`, `VerletIntegrator`, `LangevinIntegrator`, `NoseHooverIntegrator`, `BrownianIntegrator`, `CustomIntegrator`, `MonteCarloBarostat`, and `LocalEnergyMinimizer`.
5. **Cross-platform support**: `Reference`, `CPU` (with `cpupme`), and `Common` GPU (`OpenCL`, `Metal`, `CUDA`, `HIP`).

---

## 2. Public C++ API (`openmmapi/include/openmm/ConstantPHForce.h`)

```cpp
class OPENMM_EXPORT ConstantPHForce : public Force {
public:
    ConstantPHForce();

    // Global simulation parameters
    double getPH() const;
    void setPH(double pH);
    double getTemperature() const;          // K, default 300.0
    void setTemperature(double temperature);
    double getLambdaMass() const;           // u (matching kJ/mol * ps^2), default 5.0
    void setLambdaMass(double mass);
    double getThermostatTau() const;        // ps, default 2.0 (<= 0 disables thermostat)
    void setThermostatTau(double tau);
    bool isCalibrationMode() const;         // default false
    void setCalibrationMode(bool calibration);
    bool getUseMultiStateConstraints() const; // default true
    void setUseMultiStateConstraints(bool use);
    bool getUseChargeConstraints() const;     // default true
    void setUseChargeConstraints(bool use);
    int getRandomNumberSeed() const;        // default 0
    void setRandomNumberSeed(int seed);
    bool getCheckLambdaBounds() const;      // default true (assert -0.15 < lambda < 1.15)
    void setCheckLambdaBounds(bool check);

    // Group types (chemical species: ASP, GLU, HIS, LYS, BUF, ...)
    int addGroupType(const std::string& name, int numStates,
                     const std::vector<double>& state0Charges);
    void setGroupTypeStateParameters(int typeIndex, int stateIndex,
                                     const std::vector<double>& charges,
                                     double referencePka,
                                     const std::vector<double>& dvdlCoefficients);
    int getNumGroupTypes() const;
    void getGroupTypeParameters(int typeIndex, std::string& name, int& numStates,
                                std::vector<double>& state0Charges) const;
    void getGroupTypeStateParameters(int typeIndex, int stateIndex,
                                     std::vector<double>& charges,
                                     double& referencePka,
                                     std::vector<double>& dvdlCoefficients) const;

    // Titratable sites & proton buffer instances
    int addSite(int typeIndex, const std::vector<int>& particles,
                const std::vector<double>& initialLambdas,
                double barrier = 5.0, int chargeConstraintGroup = 0,
                bool isBuffer = false, int bufferMultiplier = 1);
    int getNumSites() const;
    int getNumLambdaCoordinates() const;
    void getSiteParameters(int siteIndex, int& typeIndex, std::vector<int>& particles,
                           std::vector<double>& initialLambdas, double& barrier,
                           int& chargeConstraintGroup, bool& isBuffer,
                           int& bufferMultiplier) const;
    void setSiteBarrier(int siteIndex, double barrier);

    // Dynamic 1-4 exceptions involving at least one titratable atom
    int addScaled14Exception(int particle1, int particle2, double coulomb14Scale);
    int getNumScaled14Exceptions() const;
    void getScaled14ExceptionParameters(int index, int& particle1, int& particle2,
                                        double& coulomb14Scale) const;

    // Live Context accessors & mutators
    void getLambdas(Context& context, std::vector<double>& lambdas) const;
    void setLambdas(Context& context, const std::vector<double>& lambdas);
    void getLambdaVelocities(Context& context, std::vector<double>& velocities) const;
    void setLambdaVelocities(Context& context, const std::vector<double>& velocities);
    void getDvdl(Context& context, std::vector<double>& dvdl) const;
    void getDvdlComponents(Context& context,
                           std::vector<double>& dvdlElec,
                           std::vector<double>& dvdlMM,
                           std::vector<double>& dvdlPH,
                           std::vector<double>& dvdlDwp) const;
    void getLambdaPotentialEnergies(Context& context,
                                    double& energyMM,
                                    double& energyPH,
                                    double& energyDwp) const;
    void getElectrostaticPotentials(Context& context, std::vector<double>& potentials) const;
    void updateParametersInContext(Context& context);

    // Static utility matching gromacs-constantph init_lambda_dwp
    static std::vector<double> computeDwpParameters(double barrier);

    bool usesPeriodicBoundaryConditions() const override { return false; }
protected:
    ForceImpl* createImpl() const override;
};
```

---

## 3. Exact Mathematical Specification (`ConstantPHMath`)

All equations match `reference/gromacs-constantph/gromacs-constantph/src/gromacs/applied_forces/constant_ph/constant_ph.cpp`.

### 3.1 Charge Interpolation
- **Single-site ($K=1$)**: For atom $a$ with $q_a^{(0)}$ (`state0Charges`) and $q_a^{(1)}$ (`state 0 charges`):
  $$q_a(\lambda) = (1 - \lambda) q_a^{(0)} + \lambda q_a^{(1)}, \qquad \frac{\partial q_a}{\partial \lambda} = q_a^{(1)} - q_a^{(0)}$$
- **Multisite ($K > 1$)**: $K$ sequential coordinates $\lambda_0, \dots, \lambda_{K-1}$ constrained by $\sum_{k=0}^{K-1} \lambda_k = 1$:
  $$q_a(\boldsymbol{\lambda}) = \sum_{k=0}^{K-1} \left[(1 - \lambda_k) q_a^{(0)} + \lambda_k q_a^{(k+1)}\right], \qquad \frac{\partial q_a}{\partial \lambda_k} = q_a^{(k+1)} - q_a^{(0)}$$
- **Buffer (`isBuffer = true`, multiplier $M \ge 1$)**: Single coordinate $\lambda_{\text{buf}}$, $M$ identical copies sharing $\lambda_{\text{buf}}$.
  - Charge derivative per atom $a$ in each copy: $q_a^{(1)} - q_a^{(0)}$.
  - Charge-constraint coefficient: $M \sum_a (q_a^{(1)} - q_a^{(0)})$.
  - Force scaling (matching `constant_ph.cpp:988-990, 1176`): electrostatic sum over all $M$ copies is divided by $M$ before adding single-molecule $\partial V^{\text{MM}}/\partial \lambda_{\text{buf}}$; effective inverse mass is $M / m_\lambda$.
  - $V^{\text{pH}} \equiv 0$, $V^{\text{dwp}} \equiv 0$ for buffer sites.
  - Note on total buffer $V^{\text{MM}}$ energy: $M \cdot V_{\text{single}}^{\text{MM}}(\lambda_{\text{buf}})$ (so $\frac{\partial (M V_{\text{single}}^{\text{MM}})}{\partial \lambda_{\text{buf}}} = M \frac{\partial V_{\text{single}}^{\text{MM}}}{\partial \lambda_{\text{buf}}}$, consistent with $\frac{1}{m_\lambda} \frac{\partial V_{\text{tot}}}{\partial \lambda_{\text{buf}}} = \frac{M}{m_\lambda}(\frac{1}{M}\frac{\partial V_{\text{elec}}}{\partial \lambda_{\text{buf}}} + \frac{\partial V_{\text{single}}^{\text{MM}}}{\partial \lambda_{\text{buf}}})$! This makes both the force AND total energy strictly conservative!).

### 3.2 Lambda-Space Potentials & Derivatives
1. **Calibration polynomial $V^{\text{MM}}$**:
   - **1D ($K=1$)**: Given `coeffs` $= [c_0, \dots, c_{N-1}]$ (highest degree $N-1$ down to $0$):
     $$\frac{\partial V^{\text{MM}}}{\partial \lambda} = -\sum_{j=0}^{N-1} c_j \lambda^{N-1-j}, \qquad V^{\text{MM}}(\lambda) = -\sum_{j=0}^{N-1} c_j \frac{\lambda^{N-j}}{N-j}$$
   - **Multisite ($K > 1$)**: Uses $(K-1)$ independent variables $\boldsymbol{\lambda}' = (\lambda_0, \dots, \lambda_{K-2})$ (popping $\lambda_{K-1}$), monomials generated recursively by `calcPowerComponents` in descending total degree $p = d_{\max} \dots 0$, reverse-lexicographic order.
2. **pH chemical potential $V^{\text{pH}}$**:
   - With $k_B = 8.314462618 \times 10^{-3}\text{ kJ mol}^{-1}\text{ K}^{-1}$ (`BOLTZ` in OpenMM: `R_GAS * 1e-3`):
     $$\text{expArg}(\lambda) = \begin{cases} -5\, st\, (\lambda - 2a), & \text{p}K_a > \text{pH} \\ -5\, st\, (\lambda - 1 + 2a), & \text{p}K_a \le \text{pH} \end{cases}$$
     $$V^{\text{pH}}(\lambda) = \frac{k_B T \ln(10)(\text{p}K_a - \text{pH})}{1 + \exp(\text{expArg})}, \qquad \frac{dV^{\text{pH}}}{d\lambda} = k_B T \ln(10)(\text{p}K_a - \text{pH})\, (5\,st)\, \frac{\exp(\text{expArg})}{(1 + \exp(\text{expArg}))^2}$$
3. **Double-well + erf wall potential $V^{\text{dwp}}$**:
   - Parameters $[s, f, e_1, e_{10}, st, m, a, b, k, d]$ from `initLambdaDwp(barrier)`:
     $$V^{\text{dwp}}(\lambda) = -k\left[e^{-\frac{(\lambda - 1 - b)^2}{2a^2}} + e^{-\frac{(\lambda + b)^2}{2a^2}}\right] + d\, e^{-\frac{(\lambda - 0.5)^2}{2s^2}} + \frac{f}{2}\big(2 + \operatorname{erf}[st(\lambda - 1 - m)] - \operatorname{erf}[st(\lambda + m)]\big)$$
     $$\frac{dV^{\text{dwp}}}{d\lambda} = \frac{k}{a^2}\left[(\lambda - 1 - b)e^{-\frac{(\lambda - 1 - b)^2}{2a^2}} + (\lambda + b)e^{-\frac{(\lambda + b)^2}{2a^2}}\right] - \frac{d}{s^2}(\lambda - 0.5)e^{-\frac{(\lambda - 0.5)^2}{2s^2}} + \frac{f\,st}{\sqrt{\pi}}\left[e^{-st^2(\lambda - 1 - m)^2} - e^{-st^2(\lambda + m)^2}\right]$$

### 3.3 Electrostatic Potential $\phi_i = \partial V_{\text{elec}} / \partial q_i$
Matches OpenMM's exact `NonbondedForce` Hamiltonian:
1. **Direct-space Coulomb**:
   - PME/Ewald: $\phi_i \mathrel{+}= f_{\text{el}} q_j \frac{\operatorname{erfc}(\alpha r_{ij})}{r_{ij}}$ (unshifted, matching OpenMM)
   - Reaction Field (`CutoffPeriodic`/`CutoffNonPeriodic`): $\phi_i \mathrel{+}= f_{\text{el}} q_j \left(\frac{1}{r_{ij}} + k_{\text{rf}} r_{ij}^2 - c_{\text{rf}}\right)$
   - NoCutoff: $\phi_i \mathrel{+}= f_{\text{el}} \frac{q_j}{r_{ij}}$
2. **PME/Ewald Exclusions** (all pairs in `exclusions`, including 1-2, 1-3, 1-4):
   - $\phi_i \mathrel{-}= f_{\text{el}} q_j \frac{\operatorname{erf}(\alpha r_{ij})}{r_{ij}}$ (or $f_{\text{el}} q_j \frac{2\alpha}{\sqrt{\pi}}$ when $\operatorname{erf}(\alpha r_{ij}) \le 10^{-6}$)
3. **Scaled 1-4 Exceptions** (registered via `addScaled14Exception(i, j, s14)`):
   - `NonbondedForce` exception `chargeProd` dynamically set to $s_{14} q_i(\boldsymbol{\lambda}) q_j(\boldsymbol{\lambda})$
   - $\phi_i \mathrel{+}= f_{\text{el}} \frac{s_{14} q_j}{r_{ij}}$, $\phi_j \mathrel{+}= f_{\text{el}} \frac{s_{14} q_i}{r_{ij}}$
4. **PME Reciprocal Space**:
   - $\phi_i^{\text{rec}} = f_{\text{el}} \sum_{m} \theta_x \theta_y \theta_z \Phi_{\text{grid}}(m)$ gathered for ALL titratable atoms including $q_i = 0$!
5. **PME Self-Energy + Neutralizing Plasma**:
   - $\phi_i^{\text{self}} = -2 f_{\text{el}} \frac{\alpha}{\sqrt{\pi}} q_i$
   - $\phi_i^{\text{plasma}} = -\frac{Q_{\text{tot}}}{4\varepsilon_0 V \alpha^2}$ (identically $0$ when buffer maintains $Q_{\text{tot}} = 0$, exact derivative when $Q_{\text{tot}} \ne 0$).
   - *(Note: for Ewald/PME, verify `ONE_4PI_EPS0 / (4*EPSILON0*V*alpha^2)` = `1 / (4 * EPSILON0 * V * alpha^2)` since OpenMM's `EPSILON0 = 1e-6 * 8.8541878128... / (1.602...^2 * N_A)` so `1/(4*pi*EPSILON0) == ONE_4PI_EPS0`! Exact match with `ReferenceLJCoulombIxn.cpp:232`: `totalCharge*totalCharge/(8*EPSILON0*volume*alphaEwald*alphaEwald)` -> derivative wrt $q_i$ is `-totalCharge/(4*EPSILON0*volume*alphaEwald*alphaEwald)`!)*

### 3.4 Extended Lagrangian Integration, Thermostat, & Constraints
Called in `ContextImpl::postStepUpdate()` after each MD step:
1. Skip if `calibrationMode == true`.
2. Leap-frog: $v_k \leftarrow v_k - \frac{M_k}{m_\lambda} \frac{\partial V_{\text{tot}}}{\partial \lambda_k} \Delta t$; $\lambda_k^{\text{old}} = \lambda_k$; $\lambda_k \leftarrow \lambda_k + v_k \Delta t$.
3. Collective Bussi V-rescale thermostat (if $\tau > 0$):
   - $N_f = N_\lambda - N_{\text{ms}} - N_{\text{chg}}$
   - $c = e^{-\Delta t / \tau}$, $E_{\text{kin,ref}} = \frac{1}{2} N_f k_B T$, stochastic $E_{\text{kin,new}}$, scale $v_k \leftarrow \alpha v_k$, $\lambda_k \leftarrow \lambda_k^{\text{old}} + v_k \Delta t$.
4. Linear constraint projection (precomputed Gram inverse $A^{-1}$):
   - Multisite rows: $\sum_{k \in \text{ms}} \lambda_k = 1$
   - Charge-neutrality rows: $\sum_{k \in g} M_k \Delta Q_k \lambda_k = \text{const}$
   - $\boldsymbol{\mu} = A^{-1}(\mathbf{C}(\boldsymbol{\lambda}) - \mathbf{C}(\boldsymbol{\lambda}_0))$, $\boldsymbol{\lambda} \leftarrow \boldsymbol{\lambda} - C^T \boldsymbol{\mu}$, $v_k = (\lambda_k - \lambda_k^{\text{old}}) / \Delta t$.
5. Bounds assertion (if `checkLambdaBounds`): require $-0.15 < \lambda_k < 1.15$.
6. Immediately scatter updated $q_i(\boldsymbol{\lambda})$ and 1-4 `chargeProd` to `NonbondedForce` on-device.

---

## 4. OpenMM Core Files Added / Modified

### Added Files
- `openmmapi/include/openmm/ConstantPHForce.h`
- `openmmapi/include/openmm/internal/ConstantPHForceImpl.h`
- `openmmapi/include/openmm/internal/ConstantPHMath.h`
- `openmmapi/src/ConstantPHForce.cpp`
- `openmmapi/src/ConstantPHForceImpl.cpp`
- `openmmapi/src/ConstantPHMath.cpp`
- `serialization/include/openmm/serialization/ConstantPHForceProxy.h`
- `serialization/src/ConstantPHForceProxy.cpp`
- `platforms/common/include/openmm/common/CommonCalcConstantPHForce.h`
- `platforms/common/src/CommonCalcConstantPHForce.cpp`
- `platforms/common/src/kernels/constantPH.cc`

### Modified Files
- **Core API & Lifecycle**:
  - `openmmapi/include/OpenMM.h` (include `ConstantPHForce.h`)
  - `openmmapi/include/openmm/internal/ForceImpl.h` (`virtual void postStepUpdate(ContextImpl&) {}`)
  - `openmmapi/include/openmm/internal/ContextImpl.h` & `openmmapi/src/ContextImpl.cpp` (`postStepUpdate()`)
  - `openmmapi/src/{Brownian,Custom,LangevinMiddle,NoseHoover,Verlet}Integrator.cpp` (call `context->postStepUpdate()` after step kernel; `LangevinIntegrator` and `MTSIntegrator` inherit `CustomIntegrator`)
  - `olla/include/openmm/kernels.h` (`CalcConstantPHForceKernel` + `CalcNonbondedForceKernel` optional charge/potential hooks)
  - `serialization/src/SerializationProxyRegistration.cpp`
  - `wrappers/generateWrappers.py` (skip `ConstantPHForce::computeDwpParameters` in C/Fortran wrappers)
  - `wrappers/python/src/swig_doxygen/{swigInputBuilder.py, swigInputConfig.py}` (3-tuple `NO_OUTPUT_ARGS` fix, units, output args, skip kernel)
- **Reference Platform**:
  - `platforms/reference/include/ReferencePlatform.h` (shared `ConstantPHContextData` on `PlatformData`)
  - `platforms/reference/include/ReferenceKernels.h`, `platforms/reference/src/ReferenceKernels.cpp`, `ReferenceKernelFactory.cpp`, `ReferencePlatform.cpp`
  - `platforms/reference/include/ReferenceLJCoulombIxn.h`, `ReferenceLJCoulombIxn.cpp`, `ReferencePME.h`, `ReferencePME.cpp`
- **CPU Platform**:
  - `platforms/cpu/include/{CpuKernels.h, CpuNonbondedForce.h, CpuNonbondedForceFvec.h}`
  - `platforms/cpu/src/{CpuKernelFactory.cpp, CpuKernels.cpp, CpuNonbondedForce.cpp}`
  - `plugins/cpupme/src/CpuPmeKernels.cpp`
- **Common GPU Platform (CUDA + OpenCL + HIP + Metal)**:
  - `platforms/common/include/openmm/common/{ComputeContext.h, CommonCalcNonbondedForce.h}`
  - `platforms/common/src/{ComputeContext.cpp, CommonCalcNonbondedForce.cpp}`
  - `platforms/common/src/kernels/{ewald.cc, nonbondedParameters.cc, pme.cc, pmeExclusions.cc}` *(upstream `computeNonbonded` files — `coulombLennardJones.cc`, `*NonbondedUtilities.cpp`, and `nonbonded.*` — are unmodified)*
  - `platforms/{cuda,hip,metal,opencl}/src/{*Platform.cpp, *KernelFactory.cpp, *Kernels.cpp}`
