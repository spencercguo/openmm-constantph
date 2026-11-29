# 01 — Theory, Exact Equations, and GROMACS Reference Specification

This document provides the complete mathematical specification for OpenMM's native scalable constant-pH molecular dynamics (`ConstantPHForce`), cross-checked directly against:
- **Aho et al., *J. Chem. Theory Comput.* 2022** (*Scalable Constant pH Molecular Dynamics in GROMACS*)
- **Buslaev et al., *J. Chem. Theory Comput.* 2022** (*Best Practices in Constant pH MD Simulations: Accuracy and Sampling*)
- **Reference C++ source**: `reference/gromacs-constantph/gromacs-constantph/src/gromacs/applied_forces/constant_ph/constant_ph.cpp`
- **OpenMM implementation**: `openmm/openmmapi/include/openmm/internal/ConstantPHMath.h` and `openmm/openmmapi/src/ConstantPHMath.cpp`

All quantities use OpenMM native units:
- Energy: $\text{kJ/mol}$
- Length: $\text{nm}$
- Time: $\text{ps}$
- Charge: $e$ (elementary charge)
- Temperature: $\text{K}$
- Mass: $\text{u} \equiv \text{kJ}\cdot\text{mol}^{-1}\cdot\text{ps}^2\cdot\text{nm}^{-2}$ (for $\lambda$ coordinates: $m_\lambda$ in $\text{kJ}\cdot\text{mol}^{-1}\cdot\text{ps}^2$, so $v_\lambda$ is in $\text{ps}^{-1}$ and $\frac{1}{2}m_\lambda v_\lambda^2$ is in $\text{kJ/mol}$)
- Boltzmann constant: `CPH_BOLTZ` $= k_B = 8.31446261815324 \times 10^{-3}\text{ kJ mol}^{-1}\text{ K}^{-1}$
- Coulomb constant: `ONE_4PI_EPS0` $= f_{\text{el}} = \frac{1}{4\pi\varepsilon_0} = 138.93545764\text{ kJ mol}^{-1}\text{ nm } e^{-2}$

---

## 1. Charge Interpolation and Derivatives

### 1.1 Single-Site Two-State Titration ($K = 1$)
A single-site titratable group has one coordinate $\lambda \in [0, 1]$ interpolating linearly between reference state $A$ (`state0Charges`, $q_a^{(0)}$) and state $B$ (`charges` for state $0$, $q_a^{(1)}$) for each atom $a$ in the site:

$$q_a(\lambda) = (1 - \lambda)\, q_a^{(0)} + \lambda\, q_a^{(1)}$$

$$\frac{\partial q_a}{\partial \lambda} = q_a^{(1)} - q_a^{(0)} \equiv \Delta q_a$$

Typical convention: $\lambda = 0$ corresponds to the protonated state (state $A$) and $\lambda = 1$ to the deprotonated state (state $B$).

### 1.2 Multisite Titration ($K > 1$ States)
A multisite group (e.g., 3-state histidine with states $\text{HSP}, \text{HSD}, \text{HSE}$) has $K$ coordinates $\boldsymbol{\lambda} = (\lambda_0, \dots, \lambda_{K-1})$ subject to the simplex constraint $\sum_{k=0}^{K-1} \lambda_k = 1$. Following `constant_ph.cpp:1343–1363` and `ConstantPHMath.cpp:677–686`:

$$q_a(\boldsymbol{\lambda}) = \sum_{k=0}^{K-1} \left[ (1 - \lambda_k)\, q_a^{(0)} + \lambda_k\, q_a^{(k+1)} \right]$$

$$\frac{\partial q_a}{\partial \lambda_k} = q_a^{(k+1)} - q_a^{(0)} \equiv \Delta q_{a,k}$$

> [!IMPORTANT]
> For multisite groups, setting the common reference baseline `state0Charges` to $q_a^{(0)} = 0$ for all atoms $a$ simplifies $q_a(\boldsymbol{\lambda}) = \sum_{k=0}^{K-1} \lambda_k\, q_a^{(k+1)}$ while keeping each $\lambda_k$ independent in the unconstrained gradient before simplex projection.

### 1.3 Charge-Neutralizing Buffer Particles (`BUF`)
To keep total system charge $Q_{\text{tot}} = 0$ as proteins titrate under PME, Buslaev et al. (2022) and Aho et al. (2022) introduce $M$ identical **buffer particles** (`isBuffer = true`, `bufferMultiplier` $= M \ge 1$) sharing a single collective coordinate $\lambda_{\text{buf}}$:

- **Charge window**: each buffer particle titrates over $q_{\text{buf}}(\lambda_{\text{buf}}) \in [-0.5, +0.5]\,e$, i.e., $q^{(0)} = -0.5\,e$, $q^{(1)} = +0.5\,e$ ($\Delta q = +1.0\,e$ per buffer particle).
- **Particle parameters**: modeled as single-atom water-sized particles parameterized per Buslaev et al. (JCTC 2022) with tuned mass and Lennard-Jones $(\sigma, \epsilon)$ to prevent ion clustering or hydrophobic aggregation with proteins/membranes.
- **Total buffer charge & constraint weight**:
  $$Q_{\text{buf}}(\lambda_{\text{buf}}) = M \sum_{a \in \text{copy}} q_a(\lambda_{\text{buf}}), \qquad \Delta Q_{\text{buf}} = M \sum_{a \in \text{copy}} \left(q_a^{(1)} - q_a^{(0)}\right)$$
- **Conservative energy & force algebra** (matching `constant_ph.cpp:988–990, 1176–1180` and `ConstantPHMath.cpp:736–737, 775–781`):
  - Electrostatic derivative summed over all $M$ copies:
    $$\frac{\partial V_{\text{elec}}}{\partial \lambda_{\text{buf}}} = \sum_{m=0}^{M-1} \sum_{a \in \text{copy}} \phi_{m,a}\, \Delta q_a$$
  - Total buffer calibration energy is scaled by $M$ so energy and dynamics are strictly conservative:
    $$V_{\text{buf}}^{\text{MM}}(\lambda_{\text{buf}}) = M\, V_{\text{single}}^{\text{MM}}(\lambda_{\text{buf}}), \qquad \frac{\partial V_{\text{buf}}^{\text{MM}}}{\partial \lambda_{\text{buf}}} = M\, \frac{\partial V_{\text{single}}^{\text{MM}}}{\partial \lambda_{\text{buf}}}$$
  - Buffer sites have $V^{\text{pH}} \equiv 0$ and $V^{\text{dwp}} \equiv 0$.
  - In leap-frog integration, dividing the summed electrostatic force by $M$ and using effective inverse mass $M / m_\lambda$ is algebraically identical to evolving $\lambda_{\text{buf}}$ with effective mass $m_\lambda / M$ under the total force $\frac{\partial V_{\text{tot}}}{\partial \lambda_{\text{buf}}}$:
    $$\dot{v}_{\text{buf}} = -\frac{M}{m_\lambda}\left(\frac{1}{M}\frac{\partial V_{\text{elec}}}{\partial \lambda_{\text{buf}}} + \frac{\partial V_{\text{single}}^{\text{MM}}}{\partial \lambda_{\text{buf}}}\right) = -\frac{1}{m_\lambda}\left(\frac{\partial V_{\text{elec}}}{\partial \lambda_{\text{buf}}} + M\frac{\partial V_{\text{single}}^{\text{MM}}}{\partial \lambda_{\text{buf}}}\right)$$
    Wait: note carefully! In `constant_ph.cpp:988–990` and `1176–1180`:
    `groupPotential /= M; groupPotential += corr_dvdl;` followed by `inverseMass = M / lambdaMass; v += inverseMass * (-groupPotential) * dt;`
    which yields:
    $$\Delta v_{\text{buf}} = -\frac{M}{m_\lambda}\left(\frac{1}{M}\frac{\partial V_{\text{elec}}}{\partial \lambda_{\text{buf}}} + \frac{\partial V_{\text{single}}^{\text{MM}}}{\partial \lambda_{\text{buf}}}\right)\Delta t = -\frac{1}{m_\lambda}\frac{\partial V_{\text{tot}}}{\partial \lambda_{\text{buf}}}\,\Delta t$$
    with $V_{\text{tot}} = V_{\text{elec}} + M\,V_{\text{single}}^{\text{MM}}$! Thus both NVE extended-Lagrangian energy conservation and `ConstantPHMath.cpp:736–781` match `constant_ph.cpp` identically.

---

## 2. Lambda-Space Potentials and Derivatives

The total potential energy in extended space is:

$$V_{\text{tot}}(\mathbf{r}, \boldsymbol{\lambda}) = V_{\text{phys}}(\mathbf{r}, \mathbf{q}(\boldsymbol{\lambda})) + V^{\text{MM}}(\boldsymbol{\lambda}) + V^{\text{pH}}(\boldsymbol{\lambda}) + V^{\text{dwp}}(\boldsymbol{\lambda})$$

where $V^{\text{MM}}$ cancels the classical force-field deprotonation free energy of the model compound in water, $V^{\text{pH}}$ imposes the solution chemical potential at target $\text{pH}$, and $V^{\text{dwp}}$ stabilizes physical end states ($\lambda \approx 0, 1$) while confining $\lambda$ within $[0, 1]$.

### 2.1 Calibration Polynomial $V^{\text{MM}}(\boldsymbol{\lambda})$

#### 1D Two-State ($K = 1$)
Given `dvdlCoefficients` $= [c_0, c_1, \dots, c_{N-1}]$ ordered from **highest degree $N-1$ down to $0$** (`constant_ph.cpp:934–941`, `ConstantPHMath.cpp:383–399`):

$$\frac{\partial V^{\text{MM}}}{\partial \lambda} = -\sum_{j=0}^{N-1} c_j\, \lambda^{N-1-j}$$

$$V^{\text{MM}}(\lambda) = -\sum_{j=0}^{N-1} c_j\, \frac{\lambda^{N-j}}{N-j}$$

*(Note the minus sign: `c_j` fits $\langle \partial V_{\text{elec}} / \partial \lambda \rangle_{\text{TI}}$, so subtracting it cancels the reference compound's intrinsic $\Delta G_{\text{elec}}$.)*

#### Multisite ($K > 1$)
Following `constant_ph.cpp:706–871, 892–931` and `ConstantPHMath.cpp:295–457`:
1. The last coordinate $\lambda_{K-1}$ of the site is dropped (`multiStateLambdas.pop_back()`), leaving $n_{\text{vars}} = K - 1$ independent coordinates $\boldsymbol{\lambda}' = (\lambda_0, \dots, \lambda_{K-2})$.
2. For each total degree $p$ from $d_{\max}$ down to $0$, homogeneous monomials are generated by `calcPowerComponents(lambdas, numVars, p)` in **reverse-lexicographic order** (descending powers of $\lambda_0$, then $\lambda_1$, ...):
   - Example for $K=3$ ($n_{\text{vars}} = 2$, variables $\lambda_0, \lambda_1$) and $d_{\max} = 3$:
     - $p=3$: $[\lambda_0^3,\; \lambda_0^2\lambda_1,\; \lambda_0\lambda_1^2,\; \lambda_1^3]$
     - $p=2$: $[\lambda_0^2,\; \lambda_0\lambda_1,\; \lambda_1^2]$
     - $p=1$: $[\lambda_0,\; \lambda_1]$
     - $p=0$: $[1]$
     (Total length: $\binom{3+2}{2} = 10$ coefficients per state.)
3. For coordinate $k \in \{0, \dots, K-1\}$, its calibration force is:
   $$\frac{\partial V^{\text{MM}}}{\partial \lambda_k} = -\sum_{j} c_{k,j}\, P_j(\boldsymbol{\lambda}')$$
4. Its integrated potential contribution `evalMultisiteIntPolynomial` integrates $P_j(\boldsymbol{\lambda}')$ with respect to $\lambda_k$ via `calcIntPowerComponents(..., intLambda=k)`:
   - For $k < K - 1$: integrates directly with respect to $\lambda_k$.
   - For $k = K - 1$ (`intLambda == numVars`): uses $\lambda_{K-1} = 1 - \sum_{i=0}^{K-2}\lambda_i$, so $\partial/\partial\lambda_{K-1} = -\sum_{i=0}^{K-2}\partial/\partial\lambda_i$, returning $-\sum_{i=0}^{K-2} \int P_j(\boldsymbol{\lambda}')\,d\lambda_i$.

### 2.2 Smooth Logistic pH Chemical Potential $V^{\text{pH}}(\lambda)$
From `constant_ph.cpp:137–154` and `ConstantPHMath.cpp:261–293`, with $st$ and $a$ taken from `initLambdaDwp(barrier)`:

$$\text{expArg}(\lambda) = \begin{cases} -5\, st\, (\lambda - 2a), & \text{if } \text{p}K_a > \text{pH} \\ -5\, st\, (\lambda - 1 + 2a), & \text{if } \text{p}K_a \le \text{pH} \end{cases}$$

$$V^{\text{pH}}(\lambda) = \frac{k_B T \ln(10)\, (\text{p}K_a - \text{pH})}{1 + \exp(\text{expArg})}$$

$$\frac{dV^{\text{pH}}}{d\lambda} = k_B T \ln(10)\, (\text{p}K_a - \text{pH})\, (5\,st)\, \frac{\exp(\text{expArg})}{\big(1 + \exp(\text{expArg})\big)^2}$$

For numerical stability when $\text{expArg} > 5$, both expressions multiply numerator and denominator by $\exp(-\text{expArg})$:
$$V^{\text{pH}} = \text{prefactor} \cdot \frac{e^{-\text{expArg}}}{1 + e^{-\text{expArg}}}, \qquad \frac{dV^{\text{pH}}}{d\lambda} = \text{prefactor}\cdot(5\,st)\cdot\frac{e^{-\text{expArg}}}{(1 + e^{-\text{expArg}})^2}$$

Notice that when $\lambda \approx 0$ ($\text{p}K_a > \text{pH}$ shift $2a$) or $\lambda \approx 1$ ($\text{p}K_a \le \text{pH}$ shift $1 - 2a$), the sigmoid smoothly ramps from $0$ at $\lambda = 0$ to $k_B T \ln(10)(\text{p}K_a - \text{pH})$ at $\lambda = 1$ with zero gradient inside the well minima, preventing $\lambda$ from drifting past $0$ or $1$ at extreme pH.

### 2.3 Double-Well + Outer Error-Function Wall Potential $V^{\text{dwp}}(\lambda)$
From `constant_ph.cpp:85–135` and `ConstantPHMath.cpp:47–61, 231–259`, parameterized by the 10-element vector $[s, f, e_1, e_{10}, st, m, a, b, k, d]$:

$$V^{\text{dwp}}(\lambda) = -k\left[e^{-\frac{(\lambda - 1 - b)^2}{2a^2}} + e^{-\frac{(\lambda + b)^2}{2a^2}}\right] + d\, e^{-\frac{(\lambda - 0.5)^2}{2s^2}} + \frac{f}{2}\Big(2 + \operatorname{erf}\big[st(\lambda - 1 - m)\big] - \operatorname{erf}\big[st(\lambda + m)\big]\Big)$$

$$\frac{dV^{\text{dwp}}}{d\lambda} = \frac{k}{a^2}\left[(\lambda - 1 - b)e^{-\frac{(\lambda - 1 - b)^2}{2a^2}} + (\lambda + b)e^{-\frac{(\lambda + b)^2}{2a^2}}\right] - \frac{d}{s^2}(\lambda - 0.5)e^{-\frac{(\lambda - 0.5)^2}{2s^2}} + \frac{f\,st}{\sqrt{\pi}}\left[e^{-st^2(\lambda - 1 - m)^2} - e^{-st^2(\lambda + m)^2}\right]$$

#### Iterative Solver `init_lambda_dwp(barrier)` (`ConstantPHForce::computeDwpParameters`)
Fixed constants (`constant_ph.cpp:161–208`, `ConstantPHMath.cpp:126–143`):
- $s = 0.3$, $f = 1000.0$, $e_1 = 2.185$, $e_{10} = 1.645$, $\sigma_0 = 0.02$, $\varepsilon = 0.005$
- $st = \frac{e_1 - e_{10}}{2\sigma_0} = 13.5$, $m = \frac{2\sigma_0 (2e_1 - e_{10})}{e_1 - e_{10}} \approx 0.201852$

Iterative calibration (`barrier` in $\text{kJ/mol}$, `iii = barrier - 1.0`, `dg = 1.0 + iii = barrier`):
- Initialize $a = 0.05$, $b = -0.1$, $k = dg/2$, $d = dg/2$.
- If $iii < -0.55$ (i.e., `barrier < 0.45`): after the initial first iteration adjusting $a, b$, set $k = 0$, $d = 0$ (retaining only the outer $\operatorname{erf}$ walls).
- Otherwise, iteratively adjust $k$ so the minimum in $[-0.1, 0.2)$ equals $-dg/2$, compute Boltzmann-weighted mean $x_0$ and width $\sigma$ over $x \in (-0.2, 0.5]$ where $V \le 0$, and update $b \leftarrow b + 0.01 x_0$, $a \leftarrow a / (1 + 0.01(\sigma - \sigma_0)/\sigma_0)$ until $|x_0| \le 0.005$ and $|\sigma - \sigma_0|/\sigma_0 \le 0.005$ (max $10\,000$ iterations).

#### Exact Reference Test Values (`constant_ph/tests/constant_ph.cpp:62–106`)
| Parameter | Index | `barrier = 0.0` | `barrier = 5.0` |
| :--- | :---: | :---: | :---: |
| `s` | 0 | `0.3` | `0.3` |
| `f` | 1 | `1000.0` | `1000.0` |
| `e1` | 2 | `2.185` | `2.185` |
| `e10` | 3 | `1.645` | `1.645` |
| `st` | 4 | `13.5` | `13.5` |
| `m` | 5 | `0.201852` | `0.201852` |
| `a` | 6 | `0.0476433` | `0.0363033` |
| `b` | 7 | `-0.097055` | `0.00443207` |
| `k` | 8 | `0.0` | `3.18892` |
| `d` | 9 | `0.0` | `2.5` |

---

## 3. Exact PME Electrostatic Potential $\phi_i = \partial V_{\text{elec}} / \partial q_i$

By the chain rule, the electrostatic derivative for coordinate $\lambda_k$ is:

$$\frac{\partial V_{\text{elec}}}{\partial \lambda_k} = \sum_{a \in \text{site}(k)} \phi_a\, \frac{\partial q_a}{\partial \lambda_k}, \qquad \phi_a \equiv \frac{\partial V_{\text{elec}}}{\partial q_a}$$

Because OpenMM's `NonbondedForce` uses **unshifted** Ewald/PME direct-space interactions and includes an explicit neutralizing plasma correction when $Q_{\text{tot}} \ne 0$, $\phi_i$ decomposes cleanly into five exact terms that match finite differences of OpenMM's `NonbondedForce` potential energy to machine precision:

### 3.1 Direct-Space Pairwise Interactions ($j \ne i$, not excluded, $r_{ij} < r_c$)
- **PME / Ewald** (`coulombLennardJones.cc:70–75`):
  $$\phi_i^{\text{dir}} \mathrel{+}= f_{\text{el}}\, q_j\, \frac{\operatorname{erfc}(\alpha r_{ij})}{r_{ij}}$$
  *(Note: unshifted — unlike GROMACS `sh_ewald`, OpenMM does not subtract $\operatorname{erfc}(\alpha r_c)/r_c$.)*
- **Reaction Field (`CutoffPeriodic` / `CutoffNonPeriodic`)**:
  $$\phi_i^{\text{dir}} \mathrel{+}= f_{\text{el}}\, q_j\, \left(\frac{1}{r_{ij}} + k_{\text{rf}}\, r_{ij}^2 - c_{\text{rf}}\right)$$
- **NoCutoff**:
  $$\phi_i^{\text{dir}} \mathrel{+}= f_{\text{el}}\, \frac{q_j}{r_{ij}}$$

### 3.2 PME / Ewald Exclusions (all pairs $(i,j)$ in `exclusions`, including 1-2, 1-3, 1-4)
In Ewald/PME, reciprocal space includes self- and excluded-pair Coulomb interactions, which `pmeExclusions.cc` subtracts using $\operatorname{erf}(\alpha r_{ij})/r_{ij}$. Differentiating $U_{\text{excl}} = -f_{\text{el}} q_i q_j \frac{\operatorname{erf}(\alpha r_{ij})}{r_{ij}}$ with respect to $q_i$:

$$\phi_i^{\text{excl}} \mathrel{-}= \begin{cases} f_{\text{el}}\, q_j\, \frac{\operatorname{erf}(\alpha r_{ij})}{r_{ij}}, & \alpha r_{ij} > 10^{-6} \\ f_{\text{el}}\, q_j\, \frac{2\alpha}{\sqrt{\pi}}, & \alpha r_{ij} \le 10^{-6} \end{cases}$$

### 3.3 Dynamic Scaled 1-4 Exceptions
For each 1-4 pair $(i, j)$ registered via `ConstantPHForce::addScaled14Exception(i, j, s14)`:
- `NonbondedForce` stores exception `chargeProd` $= s_{14}\, q_i(\boldsymbol{\lambda})\, q_j(\boldsymbol{\lambda})$, contributing $U_{14} = f_{\text{el}}\, s_{14}\, q_i q_j / r_{ij}$.
- Differentiating with respect to $q_i$ and $q_j$:
  $$\phi_i^{14} \mathrel{+}= f_{\text{el}}\, \frac{s_{14}\, q_j}{r_{ij}}, \qquad \phi_j^{14} \mathrel{+}= f_{\text{el}}\, \frac{s_{14}\, q_i}{r_{ij}}$$

### 3.4 PME Reciprocal Space B-Spline Gather (Including $q_i = 0$!)
Since $V_{\text{rec}} = \frac{1}{2} \sum_i q_i \phi_i^{\text{rec}}$ where $\phi_i^{\text{rec}} = f_{\text{el}} \sum_{\mathbf{m}} \theta_x \theta_y \theta_z\, \Phi_{\text{grid}}(\mathbf{m})$ is linear in all other charges through the convolved grid $\Phi_{\text{grid}}$, the exact derivative $\partial V_{\text{rec}} / \partial q_i = \phi_i^{\text{rec}}$ is gathered by contracting the B-spline weights $\theta_x \theta_y \theta_z$ against the convolved reciprocal potential grid:

$$\phi_i^{\text{rec}} = f_{\text{el}} \sum_{i_x, i_y, i_z = 0}^{P-1} \theta_x(i_x)\, \theta_y(i_y)\, \theta_z(i_z)\, \Phi_{\text{grid}}(i_x, i_y, i_z)$$

**Critical requirement**: This gather **must** be executed for all titratable atoms even when $q_i = 0$ (e.g., dummy hydrogens in the deprotonated state or atoms whose interpolated charge passes through zero)!

### 3.5 PME Self-Energy and Neutralizing Plasma
From `ReferenceLJCoulombIxn.cpp:223–233`:
$$V_{\text{self}} = -f_{\text{el}}\, \frac{\alpha}{\sqrt{\pi}} \sum_{i=1}^N q_i^2, \qquad V_{\text{plasma}} = -\frac{Q_{\text{tot}}^2}{8\varepsilon_0 V \alpha^2}$$
where $Q_{\text{tot}} = \sum_{i=1}^N q_i$, $V = \det(\mathbf{h})$ is the periodic box volume, and $\frac{1}{4\pi\varepsilon_0} \equiv f_{\text{el}}$. Differentiating wrt $q_i$:

$$\phi_i^{\text{self}} = -2 f_{\text{el}}\, \frac{\alpha}{\sqrt{\pi}}\, q_i$$

$$\phi_i^{\text{plasma}} = -\frac{Q_{\text{tot}}}{4\varepsilon_0 V \alpha^2} = -\frac{\pi\, f_{\text{el}}\, Q_{\text{tot}}}{V \alpha^2}$$

When charge neutrality is maintained ($Q_{\text{tot}} = 0$), $\phi_i^{\text{plasma}} = 0$ identically; when `useChargeConstraints == false` or $Q_{\text{tot}} \ne 0$, including $\phi_i^{\text{plasma}}$ ensures exact agreement with finite differences of OpenMM's total PME energy.

*(For plain Ewald without PME, $\phi_i^{\text{rec}}$ is evaluated directly from the Fourier structure factor $\sum_{\mathbf{k}\ne\mathbf{0}} \dots$, plus $\phi_i^{\text{self}}$ and $\phi_i^{\text{plasma}}$.)*

---

## 4. Extended-Lagrangian Integration, Thermostat, and Constraints

At the end of each MD step (`ContextImpl::postStepUpdate()`), if `calibrationMode == false`, `ConstantPHMath::stepLambdaDynamics` executes four substeps (`constant_ph.cpp:1048–1186, 1529–1571`, `ConstantPHMath.cpp:762–854`):

### 4.1 Leap-Frog Update
For each coordinate $i \in \{0, \dots, N_\lambda - 1\}$ with buffer multiplier $M_i \ge 1$ ($M_i = 1$ for normal sites):
$$v_i \leftarrow v_i - \frac{M_i}{m_\lambda}\, f_i\, \Delta t, \qquad \lambda_i^{\text{old}} = \lambda_i, \qquad \lambda_i \leftarrow \lambda_i + v_i\, \Delta t$$
where $f_i = \frac{1}{M_i}\left(\frac{\partial V_{\text{elec}}}{\partial \lambda_i} + \frac{\partial V^{\text{MM}}}{\partial \lambda_i}\right) + \frac{\partial V^{\text{pH}}}{\partial \lambda_i} + \frac{\partial V^{\text{dwp}}}{\partial \lambda_i}$ (noting $\frac{M_i}{m_\lambda} f_i = \frac{1}{m_\lambda} \frac{\partial V_{\text{tot}}}{\partial \lambda_i}$).

### 4.2 Collective Bussi V-Rescale Thermostat
If $\tau > 0$:
1. Compute total kinetic energy of $\lambda$ coordinates:
   $$E_{\text{kin}} = \frac{1}{2} \sum_{i=0}^{N_\lambda - 1} m_\lambda v_i^2$$
2. Effective degrees of freedom:
   $$N_f = N_\lambda - N_{\text{ms}} - N_{\text{chg}}$$
   where $N_{\text{ms}}$ is the number of active multisite simplex constraints and $N_{\text{chg}}$ is the number of active charge-neutrality constraint groups.
3. If $N_f > 0$ and $E_{\text{kin}} > 0$:
   $$c = e^{-\Delta t / \tau}, \qquad E_{\text{kin,ref}} = \frac{1}{2} N_f k_B T$$
   Draw $r_1, r_2, \dots, r_{N_f} \sim \mathcal{N}(0, 1)$, let $S = \sum_{j=2}^{N_f} r_j^2$, and compute:
   $$E_{\text{kin,new}} = E_{\text{kin}} + (1 - c)\left(E_{\text{kin,ref}}\frac{r_1^2 + S}{N_f} - E_{\text{kin}}\right) + 2 r_1 \sqrt{E_{\text{kin,ref}}\, E_{\text{kin}}\, \frac{1 - c}{N_f}\, c}$$
   $$\alpha = \begin{cases} \sqrt{E_{\text{kin,new}} / E_{\text{kin}}}, & E_{\text{kin,new}} > 0 \\ 0, & \text{otherwise} \end{cases}$$
4. Rescale velocities and recompute positions from $\lambda_i^{\text{old}}$:
   $$v_i \leftarrow \alpha\, v_i, \qquad \lambda_i \leftarrow \lambda_i^{\text{old}} + v_i\, \Delta t$$

### 4.3 Linear Gram-Inverse Constraint Projection
All constraints are linear equations $\mathbf{C}\boldsymbol{\lambda} = \mathbf{C}_0$ where row matrix $\mathbf{C} \in \mathbb{R}^{N_c \times N_\lambda}$ has:
- **Multisite simplex rows** ($r = 0, \dots, N_{\text{ms}}-1$): $C_{r, k} = 1$ for $k \in \text{site}(r)$, $C_{0,r} = 1$.
- **Charge-neutrality rows** ($r = N_{\text{ms}}, \dots, N_c - 1$, one per non-negative `chargeConstraintGroup` $g$):
  $$C_{r, k} = M_k \sum_a \left(q_a^{(B,k)} - q_a^{(0)}\right), \qquad C_{0,r} = \sum_{k \in g} C_{r,k}\, \lambda_k(0)$$

At initialization, the Gram matrix $\mathbf{A} = \mathbf{C}\mathbf{C}^T$ is inverted once to form $\mathbf{A}^{-1}$. At every step:
$$\boldsymbol{\mu} = \mathbf{A}^{-1}\big(\mathbf{C}\boldsymbol{\lambda} - \mathbf{C}_0\big), \qquad \boldsymbol{\lambda} \leftarrow \boldsymbol{\lambda} - \mathbf{C}^T\boldsymbol{\mu}, \qquad v_i = \frac{\lambda_i - \lambda_i^{\text{old}}}{\Delta t}$$

### 4.4 Bounds Check and Charge Scatter
If `checkLambdaBounds == true`, assert $-0.15 < \lambda_i < 1.15$ for every coordinate $i$ (throwing `OpenMMException` if violated). Finally, scatter updated $q_a(\boldsymbol{\lambda})$ and $s_{14}\,q_i(\boldsymbol{\lambda})q_j(\boldsymbol{\lambda})$ into `NonbondedForce`.

---

## 5. Audited Differences and Bug Fixes vs. `gromacs-constantph`

| Issue / Difference | Location in `gromacs-constantph` | OpenMM Behavior / Fix |
| :--- | :--- | :--- |
| **1. `q_i = 0` PME gather skip** | `src/gromacs/ewald/pme_gather.cu:498, 524, 551` (and `pme_gather.clh:361, 391`) | In GROMACS CUDA/OpenCL, `chargeCheck = pme_gpu_check_atom_charge(q)` skips `sumForceComponents` when $q_i = 0$ and leaves `float potential;` uninitialized before writing `gm_potentials[atom] = potential`! In OpenMM, PME potential gathering **always** runs for every titratable atom regardless of $q_i$. |
| **2. `pow == 1` `0 == intLambda` typo** | `src/gromacs/applied_forces/constant_ph/constant_ph.cpp:792` | `calcIntPowerComponents` had `(0 == intLambda ? l * l / 2. : l * ...)` inside the `for (const auto& l : ...)` loop, checking `0 == intLambda` instead of loop index `i == intLambda`. Fixed in `ConstantPHMath.cpp:357–360` using indexed loop `i == intLambda`. |
| **3. OpenMM unshifted PME & plasma derivative** | `nbnxm` uses `sh_ewald` shifted Coulomb (`erfc(beta*r)/r - sh_ewald`) | OpenMM `NonbondedForce` uses unshifted `erfc(alpha*r)/r` and explicit neutralizing plasma energy $-Q_{\text{tot}}^2/(8\varepsilon_0 V \alpha^2)$. OpenMM's $\phi_i$ omits `sh_ewald` and adds $\phi_i^{\text{plasma}} = -Q_{\text{tot}}/(4\varepsilon_0 V \alpha^2)$, matching OpenMM's exact Hamiltonian to machine precision. |
| **4. Conservative buffer $V^{\text{MM}}$ energy** | `constant_ph.cpp:979, 988–990, 1176` | OpenMM scales both `coord.dvdlMM` and `coord.energyMM` by `bufferMultiplier` $M$ (with $V_{\text{pH}} = V_{\text{dwp}} = 0$), so total potential energy $V_{\text{elec}} + M V_{\text{single}}^{\text{MM}}$ and leap-frog force $-\frac{1}{m_\lambda}\frac{\partial V_{\text{tot}}}{\partial\lambda_{\text{buf}}}$ are strictly consistent and conserve NVE extended energy. |
| **5. `Nf` in Bussi thermostat** | `constant_ph.cpp:1113–1116` assumes at most 1 charge constraint group (`Nf = Nf - 1`) | OpenMM supports arbitrary $N_{\text{chg}} \ge 0$ distinct non-negative `chargeConstraintGroup`s and uses exact $N_f = N_\lambda - N_{\text{ms}} - N_{\text{chg}}$ (`ConstantPHMath.cpp:792`). |
| **6. Arbitrary $K$-state multisite** | `constant_ph.cpp:894–897` comment notes 3-state assumption | `ConstantPHMath.cpp` generalizes `calcPowerComponents`, `calcIntPowerComponents`, and `computeMultisiteMaxPolyDegree` cleanly for any $K \ge 2$. |
