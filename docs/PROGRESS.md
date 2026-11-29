# OpenMM Scalable Constant pH (Aho et al., JCTC 2022) — Progress & Handoff

## Project Goal
Implement the scalable constant-pH molecular dynamics ($\lambda$-dynamics) workflow from **Aho et al., JCTC 2022** (*Scalable Constant pH Molecular Dynamics in GROMACS*), **Buslaev et al., JCTC 2022**, and **Jansen et al., JCIM 2024** (`phbuilder`), faithfully matching `https://gitlab.com/gromacs-constantph/constantph`, into an **OpenMM 8.7.0 core fork** plus a full end-to-end Python workflow package (`omm_cph`).

## Architectural Decisions Locked In
- **Integration Strategy**: **Option 2 — OpenMM Core Fork** (`/Users/Spencer/Documents/scratch/omm_cph/openmm`, OpenMM 8.7.0).
  - Rationale: Fastest runtime (~1–3% overhead vs. fixed-charge MD), single fused LJ+Coulomb+$\phi_i$ pass, single PME B-spline gather pass reusing grid loads, zero per-step PCIe host-device sync, no `PlatformData`/`FFT3D` ABI shims.
  - OpenMM 8.7.0's `platforms/common/` is shared by **CUDA, OpenCL, HIP, and Apple Silicon Metal**, so one GPU implementation covers all four!
- **Target Platforms**: Reference, CPU (`CpuNonbondedForce` + `cpupme`), and Common GPU (verified locally via Apple Silicon Metal & OpenCL, plus GCP/Colab CUDA build+test script).
- **Workflow Scope**: Full end-to-end package (`omm_cph`):
  1. `phbuilder`-style system preparation, titratable residue topology builder (CHARMM36m ASP/GLU/HIS-3state/LYS/TYR/CYS/termini + lowered ASP/GLU C-O-H barrier), and `BUF` charge-neutralizing buffer insertion.
  2. Reference TI calibration workflow ($V^{\text{MM}}$ 1D & multisite 2D polynomial fitting + iterative inverse-Boltzmann refinement).
  3. Production CpHMD runner, checkpointing, and $\lambda$-trajectory reporter.
  4. $\text{p}K_a$ / Hill equation analysis ($\lambda < 0.2$ protonated, $\lambda > 0.8$ deprotonated cutoffs).

## Workspace Layout
- `/Users/Spencer/Documents/scratch/omm_cph/openmm/` — OpenMM 8.7.0 fork (`build/` and `install/` inside)
- `/Users/Spencer/Documents/scratch/omm_cph/reference/gromacs-constantph/` — Read-only shallow clone of `https://gitlab.com/gromacs-constantph/constantph`
- `/Users/Spencer/Documents/scratch/omm_cph/.venv/` — Self-contained Python 3.13 environment (`swig 4.5.1`, `cython`, `numpy`, `scipy`, `pytest`, `setuptools`, `wheel`)
- `/Users/Spencer/Documents/scratch/omm_cph/docs/` — Design specs, equations, and handoff docs
- `/Users/Spencer/Documents/scratch/omm_cph/omm_cph/` — (Planned) Python workflow package & tests

## Roadmap & Current Status
- [~] **Step 1: Set up dev environment and OpenMM fork**
  - Done: Cloned `gromacs-constantph`, cloned `openmm` 8.7.0, created `.venv` with `swig`/`cython`/`numpy`/`scipy`/`pytest`, installed `doxygen 1.18.0`, configured CMake with Ninja.
  - In Progress: Baseline OpenMM build + install running (`openmm/build`).
- [ ] **Step 2: Design OpenMM CpHMD C++ architecture**
  - Done: Audited exact GROMACS C++ source code (`constant_ph.cpp`, `nbnxm`, `pme`, `pairs.cpp`).
  - In Progress: Inspecting OpenMM `NonbondedForce`, `Reference`, `CPU`, and `Common` GPU internals via `flash` subagents. Will write `docs/ARCHITECTURE.md`.
- [ ] **Step 3: Implement core CpHMD API and Reference platform**
- [ ] **Step 4: Verify Reference physics and finite-difference gradients**
- [ ] **Step 5: Implement CPU platform kernels**
- [ ] **Step 6: Implement Common GPU kernels (OpenCL, Metal, CUDA, HIP) + Colab/GCP CUDA test script**
- [ ] **Step 7: Build end-to-end Python workflow (`omm_cph`)**
- [ ] **Step 8: Run end-to-end validation and O(1) scaling benchmarks**

## Key Audited GROMACS C++ Details (Must Preserve in OpenMM)
Source: `reference/gromacs-constantph/gromacs-constantph/src/gromacs/applied_forces/constant_ph/constant_ph.cpp`
1. **Charge interpolation**:
   - Single-site: $q_a(\lambda) = (1-\lambda)q_a^{(A)} + \lambda q_a^{(B)}$, $\partial q_a/\partial \lambda = q_a^{(B)} - q_a^{(A)}$.
   - Multisite ($K$ states, $\sum_{k=1}^K \lambda_k = 1$): $q_a = \sum_{k=1}^K [(1-\lambda_k)q_a^{(A)} + \lambda_k q_a^{(B,k)}]$ (with $q_a^{(A)} = 0$ recommended).
   - Buffer ($M$ copies sharing $\lambda_{\text{buf}}$): total charge derivative $\Delta Q_{\text{buf}} = M \sum_a (q_a^{(B)} - q_a^{(A)})$; in `computeForces`, summed electrostatic derivative over $M$ copies is divided by $M$ before adding single-molecule `corr_dvdl`, and `inverseMass = M / m_lambda`.
2. **$V^{\text{pH}}(\lambda)$** is a **smooth logistic sigmoid** (NOT linear):
   - $\text{expArg} = -5\cdot st\cdot(\lambda - 2a)$ if $\text{p}K_a > \text{pH}$, else $-5\cdot st\cdot(\lambda - 1 + 2a)$.
   - $V^{\text{pH}}(\lambda) = \frac{k_B T_{\text{ref}} \ln(10)(\text{p}K_a - \text{pH})}{1 + \exp(\text{expArg})}$.
3. **$V^{\text{dwp}}(\lambda)$ + outer erf walls** with exact iterative solver `init_lambda_dwp(barrier)`:
   - Hardcoded $s=0.3, f=1000, e_1=2.185, e_{10}=1.645, \sigma_0=0.02, st=13.5, m \approx 0.201852$.
   - Reference unit test values: `barrier=0` $\Rightarrow k=0, d=0, a=0.0476433, b=-0.097055$; `barrier=5` $\Rightarrow a=0.0363033, b=0.00443207, k=3.18892, d=2.5$.
4. **$V^{\text{MM}}(\boldsymbol{\lambda})$**:
   - 1D: $\partial V^{\text{MM}}/\partial \lambda = -\sum_{j=0}^{N-1} c_j \lambda^{N-1-j}$ (highest degree first).
   - Multisite ($K$ states): pops last coordinate $\lambda_{K-1}$, evaluates $(K-1)$-D polynomial descending from total degree $d_{\max}$ to $0$, reverse-lexicographic monomial order.
5. **Electrostatic potential $\phi_i$**:
   - Direct-space Coulomb ($\text{erfc}(\beta r)/r$), exclusions ($-\text{erf}(\beta r)/r$), 1–4 pairs ($+f_{1-4}/r$), PME reciprocal B-spline potential gathering (**including $q_i=0$ atoms** — fixing GROMACS CUDA's `chargeCheck` bug!), and PME self-energy ($-2 f_{\text{el}} (\beta/\sqrt{\pi}) q_i$).
   - Note: OpenMM PME uses unshifted direct-space $\text{erfc}(\alpha r)/r$ (no `sh_ewald`), which simplifies direct-space $\phi_i$ and makes analytical $\partial V_{\text{elec}}/\partial \lambda$ match OpenMM's exact PME energy to machine precision!
6. **$\lambda$-dynamics integration**:
   - Leap-frog with mass $m_\lambda$ (typical `5.0`), Bussi collective V-rescale thermostat on $\lambda$ degrees of freedom ($N_f = N_\lambda - N_{\text{chg}} - N_{\text{ms}}$), linear constraint projection via precomputed inverse Gram matrix $A^{-1}$ for $\sum_{k \in \text{ms}} \lambda_k = 1$ and $\sum_i M_i \Delta Q_i \lambda_i = \text{const}$.
