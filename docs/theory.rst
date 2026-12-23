Theory and Mathematical Formulation
===================================

This document specifies the mathematical formulation of continuous constant-pH
molecular dynamics (CpHMD) implemented in ``ConstantPHForce``, following
Aho et al. (*J. Chem. Theory Comput.* 2022) and Buslaev et al.
(*J. Chem. Theory Comput.* 2022).

Units and physical constants
----------------------------

All quantities use OpenMM native units:

- **Energy:** :math:`\mathrm{kJ\,mol^{-1}}`
- **Length:** :math:`\mathrm{nm}`
- **Time:** :math:`\mathrm{ps}`
- **Charge:** elementary charge :math:`e`
- **Temperature:** :math:`\mathrm{K}`
- **Fictitious :math:`\lambda` mass:**
  :math:`m_\lambda` in :math:`\mathrm{kJ\,mol^{-1}\,ps^2}`, so velocities
  :math:`v_\lambda` have units of :math:`\mathrm{ps}^{-1}` and kinetic energy
  :math:`\frac{1}{2} m_\lambda v_\lambda^2` has units of
  :math:`\mathrm{kJ\,mol^{-1}}`.
- **Boltzmann constant:**
  :math:`k_B = 8.31446261815324 \times 10^{-3}\ \mathrm{kJ\,mol^{-1}\,K^{-1}}`
- **Coulomb constant:**
  :math:`f_{\mathrm{el}} = \frac{1}{4\pi\varepsilon_0} = 138.93545764\ \mathrm{kJ\,mol^{-1}\,nm\,e^{-2}}`

Charge interpolation
--------------------

Single-site two-state titration (:math:`K = 1`)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A single-site titratable group has one continuous coordinate
:math:`\lambda \in [0, 1]` that interpolates linearly between reference state
:math:`A` (charges :math:`q_a^{(0)}`) and state :math:`B` (charges
:math:`q_a^{(1)}`) for each atom :math:`a` in the site:

.. math::

   q_a(\lambda) = (1 - \lambda)\,q_a^{(0)} + \lambda\,q_a^{(1)},
   \qquad
   \frac{\partial q_a}{\partial \lambda} = q_a^{(1)} - q_a^{(0)} \equiv \Delta q_a.

By convention, :math:`\lambda = 0` represents the protonated state and
:math:`\lambda = 1` represents the deprotonated state.

Multisite titration (:math:`K > 1`)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A multisite group (such as three-state histidine with states ``HSP``, ``HSD``,
and ``HSE``) has :math:`K` coordinates
:math:`\boldsymbol{\lambda} = (\lambda_0, \dots, \lambda_{K-1})` subject to the
simplex constraint :math:`\sum_{k=0}^{K-1} \lambda_k = 1`:

.. math::

   q_a(\boldsymbol{\lambda}) = \sum_{k=0}^{K-1} \left[
     (1 - \lambda_k)\,q_a^{(0)} + \lambda_k\,q_a^{(k+1)}
   \right],
   \qquad
   \frac{\partial q_a}{\partial \lambda_k} = q_a^{(k+1)} - q_a^{(0)} \equiv \Delta q_{a,k}.

Setting the common reference baseline to :math:`q_a^{(0)} = 0` simplifies this
to :math:`q_a(\boldsymbol{\lambda}) = \sum_{k=0}^{K-1} \lambda_k\,q_a^{(k+1)}`
while keeping each unconstrained gradient independent prior to simplex
projection.

Charge-neutralizing buffer particles (``BUF``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To preserve zero net system charge (:math:`Q_{\mathrm{tot}} = 0`) under particle
mesh Ewald (PME) electrostatics, :math:`M \ge 1` identical buffer particles
share a single collective coordinate :math:`\lambda_{\mathrm{buf}}`. Each buffer
particle titrates over :math:`q_{\mathrm{buf}}(\lambda_{\mathrm{buf}}) \in [-0.5, +0.5]\,e`
(:math:`q^{(0)} = -0.5\,e`, :math:`q^{(1)} = +0.5\,e`, :math:`\Delta q = +1.0\,e`):

.. math::

   Q_{\mathrm{buf}}(\lambda_{\mathrm{buf}}) = M \sum_{a \in \mathrm{copy}} q_a(\lambda_{\mathrm{buf}}),
   \qquad
   \Delta Q_{\mathrm{buf}} = M \sum_{a \in \mathrm{copy}} \left(q_a^{(1)} - q_a^{(0)}\right).

The electrostatic derivative sums over all :math:`M` copies, and the buffer
calibration potential scales by :math:`M` so extended-Lagrangian dynamics remain
strictly conservative:

.. math::

   \frac{\partial V_{\mathrm{elec}}}{\partial \lambda_{\mathrm{buf}}}
   = \sum_{m=0}^{M-1} \sum_{a \in \mathrm{copy}} \phi_{m,a}\,\Delta q_a,
   \qquad
   V_{\mathrm{buf}}^{\mathrm{MM}}(\lambda_{\mathrm{buf}})
   = M\,V_{\mathrm{single}}^{\mathrm{MM}}(\lambda_{\mathrm{buf}}).

Buffer sites have :math:`V^{\mathrm{pH}} \equiv 0` and
:math:`V^{\mathrm{dwp}} \equiv 0`.

Lambda-space potentials
-----------------------

The total extended-system potential energy is

.. math::

   V_{\mathrm{tot}}(\mathbf{r}, \boldsymbol{\lambda})
   = V_{\mathrm{phys}}(\mathbf{r}, \mathbf{q}(\boldsymbol{\lambda}))
   + V^{\mathrm{MM}}(\boldsymbol{\lambda})
   + V^{\mathrm{pH}}(\boldsymbol{\lambda})
   + V^{\mathrm{dwp}}(\boldsymbol{\lambda}),

where :math:`V^{\mathrm{MM}}` cancels the force-field deprotonation free energy
of the model compound in water, :math:`V^{\mathrm{pH}}` applies the solution
chemical potential at target pH, and :math:`V^{\mathrm{dwp}}` stabilizes
physical end states (:math:`\lambda \approx 0, 1`) and confines :math:`\lambda`
within :math:`[0, 1]`.

Calibration polynomial :math:`V^{\mathrm{MM}}(\boldsymbol{\lambda})`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a two-state site (:math:`K = 1`) with polynomial coefficients
:math:`[c_0, c_1, \dots, c_{N-1}]` ordered from highest degree :math:`N - 1`
down to :math:`0`:

.. math::

   \frac{\partial V^{\mathrm{MM}}}{\partial \lambda}
   = -\sum_{j=0}^{N-1} c_j\,\lambda^{N-1-j},
   \qquad
   V^{\mathrm{MM}}(\lambda)
   = -\sum_{j=0}^{N-1} c_j\,\frac{\lambda^{N-j}}{N-j}.

Because :math:`c_j` fits :math:`\langle \partial V_{\mathrm{elec}} / \partial \lambda \rangle_{\mathrm{TI}}`,
the minus sign cancels the model compound's intrinsic electrostatic free energy.

For a :math:`K`-state multisite residue (:math:`K > 1`), the last coordinate is
eliminated via :math:`\lambda_{K-1} = 1 - \sum_{i=0}^{K-2} \lambda_i`, leaving
:math:`n_{\mathrm{vars}} = K - 1` independent variables
:math:`\boldsymbol{\lambda}' = (\lambda_0, \dots, \lambda_{K-2})`. Homogeneous
monomials :math:`P_j(\boldsymbol{\lambda}')` are ordered from total degree
:math:`d_{\max}` down to :math:`0` in reverse-lexicographic order. For example,
when :math:`K = 3` (:math:`n_{\mathrm{vars}} = 2`) and :math:`d_{\max} = 3`:

- :math:`p = 3`: :math:`\lambda_0^3,\; \lambda_0^2\lambda_1,\; \lambda_0\lambda_1^2,\; \lambda_1^3`
- :math:`p = 2`: :math:`\lambda_0^2,\; \lambda_0\lambda_1,\; \lambda_1^2`
- :math:`p = 1`: :math:`\lambda_0,\; \lambda_1`
- :math:`p = 0`: :math:`1`

Each coordinate :math:`k \in \{0, \dots, K-1\}` has force

.. math::

   \frac{\partial V^{\mathrm{MM}}}{\partial \lambda_k}
   = -\sum_j c_{k,j}\,P_j(\boldsymbol{\lambda}').

The scalar multisite energy :math:`V^{\mathrm{MM}}(\boldsymbol{\lambda}')` is
evaluated via Euler's homogeneous ray line integral so cross terms are never
double-counted.

Smooth logistic pH potential :math:`V^{\mathrm{pH}}(\lambda)`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Using the double-well parameters :math:`s_t` and :math:`a` produced by
``ConstantPHForce::computeDwpParameters(barrier)``, define

.. math::

   u(\lambda) = \begin{cases}
     -5\,s_t\,(\lambda - 2a), & \mathrm{p}K_a > \mathrm{pH}, \\
     -5\,s_t\,(\lambda - 1 + 2a), & \mathrm{p}K_a \le \mathrm{pH},
   \end{cases}

and prefactor :math:`\Delta G_{\mathrm{pH}} = k_B T \ln(10)\,(\mathrm{p}K_a - \mathrm{pH})`.
Then

.. math::

   V^{\mathrm{pH}}(\lambda)
   = \frac{\Delta G_{\mathrm{pH}}}{1 + e^{u(\lambda)}},
   \qquad
   \frac{dV^{\mathrm{pH}}}{d\lambda}
   = 5\,s_t\,\Delta G_{\mathrm{pH}}\,\frac{e^{u(\lambda)}}{\left(1 + e^{u(\lambda)}\right)^2}.

When :math:`u(\lambda) > 5`, both expressions are rewritten in terms of
:math:`e^{-u(\lambda)}` to prevent floating-point overflow. Shifting the sigmoid
by :math:`2a` or :math:`1 - 2a` keeps the gradient flat inside the physical well
minima so extreme pH values do not push :math:`\lambda` outside :math:`[0, 1]`.

Double-well and outer-wall potential :math:`V^{\mathrm{dwp}}(\lambda)`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Parameterized by the 10-element vector
:math:`[s, f, e_1, e_{10}, s_t, m, a, b, k, d]`, the double-well potential with
error-function outer walls is

.. math::

   V^{\mathrm{dwp}}(\lambda)
   = -k\left[
       \exp\!\left(-\frac{(\lambda - 1 - b)^2}{2a^2}\right)
     + \exp\!\left(-\frac{(\lambda + b)^2}{2a^2}\right)
     \right]
   + d\,\exp\!\left(-\frac{(\lambda - 0.5)^2}{2s^2}\right)
   + \frac{f}{2}\left[
       2 + \mathrm{erf}\!\big(s_t(\lambda - 1 - m)\big)
         - \mathrm{erf}\!\big(s_t(\lambda + m)\big)
     \right],

with derivative

.. math::

   \begin{aligned}
   \frac{dV^{\mathrm{dwp}}}{d\lambda}
   &= \frac{k}{a^2}\left[
        (\lambda - 1 - b)\exp\!\left(-\frac{(\lambda - 1 - b)^2}{2a^2}\right)
      + (\lambda + b)\exp\!\left(-\frac{(\lambda + b)^2}{2a^2}\right)
      \right] \\
   &\quad - \frac{d}{s^2}(\lambda - 0.5)\exp\!\left(-\frac{(\lambda - 0.5)^2}{2s^2}\right) \\
   &\quad + \frac{f\,s_t}{\sqrt{\pi}}\left[
        \exp\!\left(-s_t^2(\lambda - 1 - m)^2\right)
      - \exp\!\left(-s_t^2(\lambda + m)^2\right)
      \right].
   \end{aligned}

``ConstantPHForce::computeDwpParameters(barrier)`` fixes
:math:`s = 0.3`, :math:`f = 1000.0`, :math:`e_1 = 2.185`, :math:`e_{10} = 1.645`,
:math:`\sigma_0 = 0.02`, :math:`s_t = (e_1 - e_{10}) / (2\sigma_0) = 13.5`, and
:math:`m = 2\sigma_0 (2e_1 - e_{10}) / (e_1 - e_{10}) \approx 0.201852`, then
iteratively solves for :math:`(a, b, k, d)` so the well minimum equals
:math:`-\mathrm{barrier}/2` with Boltzmann-weighted center :math:`x_0 \approx 0`
and width :math:`\sigma \approx \sigma_0`. When ``barrier < 0.45`` kJ/mol,
:math:`k` and :math:`d` are set to zero, retaining only the outer error-function
walls.

Electrostatic potential decomposition
-------------------------------------

By the chain rule, the electrostatic force on coordinate :math:`\lambda_k` is

.. math::

   \frac{\partial V_{\mathrm{elec}}}{\partial \lambda_k}
   = \sum_{a \in \mathrm{site}(k)} \phi_a\,\frac{\partial q_a}{\partial \lambda_k},
   \qquad
   \phi_a \equiv \frac{\partial V_{\mathrm{elec}}}{\partial q_a}.

Because OpenMM's ``NonbondedForce`` uses unshifted Ewald/PME direct-space
interactions and includes an explicit neutralizing plasma term when
:math:`Q_{\mathrm{tot}} \ne 0`, :math:`\phi_i` decomposes into five exact terms
matching finite differences of OpenMM's potential energy:

1. **Direct-space pairwise interactions** (:math:`j \ne i`, not excluded,
   :math:`r_{ij} < r_c`):

   - *PME / Ewald:*

     .. math::

        \phi_i^{\mathrm{dir}} = f_{\mathrm{el}} \sum_{j} q_j\,\frac{\mathrm{erfc}(\alpha r_{ij})}{r_{ij}}.

   - *Reaction field (``CutoffPeriodic`` and ``CutoffNonPeriodic``):*

     .. math::

        \phi_i^{\mathrm{dir}} = f_{\mathrm{el}} \sum_{j} q_j\left(\frac{1}{r_{ij}} + k_{\mathrm{rf}}\,r_{ij}^2 - c_{\mathrm{rf}}\right).

   - *No cutoff (``NoCutoff``):*

     .. math::

        \phi_i^{\mathrm{dir}} = f_{\mathrm{el}} \sum_{j} \frac{q_j}{r_{ij}}.

2. **PME / Ewald exclusions** (all excluded pairs :math:`(i, j)`, including 1--2,
   1--3, and 1--4):

   .. math::

      \phi_i^{\mathrm{excl}} = -f_{\mathrm{el}} \sum_{j \in \mathrm{excl}(i)} q_j
      \begin{cases}
        \dfrac{\mathrm{erf}(\alpha r_{ij})}{r_{ij}}, & \alpha r_{ij} > 10^{-6}, \\[8pt]
        \dfrac{2\alpha}{\sqrt{\pi}}, & \alpha r_{ij} \le 10^{-6}.
      \end{cases}

3. **Dynamic scaled 1--4 exceptions:** For each pair :math:`(i, j)` registered
   with scaling factor :math:`s_{14}`, ``NonbondedForce`` stores
   :math:`\mathrm{chargeProd} = s_{14}\,q_i(\boldsymbol{\lambda})\,q_j(\boldsymbol{\lambda})`,
   giving

   .. math::

      \phi_i^{14} = f_{\mathrm{el}} \sum_{j \in \mathrm{14}(i)} \frac{s_{14}\,q_j}{r_{ij}}.

4. **PME reciprocal-space B-spline gather:** Contracting the B-spline weights
   :math:`\theta_x, \theta_y, \theta_z` against the convolved reciprocal grid
   :math:`\Phi_{\mathrm{grid}}` gives

   .. math::

      \phi_i^{\mathrm{rec}} = f_{\mathrm{el}} \sum_{i_x, i_y, i_z = 0}^{P-1}
      \theta_x(i_x)\,\theta_y(i_y)\,\theta_z(i_z)\,\Phi_{\mathrm{grid}}(i_x, i_y, i_z).

   This gather executes for every titratable atom even when :math:`q_i = 0` (for
   example, dummy hydrogens in the deprotonated state).

5. **PME self-energy and neutralizing plasma:** Differentiating
   :math:`V_{\mathrm{self}} = -f_{\mathrm{el}} \frac{\alpha}{\sqrt{\pi}} \sum_i q_i^2`
   and :math:`V_{\mathrm{plasma}} = -\frac{Q_{\mathrm{tot}}^2}{8\varepsilon_0 V \alpha^2}`
   with respect to :math:`q_i` yields

   .. math::

      \phi_i^{\mathrm{self}} = -2 f_{\mathrm{el}}\,\frac{\alpha}{\sqrt{\pi}}\,q_i,
      \qquad
      \phi_i^{\mathrm{plasma}} = -\frac{\pi\,f_{\mathrm{el}}\,Q_{\mathrm{tot}}}{V \alpha^2},

   where :math:`V = \det(\mathbf{h})` is the periodic box volume.

Extended-Lagrangian integration, thermostat, and constraints
------------------------------------------------------------

At the end of each molecular dynamics step (when ``calibrationMode`` is
``false``), ``ConstantPHForce`` executes four substeps:

Leap-frog integration
~~~~~~~~~~~~~~~~~~~~~

For each coordinate :math:`i \in \{0, \dots, N_\lambda - 1\}` with buffer
multiplier :math:`M_i \ge 1` (:math:`M_i = 1` for regular sites):

.. math::

   v_i \leftarrow v_i - \frac{M_i}{m_\lambda}\,f_i\,\Delta t,
   \qquad
   \lambda_i^{\mathrm{old}} = \lambda_i,
   \qquad
   \lambda_i \leftarrow \lambda_i + v_i\,\Delta t,

where

.. math::

   f_i = \frac{1}{M_i}\left(
     \frac{\partial V_{\mathrm{elec}}}{\partial \lambda_i}
     + \frac{\partial V^{\mathrm{MM}}}{\partial \lambda_i}
   \right)
   + \frac{\partial V^{\mathrm{pH}}}{\partial \lambda_i}
   + \frac{\partial V^{\mathrm{dwp}}}{\partial \lambda_i}.

Collective Bussi velocity-rescaling thermostat
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When :math:`\tau > 0`, the total :math:`\lambda` kinetic energy is
:math:`E_{\mathrm{kin}} = \frac{1}{2} \sum_{i=0}^{N_\lambda - 1} m_\lambda v_i^2`
with effective degrees of freedom :math:`N_f = N_\lambda - N_{\mathrm{ms}} - N_{\mathrm{chg}}`,
where :math:`N_{\mathrm{ms}}` is the number of active multisite simplex
constraints and :math:`N_{\mathrm{chg}}` is the number of active
charge-neutrality constraint groups. If :math:`N_f > 0` and
:math:`E_{\mathrm{kin}} > 0`, let :math:`c = e^{-\Delta t / \tau}` and
:math:`E_{\mathrm{kin,ref}} = \frac{1}{2} N_f k_B T`. Drawing
:math:`r_1, \dots, r_{N_f} \sim \mathcal{N}(0, 1)` and setting
:math:`S = \sum_{j=2}^{N_f} r_j^2`:

.. math::

   E_{\mathrm{kin,new}}
   = E_{\mathrm{kin}}
   + (1 - c)\left(E_{\mathrm{kin,ref}}\,\frac{r_1^2 + S}{N_f} - E_{\mathrm{kin}}\right)
   + 2 r_1 \sqrt{E_{\mathrm{kin,ref}}\,E_{\mathrm{kin}}\,\frac{1 - c}{N_f}\,c}.

Velocities and updated positions are rescaled by
:math:`\alpha = \sqrt{\max(E_{\mathrm{kin,new}}, 0) / E_{\mathrm{kin}}}`:

.. math::

   v_i \leftarrow \alpha\,v_i,
   \qquad
   \lambda_i \leftarrow \lambda_i^{\mathrm{old}} + v_i\,\Delta t.

Linear Gram-inverse constraint projection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Active simplex and charge-neutrality constraints form a linear system
:math:`\mathbf{C}\boldsymbol{\lambda} = \mathbf{C}_0`:

- **Multisite simplex rows:** :math:`C_{r,k} = 1` for :math:`k \in \mathrm{site}(r)`
  with :math:`C_{0,r} = 1`.
- **Charge-neutrality rows:** One row per non-negative ``chargeConstraintGroup``
  :math:`g` with
  :math:`C_{r,k} = M_k \sum_a \left(q_a^{(B,k)} - q_a^{(0)}\right)` and
  :math:`C_{0,r} = \sum_{k \in g} C_{r,k}\,\lambda_k(0)`.

The Gram matrix :math:`\mathbf{A} = \mathbf{C}\mathbf{C}^\top` is inverted once
at initialization. At each step, constraints are projected as

.. math::

   \boldsymbol{\mu} = \mathbf{A}^{-1}\big(\mathbf{C}\boldsymbol{\lambda} - \mathbf{C}_0\big),
   \qquad
   \boldsymbol{\lambda} \leftarrow \boldsymbol{\lambda} - \mathbf{C}^\top \boldsymbol{\mu},
   \qquad
   v_i = \frac{\lambda_i - \lambda_i^{\mathrm{old}}}{\Delta t}.

Bounds check and charge scatter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When ``checkLambdaBounds`` is enabled, every coordinate is verified to satisfy
:math:`-0.15 < \lambda_i < 1.15`. Updated atomic charges
:math:`q_a(\boldsymbol{\lambda})` and scaled 1--4 exception charge products
:math:`s_{14}\,q_i(\boldsymbol{\lambda})\,q_j(\boldsymbol{\lambda})` are then
scattered into ``NonbondedForce``.
