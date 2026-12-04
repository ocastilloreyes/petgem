=====================
Numerical formulation
=====================

This page states the discretization implemented by the kernels. For the
derivation and for validation studies, see :doc:`publications`.

Frequency-domain CSEM forward problem
-------------------------------------
``fm.csem`` solves the frequency-domain CSEM problem for the **total** electric
field :math:`E` (default) or for the **secondary** field :math:`E - E_p` (see
`Secondary-field formulation`_), with a constant magnetic permeability :math:`\mu = \mu_0`
(``MU`` in ``include/constants.h``) and a diagonal conductivity tensor
:math:`\sigma = \mathrm{diag}(\sigma_x, \sigma_y, \sigma_z)`:

.. math::

   \nabla \times \nabla \times E \;-\; i\,\omega\,\mu\,\sigma\, E \;=\; F,

where :math:`\omega` is the angular frequency and :math:`F` the source term.
For CSEM, homogeneous Dirichlet boundary conditions :math:`n \times E = 0` are imposed on the domain
boundary (``PETGEM_BC_PEC`` in ``setupNedelecGrid``).

The field is discretized with **Nédélec (edge) vector finite elements** of
polynomial order 1 to 6 on an unstructured tetrahedral mesh. These
:math:`H(\mathrm{curl})`-conforming elements enforce tangential continuity
across faces. Discretization yields the complex-symmetric linear system

.. math::

   A\, e = b, \qquad A = K \;-\; i\,\omega\,\mu\, M_\sigma,

with

.. math::

   K_{ij} = \int_\Omega (\nabla \times N_i)\cdot(\nabla \times N_j)\,d\Omega,
   \qquad
   (M_\sigma)_{ij} = \int_\Omega N_i\cdot \sigma\, N_j\,d\Omega,

where :math:`N_i` are the vector basis functions. This is the operator
assembled by ``assembleMaxwellOperator`` (``src/assembly.c``). Because :math:`A` is
complex, **PETGEM** must be built against a PETSc configured with complex
scalars (see :doc:`install`).

Source term
***********
Each transmitter is a point electric dipole with moment
:math:`p = I\,L\,\hat{d}`, where :math:`I` is the current, :math:`L` the dipole
length, and :math:`\hat{d}` the unit direction obtained by rotating the axis by
the dip and azimuth angles. The dipole is located in its host cell, and the
right-hand side is formed by evaluating the basis functions at the dipole
position:

.. math::

   b_j = N_j(x_s)\cdot p .

Receiver responses are obtained by interpolating the solution :math:`e` at the
receiver positions. The magnetic components are recovered from
:math:`\nabla \times E`. The system is solved with PETSc (see :doc:`solver`).

Secondary-field formulation
***************************
With ``-csem_formulation secondary``, the field is split as
:math:`E = E_p + E_s`, where :math:`E_p` is the field of the same transmitters
in a background conductivity :math:`\sigma_b`. The secondary field satisfies

.. math::

   \nabla \times \nabla \times E_s \;-\; i\,\omega\,\mu\,\sigma\, E_s
   \;=\; i\,\omega\,\mu\,(\sigma - \sigma_b)\, E_p,

with :math:`n \times E_s = 0` on the boundary. The operator :math:`A` is that
of the total field, and the right-hand side is

.. math::

   b = i\,\omega\,\mu\, M_{\sigma - \sigma_b}\, e_p,

where :math:`M_{\sigma - \sigma_b}` is the mass matrix of
:math:`\sigma - \sigma_b`, non-zero only on the cells with
:math:`\sigma \neq \sigma_b`, and :math:`e_p` the Nédélec interpolant of
:math:`E_p` on those cells (``assembleCsemSecondaryRhs`` in
``src/csem_primary.c``). The receiver fields are the total fields

.. math::

   E = Q_E\, e_s + E_p, \qquad H = \frac{Q_H\, e_s}{i\,\omega\,\mu} + H_p,

with :math:`E_p` and :math:`H_p` evaluated at the receivers. The background
model (``-csem_primary``) is one of:

- ``layered``: horizontal layers, each with conductivity
  :math:`\mathrm{diag}(\sigma_h, \sigma_h, \sigma_v)`. :math:`E_p` and
  :math:`H_p` are computed in the wavenumber domain with the recursion of
  Hunziker et al. (2015) and the 201-point Hankel filter of Key (2009)
  (``src/csem_layered.c``). :math:`\sigma_b` of a cell is the layer at its
  centroid. :math:`e_p` takes the degrees of freedom of the interpolant of
  each cell. A degree of freedom shared by several cells takes their average.
  A receiver on a layer interface takes the layer of the cell that
  interpolates :math:`e_s` at it, so that the normal component of
  :math:`E_p` and :math:`Q_E\, e_s` belong to the same side.
- ``model``: one :math:`\sigma_b` per material on the same mesh.
  :math:`e_p` is the finite-element solution with :math:`\sigma_b`, so the
  secondary and total formulations give the same discrete total field.

Discrete gradient
*****************
Alongside :math:`K` and :math:`M_\sigma`, the assembly builds the **discrete
gradient matrix** :math:`G`, mapping the order-:math:`p` :math:`H^1` (nodal)
space into the order-:math:`p` Nédélec space, so that
:math:`\nabla \phi_k = \sum_i G_{ik} N_i` exactly and :math:`K G = 0`. This
matrix spans the curl-kernel of the Nédélec space. The discrete gradient matrix
is handed to the BDDC preconditioner (see :doc:`solver`) and is checked by
the test suite (the de Rham identity :math:`K_e G_e = 0` per cell).

Time-domain CSEM forward problem
--------------------------------
``fm.tdcsem`` follows the quasi-static approximation, in which the electric
field satisfies

.. math::

   \nabla \times \nabla \times E(t) + \mu\,\sigma\,\frac{\partial E}{\partial t}
   = -\mu\,\frac{\partial J_s}{\partial t},

with :math:`n \times E = 0` on the boundary and :math:`E(t_0)` the initial
field (zero, or the DC field of a step-off, see below). The same
Nédélec discretization gives :math:`K e + \mu M_\sigma\,\dot e = -\mu\,\dot b`,
with the dipole term :math:`b_j = N_j(x_s)\cdot p\,s(t)`, where :math:`s(t)`
is the normalized source waveform. With time step :math:`\Delta t`, each
step solves

.. math::

   \left(K + \frac{a_0\,\mu}{\Delta t} M_\sigma\right) e^{n}
   = -\frac{\mu}{\Delta t} M_\sigma \left(a_1 e^{n-1} + a_2 e^{n-2}\right)
     - \frac{\mu}{\Delta t}\left(a_0 s(t_n) + a_1 s(t_{n-1}) + a_2 s(t_{n-2})\right) b_p,
   \qquad b_{p,j} = N_j(x_s)\cdot p ,

with :math:`(a_0, a_1, a_2) = (3/2, -2, 1/2)` for the second-order backward
differentiation formula (BDF2, default) and :math:`(1, -1, 0)` for backward
Euler (``-tdcsem_scheme be``). Before the first step :math:`e` and :math:`s`
keep their initial values :math:`e(t_0)` and :math:`s(t_0)`.

:math:`K` and :math:`M_\sigma` are assembled once (``assembleMaxwellOperator``
and ``refillMassMatrix``). The operator is real. On a complex PETSc build the solution
has a zero imaginary part.

The time step is adapted by step doubling. After ``-tdcsem_atsd_steps`` steps
at :math:`\Delta t`, one step of :math:`2\Delta t` is compared with the two
steps of :math:`\Delta t` that cover the same interval. The doubling is
accepted when

.. math::

   \|e_{2\Delta t} - e_{\Delta t}\|_K \le r\,\|e(t + 2\Delta t) - e(t)\|_K,

with :math:`r` = ``-tdcsem_atsd_rtol`` and
:math:`\|x\|_K^2 = \sum_i x_i^T K x_i` over the sources. Gradient fields
are in the null space of :math:`K` and do not enter the test. The solution
carried forward is always the :math:`\Delta t` one. The BDF2 step of :math:`2\Delta t` uses :math:`e(t)`
and :math:`e(t - 2\Delta t)`. A rejected :math:`2\Delta t` operator is kept
for the next trial. After an accepted doubling, the replaced operator is
refilled with :math:`K + a_0\mu/(4\Delta t)\,M_\sigma` as the next trial.
At the receivers, :math:`E` is interpolated and
:math:`\partial B/\partial t = -\nabla\times E`.

Charge conservation
*******************
With the discrete gradient :math:`G` (:math:`K G = 0`), the semi-discrete
equation and a charge-free initial field give the discrete charge conservation

.. math::

   G^T \left(M_\sigma\, e(t) + s(t)\, b_p\right) = 0,

the discrete form of :math:`\nabla\cdot(\sigma E) = -\nabla\cdot J_s`.
:math:`G_i` is :math:`G` restricted to the interior nodes. The kernel reports
the residual :math:`\max_i \|G_i^T(M_\sigma e_i + s\,b_{p,i})\| / \|G_i^T b_{p,i}\|`
over the sources.

Step-off
********
When :math:`s(t_0) \neq 0`, the source is taken as steady before :math:`t_0`.
The DC field is curl-free, :math:`e(t_0) = G_i\,\phi`, and satisfies the
charge conservation above:

.. math::

   \left(G_i^T M_\sigma G_i\right)\phi = -s(t_0)\,G_i^T b_p ,

with :math:`\phi = 0` on the boundary nodes, factorized once (MUMPS Cholesky
by default) and solved for every source. The time stepping then starts with
:math:`e(t_0 - \Delta t) = e(t_0 - 2\Delta t) = e(t_0)`.

MT forward problem
------------------
``fm.mt`` solves the MT problem for the **total** electric field :math:`E`,
with the same equation, magnetic permeability and conductivity tensor as the
frequency-domain CSEM problem, following `Castillo-Reyes et al. (2022)`_.
There is no source in the domain (:math:`F = 0`). The excitation enters
through a natural boundary condition. With the bilinear form of the operator
of the frequency-domain CSEM problem,

.. math::

   a(E, v) = \int_\Omega (\nabla\times v)\cdot(\nabla\times E)
             - i\,\omega\,\mu\,\sigma\, v\cdot E \, d\Omega,
   \qquad
   l(v) = -i\,\omega\,\mu \int_\Gamma v\cdot\left(n\times\hat{H}\right) d\Gamma,

the total field solves :math:`a(E, v) = l(v)` for all test functions, with no
constrained boundary DOFs (``PETGEM_BC_NATURAL``). The matrix is the same
:math:`A` assembled by ``assembleMaxwellOperator``. The right-hand side is the
boundary integral, assembled by ``assembleMtBoundaryRhs`` (``src/mt.c``) with a
triangle quadrature on every boundary face.

The domain is an axis-aligned box with faces :math:`\Gamma_1` (top) to
:math:`\Gamma_6` (bottom). The imposed field is
:math:`\hat{H} = (0, H(z), 0)` for the x-polarization and
:math:`\hat{H} = (H(z), 0, 0)` for the y-polarization; both are solved together
as two right-hand sides. :math:`H(z)` is the solution of a 1D problem on the
conductivity profile :math:`\sigma(z)` of the lateral faces, with
:math:`H(z_{\max}) = 1` and :math:`H(z_{\min}) = 0`:

.. math::

   H'' + i\,\omega\,\mu\,\sigma(z)\, H = 0
   \quad (\texttt{-mt\_1d\_equation paper}), \qquad
   (\rho H')' + i\,\omega\,\mu\, H = 0, \;\; \rho = 1/\sigma
   \quad\text{(default)}.

Both are solved with linear finite elements, with nodes at every interface of
the profile. Within a layer the two equations coincide. They differ in the
interface condition (:math:`H'` continuous, or :math:`\rho H'` continuous) and
therefore in the air, where the second gives the nearly constant magnetic field
of a plane wave. For a 1D model the second equation makes the boundary data
exact on the lateral and top faces, so the response does not depend on the
lateral extent of the box (the bottom must still be deep enough for
:math:`H(z_{\min}) = 0`). The first needs boundaries several skin depths away
from the survey, as studied by `Castillo-Reyes et al. (2022)`_.

At each receiver, :math:`E` and :math:`H = \nabla\times E/(i\omega\mu)` of
both polarizations give the impedance tensor and the tipper,

.. math::

   Z = \begin{pmatrix} E_x^{(1)} & E_x^{(2)} \\ E_y^{(1)} & E_y^{(2)} \end{pmatrix}
       \begin{pmatrix} H_x^{(1)} & H_x^{(2)} \\ H_y^{(1)} & H_y^{(2)} \end{pmatrix}^{-1},
   \qquad
   T = \begin{pmatrix} H_z^{(1)} & H_z^{(2)} \end{pmatrix}
       \begin{pmatrix} H_x^{(1)} & H_x^{(2)} \\ H_y^{(1)} & H_y^{(2)} \end{pmatrix}^{-1},

and the apparent resistivity and phase
:math:`\rho_{ij} = |Z_{ij}|^2/(\omega\mu)`,
:math:`\phi_{ij} = \mathrm{atan2}(\mathrm{Im}\,Z_{ij}, \mathrm{Re}\,Z_{ij})`
in degrees. With the :math:`e^{-i\omega t}` convention and :math:`z` up, a
half-space gives :math:`\phi_{xy} = 135^\circ` and :math:`\phi_{yx} = -45^\circ`;
references in the first-quadrant convention use
:math:`\mathrm{mod}(-\phi, 180^\circ)`.

Frequency-domain CSEM inverse problem
-------------------------------------
``im.csem`` inverts for the log-resistivity of every cell. The unknown
:math:`x` has one value per cell and gives the model

.. math::

   \log\rho = \log\rho_0 + S^2 x,

where :math:`\rho_0` is the starting model and :math:`S` the neighbor
smoother: on a free cell, the average over the cells that share a vertex with
it, with weights :math:`1/d` (:math:`d` the distance between centroids) and
no self-weight. On a fixed cell, the identity. The neighbors of a free cell
include the fixed cells, which keep :math:`x = 0`. The objective is

.. math::

   \Phi(x) = \frac{1}{N_d}\sum_{c,f,r} \left|w_{cfr}\left(d^{\mathrm{obs}}_{cfr} - d_{cfr}(x)\right)\right|^2
            + \frac{\lambda}{N}\,\|x\|^2,
   \qquad w_{cfr} = \frac{1}{\epsilon\,|d^{\mathrm{obs}}_{cfr}|},

where :math:`c` runs over the fitted components (``-im_data_components``),
:math:`f` over the frequencies, :math:`r` over the receivers,
:math:`N_d` counts the real and imaginary parts of the data that are not
missing,
:math:`N` is the number of cells, :math:`\epsilon` the relative data error
(``-im_error_level``) and :math:`\lambda` the Tikhonov weight
(``-im_lambda``). The regularization term penalizes departure from the
starting model; with :math:`S^2` it is the model covariance of a smoothness
prior, :math:`\|x\|^2 = (\log\rho - \log\rho_0)^T C^{-1}(\log\rho - \log\rho_0)`
with :math:`C = S^2 (S^2)^T` (`Egbert and Kelbert (2012)`_).

The predicted data are field components at the receivers,
:math:`E_i = Q_{E_i} e` and :math:`H_j = Q_{H_j} e / (i\omega\mu)`, or their
ratio :math:`Z_{ij} = E_i/H_j`, with :math:`Q` the receiver interpolation
operators and :math:`e` the solution. The adjoint source of a ratio is

.. math::

   J^T a = Q_{E_i}^T \frac{a}{H_j} - Q_{H_j}^T \frac{a\,E_i}{i\omega\mu\,H_j^2},
   \qquad a = w^2\,\overline{\left(d^{\mathrm{obs}} - Z_{ij}\right)},

and the sources of all fitted components add up.

The gradient is computed with the **adjoint-state method**: one forward and
one adjoint solve per frequency, whatever the number of components, without
forming the Jacobian. It gives :math:`g = \partial\Phi_d/\partial\log\rho`,
the derivative of the data term with respect to the model, and the
derivative with respect to :math:`x` is :math:`(S^2)^T g`. With
:math:`S = D^{-1}W` on the free cells, :math:`W` the symmetric weights
:math:`1/d` and :math:`D` their row sums, :math:`(S^2)^T = D\,S^2 D^{-1}`,
so the transpose costs two sweeps of :math:`S`. The model is updated with **limited-memory BFGS
(L-BFGS)** (``-im_lbfgs_memory``, ``-im_max_iter``), and the cells of fixed
materials are excluded from the update. Options are listed in
:doc:`inverse_modeling`.

With ``-csem_formulation secondary``, :math:`e_p` is computed once on the
cells of the free materials and on the cells with
:math:`\sigma \neq \sigma_b` of the starting model, and the right-hand side
:math:`b(\sigma)` is reassembled for every model. Because
:math:`\partial b / \partial \sigma_e = i\omega\mu\, M_e\, e_p`, the
gradient has the form of the total-field gradient with :math:`e` replaced by
:math:`e_s + e_p`.

MT inverse problem
------------------
``im.mt`` minimizes the objective of ``im.csem`` with the transfer functions
:math:`Z` and :math:`T` of the ``fm.mt`` problem as data and
:math:`w = 1/s`, :math:`s` the standard error of each datum (see
:doc:`mt_inverse_modeling`). Each frequency has two solutions
:math:`e^{(1)}, e^{(2)}`, one per polarization, and every transfer function
depends on both. With
:math:`H^{-1} = \begin{pmatrix} H_x^{(1)} & H_x^{(2)} \\ H_y^{(1)} & H_y^{(2)} \end{pmatrix}^{-1}`,
the derivatives with respect to the fields of polarization :math:`p` are

.. math::

   \frac{\partial Z_{ij}}{\partial E_k^{(p)}} = \delta_{ik}\,(H^{-1})_{pj},
   \qquad
   \frac{\partial Z_{ij}}{\partial H_k^{(p)}} = -Z_{ik}\,(H^{-1})_{pj},
   \qquad
   \frac{\partial T_{zj}}{\partial H_z^{(p)}} = (H^{-1})_{pj},
   \qquad
   \frac{\partial T_{zj}}{\partial H_k^{(p)}} = -T_{zk}\,(H^{-1})_{pj},

with :math:`k \in \{x, y\}`, so :math:`dZ = (dE - Z\,dH)\,H^{-1}` and
:math:`dT = (dH_z - T\,dH)\,H^{-1}`. The adjoint source of polarization
:math:`p` adds :math:`a\,\partial d/\partial E^{(p)}` through
:math:`Q_E^T` and :math:`a\,\partial d/\partial H^{(p)}/(i\omega\mu)` through
:math:`Q_H^T`. The two adjoint systems share the operator of the forward
systems and are solved together. Each frequency adds to the gradient of cell
:math:`e` the sum over both polarizations

.. math::

   \sum_{p=1}^{2} \mathrm{Re}\left(-2\,i\omega\mu\;\lambda^{(p)T} M_e\, e^{(p)}\right),

with :math:`\lambda^{(p)}` the adjoint solution of polarization :math:`p`
and :math:`M_e` the unit-conductivity mass matrix of cell :math:`e`, the
term of ``im.csem`` with one right-hand side. The boundary right-hand
side depends on the conductivity of the cells on
:math:`\Gamma_2`-:math:`\Gamma_6`; these cells are fixed, so it does not
depend on the free cells.

Verification
------------
The discretization is verified by a **method of manufactured solutions** (MMS)
program, ``build/mms`` (``make mms``, source in ``tests/mms/``), which runs the
fm.csem discretization on a manufactured problem. On the cube :math:`\Omega = [0,L]^3` with
:math:`k = m\pi/L` the exact field is a Hodge split of a solenoidal and a
gradient part,

.. math::

   E^*(x) = a\,S(x) + b\,G(x), \qquad
   S = \begin{pmatrix}\sin ky \sin kz\\ \sin kz \sin kx\\ \sin kx \sin ky\end{pmatrix},
   \qquad G = \frac{\nabla\!\left(\sin kx \sin ky \sin kz\right)}{k},

which satisfies :math:`\nabla\times\nabla\times S = 2k^2 S`,
:math:`\nabla\times G = 0` and :math:`n \times E^* = 0` on
:math:`\partial\Omega` for every integer :math:`m`.
:math:`\nabla\times\nabla\times` annihilates :math:`G`, so the gradient part
is controlled by the mass term alone. The manufactured forcing consistent with
the assembled operator is, per component,

.. math::

   f^*_d = a\left(2k^2 - i\,\omega\,\mu_0\,\sigma_d\right) S_d
           - i\,\omega\,\mu_0\,\sigma_d\,b\,G_d .

The program assembles a volumetric right-hand side from
:math:`f^*` instead of a dipole, and reports relative :math:`L^2` and **energy**
errors against :math:`E^*`, the energy norm being the one the operator induces,

.. math::

   |||v|||^2 = \|\nabla\times v\|_{L^2}^2
               + \omega\mu_0\!\int_\Omega (\sigma v)\cdot\bar v .

Both converge as :math:`O(h^p)` for the first-kind Nédélec family of degree
:math:`p`, and as :math:`O(N_{\mathrm{dof}}^{-p/3})` against the unknown count.
``-mms_diagnostics`` adds error norms recomputed under an over-integrated
quadrature rule, and ``-mms_drop_mass`` runs a negative control in which the
forcing is incomplete and the error does not converge.

The definitions live in ``tests/mms/mms.h``. See :doc:`testing`.

.. _Castillo-Reyes et al. (2022): https://doi.org/10.1016/j.cageo.2021.105030
.. _Cai et al. (2017): https://doi.org/10.1016/j.jappgeo.2017.08.005
.. _Egbert and Kelbert (2012): https://doi.org/10.1111/j.1365-246X.2011.05347.x
