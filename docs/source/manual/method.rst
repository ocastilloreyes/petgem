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
:math:`\nabla \times E`. A source or receiver on a face, edge or vertex
belongs to the cell with the lowest centroid among the cells that contain
it, compared by :math:`z`, then :math:`y`, then :math:`x` (the lower side of
a horizontal interface). The choice does not depend on the number of
processes. The system is solved with PETSc (see :doc:`solver`).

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
constrained boundary dofs (``PETGEM_BC_NATURAL``). The matrix is the same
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

   (\rho H')' + i\,\omega\,\mu\, H = 0, \qquad \rho = 1/\sigma.

It is solved with linear finite elements, with nodes at every interface of the
profile and an element size equal to the smallest 3D edge length of each layer
divided by 10 (``MT_1D_REFINE``). :math:`\rho H'` is continuous at the
interfaces, and in the air :math:`H` is the nearly constant magnetic field of a
plane wave. For a 1D model the boundary data are exact on the lateral and top
faces, so the response does not depend on the lateral extent of the box (the
bottom must still be deep enough for :math:`H(z_{\min}) = 0`).
`Castillo-Reyes et al. (2022)`_, Eq. (11), use
:math:`H'' + i\omega\mu\sigma H = 0`, with :math:`H'` continuous at the
interfaces, which needs boundaries several skin depths away from the survey.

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
:math:`x` has one value per cell (two with ``-im_anisotropy vti``, below) and
gives the model

.. math::

   \log\rho = \log\rho_0 + S^2 x,

where :math:`\rho_0` is the starting model and :math:`S` the neighbor
smoother: on a free cell, the average over the cells that share a vertex with
it, with weights :math:`1/d` (:math:`d` the distance between centroids) and
no self-weight. On a fixed cell, the identity. The neighbors of a free cell
include the fixed cells, which keep :math:`x = 0`.

With ``-im_anisotropy vti`` the model is transversely isotropic with a
vertical symmetry axis: :math:`x = (x_h, x_v)` has two values per cell,

.. math::

   \log\rho_h = \log\rho_{h,0} + S^2 x_h, \qquad \log\rho_v = \log\rho_{v,0} + S^2 x_v,

with :math:`\sigma_x = \sigma_y = 1/\rho_h` and :math:`\sigma_z = 1/\rho_v`,
and the starting model must have :math:`\sigma_x = \sigma_y`. The isotropic
model needs :math:`\sigma_x = \sigma_y = \sigma_z`. The objective is

.. math::

   \Phi(x) = \frac{1}{N_d}\sum_{c,f,r} \rho\left(\left|w_{cfr}\left(d^{\mathrm{obs}}_{cfr} - d_{cfr}(x)\right)\right|\right)
            + \frac{\lambda}{N}\,\|x\|^2 \left[+ \frac{\lambda_a}{N}\,\|x_h - x_v\|^2\right],
   \qquad w_{cfr} = \frac{1}{\max(\epsilon\,|d^{\mathrm{obs}}_{cfr}|,\, e_{cfr})},

where :math:`c` runs over the fitted components (``-im_data_components``),
:math:`f` over the frequencies, :math:`r` over the receivers,
:math:`N_d` counts the real and imaginary parts of the data that are not
missing,
:math:`N` is the number of model parameters (cells, or twice the cells with
``-im_anisotropy vti``), :math:`\epsilon` the relative data error
(``-im_error_level``), :math:`e_{cfr}` the standard error of the datum when
the bundle holds one (0 otherwise), :math:`\lambda` the Tikhonov weight
(``-im_lambda``) and :math:`\lambda_a` the anisotropy weight
(``-im_lambda_anisotropy``, VTI only), which keeps :math:`\rho_v/\rho_h`
close to that of the starting model. The misfit function is :math:`\rho(t) = t^2`, or with
``-im_huber`` :math:`c` the Huber function, :math:`\rho(t) = t^2` for
:math:`t \le c` and :math:`2ct - c^2` above, which bounds the influence of the
data with large residuals (`Farquharson and Oldenburg (1998)`_). The adjoint
source of a datum is multiplied by :math:`\psi = \rho'(t)/(2t)`, 1 or
:math:`c/t`. The reported RMS is :math:`\sqrt{\sum |w(d^{\mathrm{obs}} - d)|^2/N_d}`
in both cases. The regularization term penalizes departure from the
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
derivative with respect to :math:`x` is :math:`(S^2)^T g`. In VTI the
elemental mass matrix of :math:`\sigma = \mathrm{diag}(1, 1, 0)` gives
:math:`g_h` and that of :math:`\mathrm{diag}(0, 0, 1)` gives :math:`g_v`,
with the same forward and adjoint solutions. With
:math:`S = D^{-1}W` on the free cells, :math:`W` the symmetric weights
:math:`1/d` and :math:`D` their row sums, :math:`(S^2)^T = D\,S^2 D^{-1}`,
so the transpose costs two sweeps of :math:`S`. The model is updated with **limited-memory BFGS
(L-BFGS)** (``-im_lbfgs_memory``, ``-im_max_iter``), and the cells of fixed
materials are excluded from the update. Options are listed in
:doc:`inverse_modeling`.

The initial inverse Hessian of L-BFGS is :math:`H_0 = \gamma I`, with
:math:`\gamma = s^T y / y^T y` of the last update. With
``-im_precond_probes`` :math:`K` it is the diagonal

.. math::

   H_0 = \gamma\,\mathrm{diag}\left(D + \frac{2\lambda}{N}\right)^{-p},
   \qquad \gamma = \frac{s^T y}{y^T\,\mathrm{diag}(D + 2\lambda/N)^{-p}\,y},

where :math:`D` is the
diagonal of the Gauss-Newton Hessian of the data term,
:math:`D = \mathrm{diag}\left(2\,\mathrm{Re}(J^H W^2 J)\right)/N_d` with
:math:`J = \partial d/\partial x`, and :math:`p` is ``-im_precond_power``
(:math:`p = 1` is the Jacobi scaling). :math:`D` is estimated with probes
(`Bekas et al. (2007)`_): the adjoint source of probe :math:`q` at frequency
:math:`f` is :math:`a = w z`, with :math:`z = s_{2j} + i\,s_{2j+1}`,
:math:`j` the index of the datum in the frequency and
:math:`s_n = \pm 1` row :math:`q` of a Sylvester-Hadamard matrix with
pseudo-random column signs. The gradient of that source is
:math:`y_{fq} = -2\,\mathrm{Re}(J_f^T W z)`, and

.. math::

   D \approx \frac{1}{2 K N_d}\sum_f \sum_{q=1}^{K} y_{fq}^2 .

The estimate is unbiased, and exact when :math:`K` is a power of two not
smaller than :math:`2\times` components :math:`\times` receivers. Each
estimate costs one forward solve per frequency and one adjoint solve per
frequency and probe. It is made at the starting model, and again every
``-im_precond_refresh`` iterations. The scaling corrects the decay of the
sensitivity with depth and away from the receivers that a gradient step
inherits (`Plessix and Mulder (2008)`_). It changes the path of L-BFGS, not
the objective.

With ``-im_anisotropy vti``, :math:`H_0` has one :math:`2\times 2` block per
cell over :math:`(x_h, x_v)`,

.. math::

   H_{0,c} = \gamma\left(B_c + \frac{2}{N}\left(\lambda I + \lambda_a A\right)\right)^{-p},
   \qquad A = \begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix},

where :math:`B_c` is the :math:`2\times 2` block of the Gauss-Newton Hessian
of the cell, estimated with the same probes as
:math:`D \approx \sum_f \sum_q y_{fq} y_{fq}^T / (2 K N_d)`, and
:math:`2\lambda_a A/N` the Hessian of the anisotropy term. :math:`\lambda_a`
then damps only :math:`x_h - x_v`; :math:`x_h + x_v` keeps the scaling of
the isotropic model. The matrix power is computed from the eigenvalues of the
block.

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

Jacobian of the data
--------------------
With ``-im_jacobian``, ``im.csem`` and ``im.mt`` form

.. math::

   J_{jm} = w_j \frac{\partial d_j}{\partial m}

for every datum :math:`d_j` and model value :math:`m`, the :math:`\log\rho`
of a cell (:math:`\log\rho_h` and :math:`\log\rho_v` in VTI), by
reciprocity. The adjoint source of datum :math:`j` of receiver :math:`r` in
right-hand side :math:`c` (polarization, or transmitter of the frequency) is
:math:`Q_r^T s_{jc}`, with :math:`s_{jc} \in \mathbb{C}^6` the derivatives
of :math:`d_j` with respect to the six fields at :math:`r` (:math:`H`
divided by :math:`i\omega\mu`) and :math:`Q_r` the six interpolation rows of
:math:`r`. With :math:`g_b` an orthonormal basis of the :math:`s_{jc}` of the
receiver and :math:`c_{jcb} = g_b^H s_{jc}`,

.. math::

   \frac{\partial d_j}{\partial \sigma_e}
   = i\omega\mu \sum_c \sum_b c_{jcb}\; \lambda_b^T M_e\, e^{(c)},
   \qquad A\,\lambda_b = Q_r^T g_b ,

because :math:`A` is complex symmetric, and
:math:`\partial/\partial\log\rho = -\sigma\,\partial/\partial\sigma`.
The basis is built by modified Gram-Schmidt with relative tolerance
:math:`10^{-8}`. :math:`dZ = (dE - Z\,dH)\,H^{-1}` spans
:math:`E_x - Z_{xx}H_x - Z_{xy}H_y` and :math:`E_y - Z_{yx}H_x - Z_{yy}H_y`,
so the impedances need 2 adjoint solves per site and frequency, 3 with the
tipper; a CSEM receiver needs at most one per field, for all the
transmitters of the frequency. The adjoint systems of a frequency share its
operator and are solved in blocks of ``-im_jacobian_batch``. With
``-csem_formulation secondary`` :math:`e^{(c)}` is :math:`e_s + e_p`, as in
the gradient. :math:`J` is stored by cells: every rank holds the rows of its
cells for all data.

The sensitivity of a model value is

.. math::

   s_m = \sum_j |J_{jm}|^2 ,

the diagonal of :math:`J_r^T J_r`, :math:`J_r` the real Jacobian of the
weighted residuals :math:`(\mathrm{Re}, \mathrm{Im})`. It is not divided by
the cell volume. ``-im_jacobian_check`` compares
:math:`-2\,\mathrm{Re}(J^T z)` with the adjoint gradient of the probe source
:math:`a = w z` of :math:`H_0`, and :math:`J\,\delta m` with central
differences of :math:`w\,d` along the direction of the gradient check.

Linearized posterior
--------------------
With ``-im_posterior``, after ``-im_jacobian``, the kernels give the Gaussian
posterior of the problem linearized at the model of the Jacobian. With
:math:`\rho(t) = t^2`, :math:`\exp(-N_d\,\Phi/2)` is the posterior density
for a likelihood in which the real and imaginary parts of the weighted data
have unit variance, and a Gaussian prior on :math:`x` with precision

.. math::

   C_x^{-1} = \frac{N_d}{N}\left(\lambda I \left[+ \lambda_a A\right]\right),
   \qquad A = \begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix} \text{ per cell}.

The prior covariance of :math:`\log\rho` is :math:`C_m = L\,C_x L^T`, with
:math:`L = S^2 M` and :math:`M` zero on the fixed cells. With :math:`J_r`
the real Jacobian of the weighted data (rows :math:`\mathrm{Re}` and
:math:`\mathrm{Im}` of :math:`J`) and the eigendecomposition in data space

.. math::

   K = J_r C_m J_r^T = \sum_i \theta_i\, u_i u_i^T ,

the posterior covariance is

.. math::

   C_{\mathrm{post}} = C_m - \sum_i \frac{w_i w_i^T}{1 + \theta_i},
   \qquad w_i = C_m g_i, \quad g_i = J_r^T u_i .

Directions with :math:`\theta_i > 1` are determined more by the data than by
the prior. :math:`K` is decomposed by randomized subspace iteration
(`Halko et al. (2011)`_, `Bui-Thanh et al. (2013)`_): blocks of 32 Gaussian
vectors, one power iteration and Rayleigh-Ritz on the basis, until 10 Ritz
values fall below ``-im_posterior_tol`` or the basis reaches its limit
(``-im_posterior_rank``, or by default the largest basis that fits
``-im_jacobian_memory`` on rank 0). A neglected eigenvalue below the tolerance
removes less than :math:`\mathrm{tol}/(1+\mathrm{tol})` of the prior
variance along its direction, so the posterior standard deviation is
overestimated. A product with :math:`K` costs two products with the stored
:math:`J` and two sparse products with :math:`S^2` per value of a cell:
there are no further solves. The small
dense algebra is done on rank 0 and broadcast.

The products are the prior and posterior standard deviations of
:math:`\log_{10}\rho` per cell (:math:`\sqrt{\mathrm{diag}(C_m)}` and
:math:`\sqrt{\mathrm{diag}(C_{\mathrm{post}})}`, divided by
:math:`\ln 10`), the leading modes :math:`w_i/\sqrt{\theta_i}`, the change of
:math:`\log_{10}\rho` of one prior standard deviation along the eigenvector
:math:`i`, and point-spread functions, the columns of the resolution operator

.. math::

   R = C_m J_r^T (I + K)^{-1} J_r = \sum_i \frac{w_i\, g_i^T}{1 + \theta_i},

the change of the linearized estimate of :math:`\log\rho` for a unit change
of :math:`\log\rho` in one cell. With the smoothing of :math:`S^2` a change
in one cell is outside the model space, :math:`R` is not symmetric and its
diagonal can be negative. The posterior is that of the regularized problem:
:math:`\lambda` sets the prior, and the weights are taken as the inverse
standard errors. ``-im_posterior_check`` forms :math:`K` column by column
(one product per data row), decomposes it with LAPACK and compares the
eigenvalues, the posterior standard deviation and the point-spread functions.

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
.. _Halko et al. (2011): https://doi.org/10.1137/090771806
.. _Bui-Thanh et al. (2013): https://doi.org/10.1137/12089586X
.. _Farquharson and Oldenburg (1998): https://doi.org/10.1046/j.1365-246x.1998.00555.x
.. _Bekas et al. (2007): https://doi.org/10.1016/j.apnum.2007.01.003
.. _Plessix and Mulder (2008): https://doi.org/10.1088/0266-5611/24/3/034012
