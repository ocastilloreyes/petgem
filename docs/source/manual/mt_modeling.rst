===========
MT modeling
===========

``fm.mt`` computes the 3D magnetotelluric response of a conductivity model at
one frequency: the fields of the x and y polarizations, and the impedance
tensor, apparent resistivity, phase and tipper at the receivers. It uses the
same discretization and solver as ``fm.csem``. There is no source inside the
domain. The excitation enters through a boundary condition built from a 1D
field (see :doc:`method`).

.. rubric:: Scope

- The domain must be an **axis-aligned box**. Every boundary face is assigned
  to one of the six box faces (top, bottom and four lateral faces). The kernel
  stops if a boundary face is not on the bounding box.
- On the **lateral faces**, the conductivity must vary only with ``z`` and be
  horizontally isotropic (``sigma_x = sigma_y``). The kernel builds the 1D
  profile of the boundary field from these faces, and stops if two lateral
  faces disagree at the same height.
- The boundaries must be far enough from the survey for the 1D boundary field
  to be accurate. In :ref:`mt-examples`, four skin depths or more keep the
  misfit against an independent 3D solution within 2 % and 1°.

Inputs
------
Besides the mesh, ``sigmas.txt`` and the receiver table (one ``x y z`` per
row), ``preprocess.py -mode fm.mt`` takes ``-mt_frequency_filename``, a file
with one frequency in Hz (``#`` comments allowed):

.. code-block::

   # Frequency (Hz)
   2.0

Kernel options
--------------
``fm.mt`` takes the common options of :doc:`overview` and:

- ``-mt_1d_equation <paper|h>`` - equation of the 1D boundary field.
  ``h`` (default) is :math:`(\rho H')' + i\omega\mu H = 0`; ``paper`` is
  Eq. (11) of `Castillo-Reyes et al. (2022)`_,
  :math:`H'' + i\omega\mu\sigma H = 0`, used by ``examples/fm_mt_hill``.
  See :doc:`method`.
- ``-mt_1d_refine <n>`` - the 1D element size is the smallest 3D edge length
  on the lateral faces of each layer divided by ``n``. Default: 10.

Parameter file
--------------
``preprocess.py -mode fm.mt`` writes a direct-solver file:

.. code-block::

   -input_filename <case_dir>/<input_filename>
   -dm_mat_type aij
   -ksp_type preonly
   -pc_type lu
   -pc_factor_mat_solver_type mumps
   -output_dir <case_dir>/
   -output_filename responses_p<order>

Running
-------
.. code-block:: bash

   # Run the simulation
   mpirun -n 4 build/fm.mt -options_file params.txt

Output
------
``<output_dir>/<output_filename>.h5`` holds the fields of both polarizations
and the impedance, apparent resistivity, phase and tipper at every receiver.
The layout is in :doc:`formats`, and a full example in :ref:`mt-examples`.

.. _mt-examples:

Examples
--------
Half-space (``tests/mt``)
~~~~~~~~~~~~~~~~~~~~~~~~~
A 100 Ω·m half-space under air at 10 Hz on a compact box (±1 km laterally,
2 km of air, skin depth ≈ 1.6 km), used by the test suite (see
:doc:`testing`). With ``-mt_1d_equation h`` the boundary field is the exact 1D
magnetic field of the model, and ``fm.mt`` returns
:math:`\rho_{xy} = \rho_{yx} = 100` Ω·m and :math:`|\phi| = 45^\circ` to within
0.01 % and 0.05° at order 2. On this compact box ``-mt_1d_equation paper``
(`Castillo-Reyes et al. (2022)`_) gives 173-188 Ω·m. Moving the lateral
boundaries to about five skin depths brings it to 0.3 % and 0.6°.

Trapezoidal hill (``examples/fm_mt_hill``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The 3D trapezoidal hill used in `Castillo-Reyes et al.
(2022)`_: a 100 Ω·m half-space with a 450 m high hill (top
450 × 450 m, base 2000 × 2000 m) under air (``1e8`` Ω·m), at 2 Hz. The 41
stations lie along ``y = 0``, ``x = -2000 … 2000`` m, 2.1 m below the surface.
The domain is the cube ``[-L, L]^3`` with ``L = 2000 + nskin·3500`` m, i.e. the
boundaries are ``nskin`` skin depths away from the survey.

The case ships two references at 2 Hz:

- ``reference/emmi3d/`` - an independent 3D solution (`EMMI3D`_).
- ``reference/petgem_2022.h5`` - the responses published by
  `Castillo-Reyes et al. (2022)`_, for
  ``p = 1, 2`` and ``nskin = 1, 2, 4, 6, 8, 10``.

Running
^^^^^^^
From the repository root:

.. code-block:: bash

   # Build PETGEM
   make

   # Build the mesh and the bundle
   bash examples/fm_mt_hill/scripts/build_bundles.sh 2 4

   # Run the simulation
   (cd examples/fm_mt_hill && mpirun -n 4 ../../build/fm.mt -options_file configs/params.txt \
       -input_filename outputs/input_p2_n4.h5 -output_dir outputs/ \
       -output_filename responses_p2_n4)

   # Post-process the results
   python3 examples/fm_mt_hill/scripts/postprocess.py -order 2

``postprocess.py`` reads every ``outputs/responses_p<order>_n<nskin>.h5``
present, prints the median misfit in apparent resistivity (%) and phase (deg)
against both references, writes ``outputs/figure_p<order>.png``, and passes
when every run with ``nskin >= 4`` is within 2 % and 1° of `EMMI3D`_. Phases are
compared in the first-quadrant convention of the references,
:math:`\phi = \mathrm{mod}(-\phi_{\mathrm{fm.mt}}, 180^\circ)`.

Results
^^^^^^^
Runs on MareNostrum 5 (112 MPI tasks, MUMPS) with the meshes and the 1D
equation by `Castillo-Reyes et al. (2022)`_ (``-mt_1d_equation paper``).
Median misfit against `EMMI3D`_:

.. list-table::
   :header-rows: 1
   :widths: 10 22 22 22 22

   * - nskin
     - p = 1, ρ_xy / ρ_yx (%)
     - p = 1, φ_xy / φ_yx (deg)
     - p = 2, ρ_xy / ρ_yx (%)
     - p = 2, φ_xy / φ_yx (deg)
   * - 1
     - 2.45 / 4.73
     - 6.31 / 5.99
     - 2.73 / 5.36
     - 6.48 / 6.20
   * - 2
     - 2.34 / 2.00
     - 1.78 / 1.57
     - 1.60 / 0.97
     - 1.91 / 1.72
   * - 4
     - 1.21 / 1.06
     - 0.67 / 0.67
     - 0.49 / 0.20
     - 0.75 / 0.74
   * - 6
     - 0.95 / 0.79
     - 0.32 / 0.30
     - 0.51 / 0.21
     - 0.38 / 0.38
   * - 8
     - 0.95 / 0.69
     - 0.16 / 0.17
     - 0.58 / 0.16
     - 0.23 / 0.22
   * - 10
     - 0.77 / 0.63
     - 0.08 / 0.10
     - 0.62 / 0.29
     - 0.15 / 0.15

With ``nskin = 10``, ``fm.mt`` and the published responses differ by at most
0.53 % in apparent resistivity and 0.25° in phase over the 41 stations, for
both orders. With small domains the boundary error appears mostly in the phase
(about 6° low at ``nskin = 1``) and vanishes as the boundaries move away.

.. figure:: /_static/images/mt_hill_p2.png
   :alt: Apparent resistivity and phase of fm.mt and EMMI3D along the profile
   :align: center
   :width: 100%

   Apparent resistivity and phase at 2 Hz along ``y = 0`` at order 2, for
   ``nskin = 1`` to ``10``, against `EMMI3D`_.

References
~~~~~~~~~~
- Nam, M.J., Kim, H.J., Song, Y., Lee, T.J., Son, J.S., Suh, J.H., 2007. `3D
  magnetotelluric modelling including surface topography
  <https://doi.org/10.1111/j.1365-2478.2007.00614.x>`__. Geophysical
  Prospecting 55, 277–287.
- Castillo-Reyes, O., Modesto, D., Queralt, P., Marcuello, A., Ledo, J.,
  Amor-Martin, A., de la Puente, J., García-Castillo, L.E., 2022. `3D
  magnetotelluric modeling using high-order tetrahedral Nédélec elements on
  massively parallel computing platforms
  <https://doi.org/10.1016/j.cageo.2021.105030>`__. Computers & Geosciences 160, 105030.

.. _Castillo-Reyes et al. (2022): https://doi.org/10.1016/j.cageo.2021.105030
.. _EMMI3D: https://doi.org/10.1093/gji/ggt066
