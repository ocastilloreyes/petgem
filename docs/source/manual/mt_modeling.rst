===========
MT modeling
===========

``fm.mt`` computes the 3D magnetotelluric response of a conductivity model at
one frequency: the fields of the x and y polarizations, and the impedance
tensor, apparent resistivity, phase and tipper at the receivers. It uses the
same discretization as ``fm.csem``. There is no source inside the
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

A sounding over several frequencies needs one bundle per frequency.
``scripts/mn5/run_fm_sweep.slurm`` runs the bundles concurrently in one
Slurm allocation, and ``scripts/generic/run_fm_sweep.sh`` with ``mpirun``.

Kernel options
--------------
``fm.mt`` takes the common options of :doc:`overview`. The 1D boundary field
has no options (see :doc:`method`).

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
:doc:`testing`). The boundary field is the exact 1D magnetic field of the
model, and ``fm.mt`` returns :math:`\rho_{xy} = \rho_{yx} = 100` Ω·m and
:math:`|\phi| = 45^\circ` to within 0.01 % and 0.05° at order 2.

Trapezoidal hill (``examples/fm_mt_hill``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The 3D trapezoidal hill of `Nam et al. (2007)`_, also used in
`Castillo-Reyes et al. (2022)`_: a 100 Ω·m half-space with a 450 m high hill
(top 450 × 450 m, base 2000 × 2000 m) under air (``1e8`` Ω·m), at 2 Hz. The
41 stations lie along ``y = 0``, ``x = -2000 … 2000`` m, 2.1 m below the
surface. The domain is the cube ``[-L, L]^3`` with ``L = 2000 + nskin·3500``
m, so the boundaries are ``nskin`` skin depths (3.5 km at 2 Hz) away from
the survey.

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
Runs on MareNostrum 5 (MN5) with MUMPS and the meshes of
`Castillo-Reyes et al. (2022)`_. Median misfit against `EMMI3D`_:

.. list-table::
   :header-rows: 1
   :widths: 10 22 22 22 22

   * - nskin
     - p = 1, ρ_xy / ρ_yx (%)
     - p = 1, φ_xy / φ_yx (deg)
     - p = 2, ρ_xy / ρ_yx (%)
     - p = 2, φ_xy / φ_yx (deg)
   * - 1
     - 15.98 / 16.22
     - 0.10 / 0.15
     - 16.35 / 16.80
     - 0.23 / 0.29
   * - 2
     - 1.63 / 1.51
     - 0.76 / 0.80
     - 0.98 / 0.49
     - 0.67 / 0.70
   * - 4
     - 0.75 / 0.60
     - 0.07 / 0.08
     - 0.70 / 0.41
     - 0.00 / 0.00
   * - 6
     - 0.77 / 0.65
     - 0.07 / 0.09
     - 0.62 / 0.38
     - 0.00 / 0.01
   * - 8
     - 0.87 / 0.62
     - 0.07 / 0.07
     - 0.61 / 0.41
     - 0.00 / 0.01
   * - 10
     - 0.74 / 0.66
     - 0.07 / 0.09
     - 0.64 / 0.37
     - 0.00 / 0.01

With ``nskin = 10``, ``fm.mt`` and the published responses differ by at most
0.44 % in apparent resistivity and 0.24° in phase over the 41 stations, for
both orders. Against `EMMI3D`_, at ``nskin = 1`` the apparent resistivity of
``fm.mt`` is about 16 % low and its phase is within 0.3°. From ``nskin = 2``
both are within 1.7 % and 0.8°. At ``nskin = 1`` the published responses,
computed with the boundary field of Eq. (11) of the paper (see
:doc:`method`), differ from `EMMI3D`_ by 2.5-5.4 % in apparent resistivity
and are about 6° low in phase.

.. figure:: /_static/images/mt_hill_p2.png
   :alt: Apparent resistivity and phase of fm.mt and EMMI3D along the profile
   :align: center
   :width: 100%

   Apparent resistivity and phase at 2 Hz along ``y = 0`` at order 2, for
   ``nskin = 1`` to ``10``, against `EMMI3D`_. The curves of ``nskin = 4``
   to ``10`` overlap. Phases in the first-quadrant convention.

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

.. _Nam et al. (2007): https://doi.org/10.1111/j.1365-2478.2007.00614.x
.. _Castillo-Reyes et al. (2022): https://doi.org/10.1016/j.cageo.2021.105030
.. _EMMI3D: https://doi.org/10.1093/gji/ggt066
