=========================
Time-domain CSEM modeling
=========================

``fm.tdcsem`` computes the 3D transient CSEM response of a conductivity model:
the electric field :math:`E(t)` and :math:`\partial B/\partial t` at the
receivers, for one or more transmitters (electric dipoles, magnetic dipoles
and wires) driven by a common source waveform. It uses the same
discretization, boundary condition and sources as ``fm.csem``. The field is
advanced in time with the second-order backward differentiation formula
(BDF2) or backward Euler, and the time step is increased by step doubling
(see :doc:`method`).

.. rubric:: Scope

- The initial field is set by the first waveform value :math:`s(t_0)`. With
  :math:`s(t_0) = 0` (impulse, Gaussian pulse, step-on) the field starts from
  rest. With :math:`s(t_0) \neq 0` (step-off, ramp-off) it starts from the DC
  field of the current :math:`s(t_0)`.
- The boundary condition is :math:`n \times E = 0`, as in ``fm.csem``. The
  domain must be large enough for the field to vanish at the boundary over the
  simulated time window.

Inputs
------
Besides the mesh, ``sigmas.txt`` and the receiver table,
``preprocess.py -mode fm.tdcsem`` takes:

- ``-source_filename`` - one transmitter per row, with 7 fields and no
  frequency:

  .. code-block::

     # x y z current length dip azimuth
     0.0 0.0 -1.0 1.0 1.0 0.0 0.0

  An optional column ``transmitter`` (1-based, on every row) sums the
  records of a transmitter into one right-hand side, and an optional last
  word ``electric``, ``magnetic`` or ``wire`` sets the kind of each record, as
  in ``fm.csem`` (see :doc:`fd_modeling` and :doc:`formats`). A closed loop
  or a magnetic dipole has no DC field, so a step-off starts from zero.

- ``-tdcsem_waveform_filename`` - the source waveform, two columns ``t s(t)``:
  the time (s) and the current divided by the transmitter current. Times must
  increase strictly. Between samples ``s`` is interpolated linearly. Before
  the first sample and after the last one it keeps the first and last values.
  For example, a step-on reached by a 1 µs ramp:

  .. code-block::

     # t (s)  s(t)
     0.0     0.0
     1.0e-6  1.0

  and a step-off with a 1 µs ramp:

  .. code-block::

     # t (s)  s(t)
     0.0     1.0
     1.0e-6  0.0

- ``-tdcsem_t_end`` - final time (s), written into the parameter file.

.. code-block:: bash

   # Build the input bundle and the parameter file
   python3 utils/preprocess.py -mode fm.tdcsem -order 2 -case_dir <dir> \
       -mesh_filename mesh.msh -receiver_filename receivers.txt \
       -source_filename sources.txt -tdcsem_waveform_filename waveform.txt \
       -tdcsem_t_end 1.0e-2 -sigma_file sigmas.txt

Kernel options
--------------
``fm.tdcsem`` takes the common options of :doc:`overview` and:

- ``-tdcsem_t_end <s>`` - final time. Required.
- ``-tdcsem_dt0 <s>`` - initial time step. Default: the smallest spacing of
  the waveform samples.
- ``-tdcsem_atsd_steps <n>`` - number of steps at a fixed time step before
  each doubling trial. Default: 50.
- ``-tdcsem_atsd_rtol <r>`` - tolerance of the doubling trial; ``0`` keeps the
  time step fixed. Default: ``1e-2``.
- ``-tdcsem_scheme <bdf2|be>`` - time integration scheme. Default: ``bdf2``.
- ``-tdcsem_dc_ksp_*``, ``-tdcsem_dc_pc_*`` - solver of the DC field of a
  step-off (see :doc:`method`). Default: MUMPS Cholesky
  (``preonly``, ``cholesky``).
- ``-petgem_teams <G|auto>`` - splits the ranks into G teams (command line or
  ``PETGEM_TEAMS``, see :doc:`inverse_modeling`). Each team loads the mesh,
  factorizes its own operators and steps a contiguous block of the
  transmitters. The doubling trial uses the norm over all transmitters, so
  every team keeps the same time steps. Team 0 gathers the time series and
  writes the output. Each team repeats the factorizations on fewer ranks, so
  teams shorten the run when the solves of many transmitters take most of
  the time. G must not exceed the number of transmitters. ``auto`` takes the
  largest divisor of the number of ranks that does not exceed the number of
  transmitters and leaves at least ``-petgem_team_min_ranks`` ranks per team.
  Default: 1.

The time step is not doubled before the last waveform sample. The operator of
each time step size is set up once (one factorization with a direct solver)
and reused for every step of that size. The symbolic setup is done for the
first two operators only. The operator replaced by an accepted doubling is
refilled as the next trial operator (numeric setup only).

Parameter file
--------------
``preprocess.py -mode fm.tdcsem`` writes a direct-solver file (MUMPS
Cholesky, distributed dense right-hand sides) with the final time:

.. code-block::

   -input_filename <case_dir>/<input_filename>
   -dm_mat_type aij
   -ksp_type preonly
   -pc_type cholesky
   -pc_factor_mat_solver_type mumps
   -mat_mumps_icntl_20 10
   -tdcsem_t_end <t_end>
   -output_dir <case_dir>/
   -output_filename responses_p<order>


Running
-------
.. code-block:: bash

   # Run the simulation
   mpirun -n 4 build/fm.tdcsem -options_file params.txt

The kernel prints a ``Time steps`` table with one row per block of
``-tdcsem_atsd_steps`` steps. Each row gives, at the end of the block:

- the step count, the time and the time step used;
- the doubling test :math:`\|E_{2\Delta t} - E_{\Delta t}\|_K / \|E - E_0\|_K`
  (curl-curl norm, see :doc:`method`)
  and whether the doubling was accepted;
- the KSP iterations;
- the charge residual
  :math:`\max_i \|G_i^T(M_\sigma e_i + s\,b_{p,i})\| / \|G_i^T b_{p,i}\|`
  over the sources (see :doc:`method`);
- the wall time of the block.

.. code-block::

    Time steps:
       Steps       t (s)      dt (s)   Doubling   Result  KSP its Charge res Wall (s)
          27  2.7000e-05  1.0000e-06  5.664e-03 accepted       28  1.793e-16      7.7
          54  8.1000e-05  2.0000e-06  2.372e-03 accepted       28  1.305e-16      8.0
         ...

The final report gives the number of time steps, operator setups, accepted
and rejected doublings, the DC-field solver iterations of a step-off and the largest
charge residual of the run.

Output
------
``<output_dir>/<output_filename>.h5`` holds the fields at every computed time
step. The layout is in :doc:`formats`. Read it with ``petgem.readTdResponses``
(see :doc:`python_api`):

.. code-block:: python

   import petgem

   r = petgem.readTdResponses("responses_p2.h5", source=1)
   t, ex = r["times"], r["Ex"]        # ex[j, n]: receiver j at time t[n]

The half-space test in ``tests/tdcsem`` (see :doc:`testing`) is a complete
case with an `empymod`_ reference, and :ref:`td-examples` reproduces the
half-space model of `Cai et al. (2017)`_.

.. _td-examples:

Examples
--------
Half-space (``examples/fm_tdcsem_halfspace``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The half-space model of `Cai et al. (2017)`_, Section 5.1: a 500 Ω·m earth
under air (``1e8`` Ω·m), excited by an x-directed electric dipole at
``(-1000, 0, 0)`` m with the unit-area Gaussian pulse of their Fig. 3
(center ``0.5`` µs, standard deviation ``0.1`` µs, samples every ``5e-8`` s).
The receivers are inline on the surface at offsets 1000 and 2000 m. The
response is computed from 0 to 1 s with BDF2, an initial time step of
``5e-8`` s and a doubling trial every 50 steps.
The domain is the 50 × 50 × 50 km cube of `Cai et al. (2017)`_ with
:math:`n \times E = 0` on its boundary.

The reference is the analytical impulse response of `Cai et al. (2017)`_, Eq. (A.8),
for :math:`t > 0`:

.. math::

   E_x(t) = \frac{I\,ds}{8}\left(\frac{\mu^3\sigma}{\pi^3 t^5}\right)^{1/2}
            e^{-\mu\sigma\rho^2/(4t)} .

Running
^^^^^^^
From the repository root:

.. code-block:: bash

   # Build PETGEM
   make

   # Build the mesh and the bundle
   bash examples/fm_tdcsem_halfspace/scripts/build_bundles.sh 2

   # Run the simulation
   (cd examples/fm_tdcsem_halfspace && mpirun -n 4 ../../build/fm.tdcsem -options_file configs/params.txt \
       -input_filename outputs/input_p2.h5 -output_dir outputs/ \
       -output_filename responses_p2)
   # Or run it on a cluster
   (cd examples/fm_tdcsem_halfspace && sbatch --account=<account> --qos=<queue> scripts/run_fm.slurm)

   # Post-process the results
   python3 examples/fm_tdcsem_halfspace/scripts/postprocess.py -order 2

``postprocess.py`` compares :math:`E_x` with Eq. (A.8) from the peak of the
analytical response, :math:`t_{\mathrm{peak}} = \mu\sigma\rho^2/10`. It
prints the median relative misfit per receiver and per decade, writes
``outputs/figure_p<order>.png``, and passes when the median misfit over
``[t_peak, t_max]`` is within the tolerance for both receivers. ``-t_max``
(default ``0.3`` s) and ``-tolerance`` (default ``3`` %) change these limits.

Results
^^^^^^^
On MareNostrum 5 (MN5), with 56 MPI tasks and MUMPS Cholesky, the order 2 run
(552 080 dofs) takes 961 time steps, 19 operator setups and 5 min. Relative
misfit of :math:`E_x` against Eq. (A.8), median / max (%):

.. list-table::
   :header-rows: 1
   :widths: 20 20 30 30

   * - Offset (m)
     - t_peak (s)
     - [t_peak, 0.03] s
     - [t_peak, 0.3] s
   * - 1000
     - 2.5e-4
     - 0.04 / 0.31
     - 0.08 / 2.09
   * - 2000
     - 1.0e-3
     - 0.02 / 0.21
     - 0.10 / 2.12

From 0.01 s the response departs from Eq. (A.8): -1.1 % at 0.1 s, +3.5 % at
0.5 s and -50 % at 1 s. `Cai et al. (2017)`_, Fig. 6, show the same late-time
departure for this domain with the Dirichlet boundary condition.

.. figure:: /_static/images/td_halfspace_p2.png
   :alt: Inline Ex of fm.tdcsem and of Eq. (A.8) at offsets 1000 and 2000 m
   :align: center
   :width: 100%

   Inline :math:`|E_x|` at ``z = 0`` and offsets of 1000 and 2000 m, computed
   by ``fm.tdcsem`` at order 2 and by Eq. (A.8) of `Cai et al. (2017)`_.
   Before :math:`t_{\mathrm{peak}}` the response follows the Gaussian pulse,
   which the impulse response of Eq. (A.8) does not include.

.. _Cai et al. (2017): https://doi.org/10.1016/j.jappgeo.2017.08.005
.. _empymod: https://doi.org/10.1190/geo2016-0626.1
