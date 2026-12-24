========
Overview
========

**PETGEM** has five kernels built on the same Nédélec finite-element core:

- ``fm.csem`` - frequency-domain CSEM forward modeling (:doc:`fd_modeling`).
- ``fm.tdcsem`` - time-domain CSEM forward modeling (:doc:`td_modeling`).
- ``fm.mt`` - MT forward modeling (:doc:`mt_modeling`).
- ``im.csem`` - frequency-domain CSEM inversion (:doc:`inverse_modeling`).
- ``im.mt`` - MT inversion (:doc:`mt_inverse_modeling`).

``fm.csem`` and ``im.csem`` solve for the total field or for the secondary
field of a layered or per-material background (:doc:`method`).

Each kernel is a binary in ``build/``. The ``petgem`` dispatcher runs the same
code, selected by a subcommand or by ``-mode``:

.. code-block:: bash

   # Select the kernel with a subcommand
   mpirun -n 4 build/petgem fm.csem -options_file params.txt

   # Select the kernel with -mode
   mpirun -n 4 build/petgem -mode fm.csem -options_file params.txt

The kernel name is used unchanged everywhere: binaries, dispatcher
subcommands, the preprocessing ``-mode`` and the ``simulation_type`` attribute
of the output files.

Workflow
--------
Every run follows the same steps:

1. Build a tetrahedral mesh (see :doc:`meshing`).
2. Write the conductivity table ``sigmas.txt`` and the survey files.
3. Run ``utils/preprocess.py`` to produce the **input bundle** (HDF5) and a
   **parameter file** (PETSc options).
4. Run the kernel with ``-options_file``.
5. Read the output HDF5 (see :doc:`python_api`).

The bundle holds the data of the case: mesh, per-cell conductivity,
polynomial order and receivers, plus the sources (CSEM), the frequencies (MT),
the waveform (time-domain CSEM) or the observed data (inversion). The
parameter file holds the solver and run options. Both formats are described in
:doc:`formats`.

Preprocessing
-------------
.. code-block:: bash

   # Build the input bundle and the parameter file
   python3 utils/preprocess.py -mode <kernel> -order <p> -case_dir <dir> \
       -mesh_filename <mesh> -receiver_filename <receivers> -sigma_file <sigmas> \
       [mode-specific inputs] [-input_filename input.h5] [-params_filename params.txt]

File names are relative to ``-case_dir``. Each mode needs its own inputs and
rejects those of the other modes:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - ``-mode``
     - Required inputs
   * - ``fm.csem``
     - ``-source_filename``
   * - ``fm.tdcsem``
     - ``-source_filename`` (7 fields per row), ``-tdcsem_waveform_filename``,
       ``-tdcsem_t_end``
   * - ``fm.mt``
     - ``-mt_frequency_filename``
   * - ``im.csem``
     - ``-im_source_filename``, ``-observed_filename`` (and optionally
       ``-error_level``)
   * - ``im.mt``
     - ``-mt_frequency_filename`` (one or more frequencies),
       ``-observed_filename``

Preprocessing prints the conductivity values of the model: every distinct
value with its number of cells when there are at most 10, the range of each
component otherwise. ``-output_vtk model.vtu`` (or ``model.vtk``) also writes
``sigma_x``, ``sigma_y``, ``sigma_z`` and ``materials_id`` of every cell for
ParaView. ``python3 utils/preprocess.py -h`` lists every argument.

Common kernel options
---------------------
All kernels read their options from the PETSc options database
(``-options_file`` or the command line):

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - Meaning
   * - ``-input_filename``
     - Input bundle. Required.
   * - ``-output_dir``
     - Output directory, created if absent. Required.
   * - ``-output_filename``
     - Output stem; the kernel writes ``<output_dir>/<stem>.h5``. Required.
   * - ``-order <1..6>``
     - Overrides the order stored in the bundle.

Any other option goes to PETSc (see :doc:`solver`). ``-help intro`` prints a
short usage summary, ``-help`` the full option list, and ``--version`` the
version.

Run report
----------
Every kernel prints the same report on rank 0, in the order of the run: one
section per stage, one ``key = value`` line per item, units in parentheses in
the key, and ``WARNING:`` lines for conditions that do not stop the run. A
value longer than 72 characters continues on the next lines, split after a
comma.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Section
     - Content
   * - ``Run``
     - Kernel, PETGEM and PETSc versions, MPI ranks (and teams), start time;
       with ``-petgem_teams auto``, the teams, the ranks per team and the rule
       that chose them
   * - ``Files``
     - Input bundle and output file; inversion kernels: external observed
       data, VTU snapshot directory and interval, sensitivity VTU
   * - ``Mesh``, ``FEM space``
     - Number of vertices, edges, faces, cells and receivers; basis order,
       dofs per edge / face / cell interior and per cell, global dofs,
       boundary condition
   * - ``CSEM sources``
     - Frequency (``fm.csem``) or entries and frequencies (``im.csem``),
       number of sources, records by kind, then one table row per source:
       type, records, center of the record positions, current, summed length
       (area for magnetic dipoles), dip and azimuth of a single record
   * - ``MT``, ``MT frequencies``
     - Frequencies, polarizations, boundary faces and the 1D boundary profile;
       ``im.mt``: cells held fixed
   * - ``Time stepping``, ``Time steps``
     - ``fm.tdcsem``: scheme, waveform, step control, one row per block of
       steps
   * - ``Inversion parameters``, ``Observed data``
     - Inversion kernels: stopping tests, data components, error level or
       floors, fixed materials; observed datasets, receivers, the rule of the
       standard errors and the number of data fitted per component (missing
       values excluded)
   * - ``CSEM formulation``
     - With ``-csem_formulation secondary``: the background, the anomalous
       cells and the primary-field time
   * - ``L-BFGS optimization``, ``Gradient check``
     - Inversion kernels: one row per accepted step, the stopping test,
       iterations, evaluations and the RMS of the predicted data; or the
       gradient-check tables
   * - ``Teams``
     - With ``-petgem_teams``: teams, tasks, schedule and task time per team
   * - ``Solve``
     - ``<ksp> + <pc>`` with the factorization package in parentheses (e.g.
       ``preonly + lu (mumps)``, ``gmres + bddc``), right-hand sides, setup
       (factorization or preconditioner) and solve times, KSP iterations and
       status; the number of linear solves and operator setups of an
       inversion
   * - ``Timers``
     - Wall time of each stage (hh:mm:ss.sss) and its share of the total
   * - ``Memory``
     - Peak resident set size per rank (minimum and maximum), the largest sum
       over the ranks of one node, and the sum over all ranks

Polynomial order
----------------
The order of the Nédélec basis is 1 to 6. The mesh does not depend on it.
``preprocess.py -order`` stores it in the bundle, and the kernel's ``-order``
overrides it, so one bundle can be run at any order.

Example cases
-------------
The cases in ``examples/`` share one layout: ``geometry/``, ``survey/``,
``configs/``, ``scripts/`` and, when the reference is a data file,
``reference/``. Generated files go to ``outputs/``, which is git-ignored.

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Case
     - Kernel
     - Content
   * - ``examples/fm_csem_unit_cube``
     - ``fm.csem``
     - Homogeneous unit cube used by the test suite (:ref:`fd-examples`)
   * - ``examples/fm_csem_marine``
     - ``fm.csem``
     - Marine CSEM model with a thin resistive layer, total and
       secondary-field formulations (:ref:`fd-examples`)
   * - ``examples/fm_tdcsem_halfspace``
     - ``fm.tdcsem``
     - Half-space time-domain CSEM with an analytical solution
       (:ref:`td-examples`)
   * - ``examples/fm_mt_hill``
     - ``fm.mt``
     - MT trapezoidal hill with two reference solutions (:ref:`mt-examples`)
   * - ``examples/im_csem_block``
     - ``im.csem``
     - Conductive block recovered from synthetic data
       (:ref:`csem-inverse-examples`)
   * - ``examples/im_csem_checkerboard``
     - ``im.csem``
     - Two conductive and two resistive blocks (:ref:`csem-inverse-examples`)
   * - ``examples/im_mt_hill``
     - ``im.mt``
     - Trapezoidal hill: uniform earth from a 1000 Ω·m start, then a
       conductive block below the hill (:ref:`mt-inverse-examples`)
