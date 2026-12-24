==============================
Frequency-domain CSEM modeling
==============================

``fm.csem`` computes the electric and magnetic fields of one or more
transmitters (electric dipoles, magnetic dipoles and wires) at a set of
receivers, for a 3D conductivity model at a single frequency. The formulation
is in :doc:`method`.

Inputs
------
Besides the mesh and ``sigmas.txt``, ``preprocess.py -mode fm.csem`` takes:

``-source_filename``
   The transmitters, one record per row: ``freq x y z current length dip
   azimuth``, in Hz, m, A, m and degrees. The frequency can also be given
   once on the first line, followed by 7-field rows (see :doc:`formats`).

   All rows must share one frequency, and preprocessing stops otherwise. A
   multi-frequency survey needs one bundle per frequency.
   ``scripts/mn5/run_fm_sweep.slurm`` runs the bundles concurrently in one
   Slurm allocation, and ``scripts/generic/run_fm_sweep.sh`` with ``mpirun``.

   An optional ``transmitter`` column (1-based, on every row) groups records
   into one transmitter, such as a grounded wire or a loop given as segments.
   Their right-hand sides are summed, the solve has one column per
   transmitter and the output one ``/sources/src{k}`` group per transmitter.
   An optional last word, ``electric``, ``magnetic`` or ``wire``, sets the
   kind of each record. A ``wire`` record is integrated exactly along its
   segment, so wires need not follow mesh edges.

   The secondary formulation accepts grouped records and wires with either
   background. Magnetic dipoles need the model background
   (``-background_sigma_file``, ``-csem_primary model``). The layered primary
   field of a wire is the sum of the fields of its dipoles. At a distance
   :math:`r` from the wire, away from its ends, the galvanic parts of these
   fields cancel to a relative level of about :math:`\omega\mu\sigma r^2`,
   so the relative error of :math:`E` there is about
   :math:`10^{-7}/(\omega\mu\sigma r^2)`.

``-receiver_filename``
   One ``x y z`` point per row.

``-background_layers_file``, ``-background_sigma_file``
   Background model of the secondary-field formulation (optional): a layered
   model, a conductivity per material, or both (see :doc:`formats`). With
   either, the parameter file selects ``-csem_formulation secondary``.

Kernel options
--------------
The kernel takes the common options listed in :doc:`overview` and the field
formulation options below.

``-csem_formulation <total|secondary>``
   ``total`` (default) solves for the total field :math:`\mathbf{E}`.
   ``secondary`` solves for :math:`\mathbf{E} - \mathbf{E}_p`, where
   :math:`\mathbf{E}_p` is the field of the transmitters in a background
   model.

``-csem_primary <layered|model>``
   Background model of the secondary formulation. ``layered``: a layered VTI
   medium; :math:`\mathbf{E}_p` is computed analytically. ``model``: one
   conductivity per material on the same mesh; :math:`\mathbf{E}_p` is a
   finite-element solve with the background conductivity. Default:
   ``layered`` if the background has layers, ``model`` otherwise.

``-csem_background_file <file>``
   HDF5 file with the ``/background`` group. Default: the input bundle.

The run report lists the background model, the number of cells with
:math:`\sigma \neq \sigma_b` and the time of :math:`\mathbf{E}_p`. With the
layered background, the cells that cross a layer interface are reported with
a warning; :math:`\sigma_b` of a cell is the layer at its centroid.

Parameter file
--------------
``preprocess.py -mode fm.csem`` writes:

.. code-block::

   -input_filename <case_dir>/<input_filename>
   -dm_mat_type is
   -ksp_type fgmres
   -pc_type bddc
   -pc_bddc_use_deluxe_scaling 1
   -pc_bddc_coarse_pc_type lu
   -output_dir <case_dir>/
   -output_filename responses_p<order>

Besides the kernel options, the file configures PETSc (see :doc:`solver`).

Running
-------
.. code-block:: bash

   # Run the simulation
   mpirun -n 4 build/fm.csem -options_file params.txt

Output
------
``<output_dir>/<output_filename>.h5`` holds ``Ex``, ``Ey``, ``Ez``, ``Hx``,
``Hy`` and ``Hz`` at every receiver, for each transmitter. Read it with
``petgem.readResponses`` or ``petgem.readAllResponses``. The layout is in
:doc:`formats`. With ``-csem_formulation secondary`` these are the total
fields, and the secondary fields are read with
``petgem.readResponses(filename, group="secondary_fields")``.

.. _fd-examples:

Examples
--------
Unit cube (``examples/fm_csem_unit_cube``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
A homogeneous cube :math:`[0,1]^3` (:math:`\sigma = 1` S/m) with one 2 Hz
dipole at the center and three receivers. It is the dataset of the test suite
(see :doc:`testing`). The mesh is transfinite, so Gmsh produces the same mesh
on every version.

.. code-block:: bash

   # Build the mesh and the bundle
   bash examples/fm_csem_unit_cube/scripts/build_bundles.sh

``configs/params_p1.txt`` runs it with BDDC. ``reference/`` holds the
direct-solve responses for orders 1 to 3 used as test goldens; they are
regenerated with ``scripts/regen_golden.sh``.


Marine CSEM model (``examples/fm_csem_marine``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
A thin resistive layer in conductive sediments under 1 km of seawater,
compared against a precomputed reference.

Model
^^^^^
Four layers, each a Gmsh physical volume in ``geometry/mesh.geo``. Row ``i``
of ``survey/sigmas.txt`` is the volume tagged ``i + 1``.

.. list-table::
   :header-rows: 1

   * - Layer
     - Volume tag
     - Depth ``z`` (m)
     - Conductivity (S/m)
   * - Water
     - 4
     - ``0 … -1000``
     - 3.3333
   * - Sediments 1
     - 3
     - ``-1000 … -2000``
     - 1.0
   * - Oil (target)
     - 2
     - ``-2000 … -2100``
     - 0.01
   * - Sediments 2
     - 1
     - ``-2100 … -3500``
     - 1.0

Survey:

- Frequency: 2 Hz.
- Source: x-directed horizontal electric dipole at ``(1750, 1750, -975)`` m,
  25 m above the seafloor, unit current and length.
- Receivers: 58 points along ``y = 1750`` m at ``z = -990`` m, 10 m above the
  seafloor.

Running
^^^^^^^
.. code-block:: bash

   # Build the mesh and the bundle
   bash examples/fm_csem_marine/scripts/build_bundles.sh 1

   # Run the simulation
   (cd examples/fm_csem_marine && mpirun -n 4 ../../build/fm.csem -options_file configs/params.txt)

   # Post-process the results
   python3 examples/fm_csem_marine/scripts/postprocess.py -tolerance 0.03

``build_bundles.sh <order>`` meshes ``geometry/mesh.geo`` into
``outputs/mesh.msh`` and builds ``outputs/input.h5``. The solver options are
in ``configs/params.txt``. ``postprocess.py`` compares :math:`|E_x|` with
``reference/reference.h5``, prints the NRMSD, relative L2 error and MAPE, and
fails when the NRMSD is above ``-tolerance``. It reads
``outputs/responses_p<order>.h5`` for the order stored in the bundle. Use
``-responses_filename`` to compare another file. See :doc:`quickstart` for
running other orders.

.. figure:: /_static/images/fd_marine_p2.png
   :alt: Ex of fm.csem and of the reference along the receiver line
   :align: center
   :width: 100%

   :math:`|E_x|` along the receiver line: ``fm.csem`` at order 2 (dots) and
   the reference (line).

Secondary-field formulation
^^^^^^^^^^^^^^^^^^^^^^^^^^^
``survey/background_layers.txt`` is the model without the Oil layer, sea
water over a sediment half-space. ``survey/background_sigmas.txt`` is the same
background per material. ``build_bundles.sh <order> secondary`` embeds both in
the bundle (see :doc:`formats`), and ``configs/params_secondary.txt`` selects
``-csem_formulation secondary -csem_primary layered``:

.. code-block:: bash

   # Build the bundle with the background model
   bash examples/fm_csem_marine/scripts/build_bundles.sh 1 secondary

   # Run the secondary-field simulation
   (cd examples/fm_csem_marine && mpirun -n 4 ../../build/fm.csem -options_file configs/params_secondary.txt)

   # Post-process the total field
   python3 examples/fm_csem_marine/scripts/postprocess.py -tolerance 0.03 \
       -responses_filename outputs/responses_secondary_p1.h5 -figure_filename outputs/figure_secondary_p1.png

The output holds the total field in ``fields`` and the field due to the Oil
layer, :math:`E - E_p`, in ``secondary_fields``. ``-csem_primary model`` uses the per-material
background.

.. _extrae-profiling:

Extrae profiling
----------------
With ``make USE_EXTRAE=1`` every kernel is instrumented with
`Extrae <https://tools.bsc.es/extrae>`_ and produces traces for
`Paraver <https://tools.bsc.es/paraver>`_. The Extrae configuration, the smoke
test (``smoke.sh``) and the trace check (``check_trace.py``) are in
``tests/extrae/``.

.. code-block:: bash

   # Build the instrumented binaries
   make USE_EXTRAE=1

   # Set up Extrae
   export LD_LIBRARY_PATH=${EXTRAE_HOME}/lib:$LD_LIBRARY_PATH
   export EXTRAE_CONFIG_FILE=$PWD/tests/extrae/extrae.xml

   # Run the simulation
   mpirun -n 4 build/fm.csem.extrae \
       -input_filename examples/fm_csem_unit_cube/outputs/input.h5 \
       -order 1 -output_dir . -output_filename extrae_smoke > run.log

   # Merge the traces into a Paraver file, check the events and the timers
   ${EXTRAE_HOME}/bin/mpi2prv -f TRACE.mpits -o petgem.prv
   python3 tests/extrae/check_trace.py petgem.prv --log run.log

Extrae writes its ``TRACE.*`` files to the current directory. Each kernel
phase is an event of type 1000 (``PETGEM phase``):

.. list-table::
   :header-rows: 1
   :widths: 10 25 65

   * - Value
     - Label
     - Content
   * - 1
     - Initialization
     - Team setup and log stage registration, after ``PetscInitialize``
   * - 2
     - Header
     - Run header
   * - 3
     - Read parameters
     - Options and bundle metadata
   * - 4
     - Load input bundle
     - Mesh, conductivity, materials, receivers and sources
   * - 5
     - Setup grid
     - Nédélec sections and boundary faces
   * - 6
     - Assembly
     - Operator, discrete gradient and right-hand sides
   * - 7
     - Linear solve
     - Solve; time stepping in ``fm.tdcsem``, inversion in ``im.csem`` and
       ``im.mt``
   * - 8
     - Output
     - Responses at the receivers and output file
   * - 9
     - Run summary
     - Timers, peak memory and closing banner

``im.csem`` and ``im.mt`` run the inversion in phase 7 and open no phases 6
and 8. Types 1001 (``PETGEM step``) and 1002 (``PETGEM operation``) are the
next two levels: a step opens inside a phase and an operation inside a step.
Each level holds one value at a time and value 0 closes it. The events are
defined in ``include/trace.h``.

Steps (type 1001):

.. list-table::
   :header-rows: 1
   :widths: 10 25 65

   * - Value
     - Label
     - Content
   * - 1
     - Mesh and model
     - Mesh, conductivity and materials of the bundle
   * - 2
     - Receivers
     - Receivers of the bundle
   * - 3
     - Sources and settings
     - Sources, frequencies, time settings, background model or observed data
   * - 4
     - Function spaces
     - Nédélec and :math:`H^1` sections
   * - 5
     - Boundary faces
     - Boundary faces and their box face (MT)
   * - 6
     - Maxwell operator
     - Maxwell operator, mass matrix and discrete gradient
   * - 7
     - Right-hand sides
     - Right-hand sides
   * - 8
     - Primary field
     - Primary field (secondary-field formulation)
   * - 9
     - 1D boundary field
     - 1D boundary field (MT)
   * - 10
     - Primal vertices
     - BDDC primal vertices
   * - 11
     - Maxwell system
     - Maxwell system: solver setup and solve
   * - 12
     - Discrete charge
     - Discrete charge operators (fm.tdcsem)
   * - 13
     - DC field
     - DC field of the step-off waveform (fm.tdcsem)
   * - 14
     - Time steps
     - Block of BDF2 time steps (fm.tdcsem)
   * - 15
     - Step doubling trial
     - Step doubling trial (fm.tdcsem)
   * - 16
     - Time stepper
     - Time stepper setup or refill (fm.tdcsem)
   * - 17
     - Step monitor
     - Charge residual and monitor row (fm.tdcsem)
   * - 18
     - Receiver operators
     - Receiver interpolation operators
   * - 19
     - Responses
     - Fields, time series or MT responses at the receivers
   * - 20
     - Output file
     - Output file
   * - 21
     - Inversion setup
     - Inversion setup: smoothing graph, data, workspace, operator and solver
   * - 22
     - Hessian diagonal
     - Gauss-Newton diagonal probes (L-BFGS H0)
   * - 23
     - Objective and gradient
     - Objective and gradient
   * - 24
     - L-BFGS update
     - L-BFGS direction and history update
   * - 25
     - Iteration monitor
     - Iteration row and VTU snapshot
   * - 26
     - Team service
     - Commands of team 0 served by the other teams
   * - 27
     - Gradient check
     - Finite-difference gradient check
   * - 28
     - Jacobian
     - Jacobian by reciprocity
   * - 29
     - Posterior
     - Linearized posterior

Operations (type 1002):

.. list-table::
   :header-rows: 1
   :widths: 10 25 65

   * - Value
     - Label
     - Content
   * - 1
     - HDF5 read
     - HDF5 read
   * - 2
     - Mesh distribution
     - Mesh distribution
   * - 3
     - Sections and numbering
     - Sections and global numbering
   * - 4
     - Element integration
     - Element matrices and insertion
   * - 5
     - Matrix assembly
     - ``MatAssemblyBegin`` and ``MatAssemblyEnd``
   * - 6
     - Mass matrix refill
     - Mass matrix refill of a new conductivity
   * - 7
     - Right-hand side
     - Right-hand-side assembly
   * - 8
     - Layered background fields
     - Fields of the layered background
   * - 9
     - 1D boundary solve
     - 1D boundary solve (MT)
   * - 10
     - Solver setup
     - ``KSPSetUp``
   * - 11
     - Forward solve
     - Forward solve
   * - 12
     - Adjoint solve
     - Adjoint solve
   * - 13
     - Point location
     - Point location
   * - 14
     - Receiver interpolation
     - Interpolation at the receivers
   * - 15
     - Misfit and adjoint sources
     - Misfit and adjoint sources
   * - 16
     - Gradient accumulation
     - Gradient accumulation
   * - 17
     - Regularization
     - Regularization term and gradient
   * - 18
     - Model update
     - Conductivity of a new model
   * - 19
     - Team exchange
     - Exchange and wait between teams
   * - 20
     - Curl norm
     - Curl norm of the step doubling estimate
   * - 21
     - Charge projection
     - Discrete charge projection
   * - 22
     - HDF5 write
     - HDF5 write
   * - 23
     - VTU write
     - VTU write
   * - 24
     - Frequency operator
     - Operator of one frequency, :math:`K - i \omega \mu M_s` (inversion)
   * - 25
     - Transfer functions
     - Impedance, apparent resistivity, phase and tipper (fm.mt)

Types 1010 to 1017 carry a number and have no labelled values:

.. list-table::
   :header-rows: 1
   :widths: 10 25 65

   * - Type
     - Label
     - Content
   * - 1010
     - PETGEM L-BFGS iteration
     - L-BFGS iteration + 1 (1 = starting model, 0 after the last)
   * - 1011
     - PETGEM evaluation
     - Objective evaluation, from 1 (inversion)
   * - 1012
     - PETGEM frequency
     - Frequency index + 1 of the forward and adjoint solves (inversion)
   * - 1013
     - PETGEM transmitter
     - Transmitter index + 1 of the responses (``fm.csem``)
   * - 1014
     - PETGEM time step
     - Time step, from 1, 0 after the last (``fm.tdcsem``)
   * - 1015
     - PETGEM KSP iterations
     - KSP iterations of the last forward or adjoint solve
   * - 1016
     - PETGEM right-hand sides
     - Right-hand sides of the last forward or adjoint solve
   * - 1017
     - PETGEM team
     - Team id + 1

Steps of each kernel by phase:

.. list-table::
   :header-rows: 1
   :widths: 16 21 21 21 21

   * - Phase
     - ``fm.csem``
     - ``fm.mt``
     - ``fm.tdcsem``
     - ``im.csem``, ``im.mt``
   * - Load input bundle
     - Mesh and model, Receivers, Sources and settings
     - Mesh and model, Receivers, Sources and settings
     - Mesh and model, Receivers, Sources and settings
     - Mesh and model, Receivers, Sources and settings
   * - Setup grid
     - Function spaces
     - Function spaces, Boundary faces
     - Function spaces
     - Function spaces
   * - Assembly
     - Primary field (secondary formulation), Right-hand sides, Maxwell
       operator
     - 1D boundary field, Right-hand sides, Maxwell operator
     - Right-hand sides, Maxwell operator
     -
   * - Output (before the solve)
     -
     -
     - Receiver operators
     -
   * - Linear solve
     - Primal vertices, Maxwell system
     - Maxwell system
     - Primal vertices, Discrete charge, Time stepper, DC field (step-off),
       Responses, then per window: Time steps, Time stepper, Step doubling
       trial, Step monitor
     - Boundary faces (``im.mt``), Inversion setup, then per iteration:
       Hessian diagonal, Objective and gradient, L-BFGS update, Iteration
       monitor; Team service (teams 1 and above); Gradient check, Jacobian,
       Posterior with their options; Output file
   * - Output
     - Receiver operators, Responses
     - Receiver operators, Responses, Output file
     - Responses, Output file
     -

The labels are part of the trace (``petgem.pcf``). Open ``petgem.prv`` in
Paraver with the configurations of ``tests/extrae/``: ``petgem_phases.cfg``,
``petgem_steps.cfg`` and ``petgem_operations.cfg`` show the timeline of one
level and the time per value and rank. ``tests/extrae/check_trace.py`` checks
the labels, the alternation of each level between a value and 0, and the
nesting of the levels. With ``--log`` and the report of the traced run, it
also compares the timers with the event times of rank 0:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Timer
     - Events
   * - Load + grid
     - Phases 3, 4 and 5
   * - Assembly, Linear solve, Field interpolation or MT responses (forward
       kernels)
     - Phases 6, 7 and 8
   * - Total (forward kernels)
     - Phases 3 to 8
   * - Setup (inversion)
     - Step 21 (Inversion setup)
   * - Linear solve (inversion)
     - Operations 10, 11 and 12 outside step 21
   * - Total minus Load + grid (inversion)
     - Phase 7

``scripts/mn5/run_extrae.slurm`` traces a kernel run in a Slurm job:

.. code-block:: bash

   # From examples/fm_mt_hill, with EXTRAE_HOME and build/fm.mt.extrae
   sbatch --account=<account> --qos=<queue> \
       --export=ALL,PETGEM_DIR=$PWD/../..,KERNEL=fm.mt,OVERHEAD=1 \
       ../../scripts/mn5/run_extrae.slurm -options_file configs/params.txt \
       -input_filename outputs/input_p2_n4.h5 -output_dir outputs/

It merges the trace into ``outputs/extrae_<kernel>_<job id>/``, runs
``check_trace.py --log`` and, with ``paramedir`` in the ``PATH``, writes the
time per rank of every phase, step and operation. ``OVERHEAD=1`` first runs the
uninstrumented binary with the same options and prints both totals.
``MODE=burst`` records only the computation bursts longer than 500 µs and MPI
statistics, with every PETGEM event. Detail mode is for short forward runs;
inversions and time stepping use ``MODE=burst``. A traced rank holds the Extrae
buffer on top of the kernel memory.

.. figure:: /_static/images/extrae_trace.png
   :alt: Extrae trace of a PETGEM execution
   :align: center
   :width: 100%

   Phases, steps and operations of rank 0 in an ``fm.tdcsem`` run on 56 MPI
   ranks (``examples/fm_tdcsem_halfspace``, ``MODE=burst``). Gray marks the
   values below 0.5 % of the time of their level.
