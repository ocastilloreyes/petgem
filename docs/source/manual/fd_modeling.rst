==============================
Frequency-domain CSEM modeling
==============================

``fm.csem`` computes the electric and magnetic fields of one or more
transmitters (electric dipoles, magnetic dipoles and wires) at a set of receivers, for a 3D conductivity model at a single
frequency. The formulation is in :doc:`method`.

Inputs
------
Besides the mesh and ``sigmas.txt``, ``preprocess.py -mode fm.csem`` takes:

``-source_filename``
   The transmitters. All rows must share one frequency. Preprocessing stops
   otherwise, so a multi-frequency survey needs one bundle per frequency;
   ``scripts/mn5/run_fm_sweep.slurm`` runs the bundles concurrently in one
   Slurm allocation, ``scripts/generic/run_fm_sweep.sh`` with ``mpirun``.
   Each transmitter is ``freq x y z current length dip azimuth``, in Hz, m,
   A, m and degrees. The frequency can also be given once on the first line,
   followed by 7-field rows (see :doc:`formats`). An optional column
   ``transmitter`` (1-based, on every row) groups records into one
   transmitter, e.g. a grounded wire or a loop given as segments: their
   right-hand sides are summed, the solve has one column per transmitter and
   the output one ``/sources/src{k}`` group per transmitter. An optional last
   word ``electric``, ``magnetic`` or ``wire`` sets the kind of each record.
   A ``wire`` record is integrated exactly along its segment, so wires need
   not follow mesh edges. The secondary formulation takes grouped records and
   wires with either background; magnetic dipoles need the model background
   (``-background_sigma_file``, ``-csem_primary model``). The layered
   primary field of a wire sums its dipoles. At a distance :math:`r` from the
   wire, away from its ends, their galvanic fields cancel to about
   :math:`\omega\mu\sigma r^2`, which bounds the accuracy of E there
   (relative error about :math:`10^{-7}/(\omega\mu\sigma r^2)`).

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
   -output_dir <case_dir>/
   -output_filename responses_p<order>

   -dm_mat_type is
   -ksp_type fgmres
   -pc_type bddc
   -pc_bddc_use_deluxe_scaling 1
   -pc_bddc_coarse_pc_type lu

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
- Receivers: 58 points on the seafloor at ``z = -990`` m, ``y = 1750`` m.

Running
^^^^^^^
.. code-block:: bash

   # Build the bundles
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

The output holds the total field in ``fields`` and the field of the Oil layer
in ``secondary_fields``. ``-csem_primary model`` uses the per-material
background.

.. figure:: /_static/images/fd_marine_p2.png
   :alt: Ex of fm.csem and of the reference along the receiver line
   :align: center
   :width: 100%

   :math:`|E_x|` computed by ``fm.csem`` at order 2 and the reference
   solution.

Extrae profiling
~~~~~~~~~~~~~~~~
With ``make USE_EXTRAE=1`` the kernels are instrumented with
`Extrae <https://tools.bsc.es/extrae>`_ and produce traces for
`Paraver <https://tools.bsc.es/paraver>`_. The configuration files are in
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
       -order 1 -output_dir . -output_filename extrae_smoke

   # Merge the traces into a Paraver file
   ${EXTRAE_HOME}/bin/mpi2prv -f TRACE.mpits -o petgem.prv

Extrae writes its ``TRACE.*`` files to the current directory. Open
``petgem.prv`` in Paraver with ``tests/extrae/petgem_functions.cfg``.

.. figure:: /_static/images/extrae_trace.png
   :alt: Extrae trace of a PETGEM execution
   :align: center
   :width: 100%

   Extrae trace of a run on 4 MPI tasks. Each color is an instrumented phase.
