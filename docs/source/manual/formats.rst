============
Data formats
============

This page documents the files **PETGEM** reads and writes: the text and HDF5
inputs consumed by ``utils/preprocess.py``, the input bundle it produces, and
the files written by ``fm.csem``, ``fm.tdcsem``, ``fm.mt``, ``im.csem`` and
``im.mt``.
The HDF5 files use PETSc's viewer layout. The Python readers in
:doc:`python_api` return NumPy arrays.

Conductivity table (``sigmas.txt``)
-----------------------------------
A whitespace-delimited text table of per-material conductivity, passed via
``-sigma_file`` (relative to ``-case_dir``). The row index is the **0-based
material id**. For a Gmsh mesh this is ``material_id = gmsh:physical - 1``. For
a VTK mesh the distinct cell-data region codes are mapped to rows in ascending
order. See :doc:`meshing`. ``#`` comments and blank lines are allowed.

.. code-block::

   # sigma_x sigma_y sigma_z [fixed]
   0.1 0.1 0.1 1     # material 0 - held fixed during inversion (e.g. air)
   1.0 1.0 1.0 0     # material 1 - invertible
   2.0 2.0 2.0       # material 2 - 'fixed' column omitted -> defaults to 0

- ``sigma_x sigma_y sigma_z`` - the diagonal conductivity (S/m). Use equal
  values for an isotropic material.
- ``fixed`` (optional 4th column) - a non-zero value marks the material as held
  fixed during inversion. Forward modeling ignores it. Every row must have the
  same number of columns.

Sources
-------
Two layouts are accepted and auto-detected. The canonical one carries the
frequency on **every row** (8 fields):

.. code-block::

   freq x_pos y_pos z_pos current length dip_angle azimuth_angle
   ...

The legacy forward layout - a lone frequency line followed by 7-field rows - is
also accepted and converted to the same representation on read:

.. code-block::

   2
   1750.0 1750.0 -975.0 1. 1. 0. 0.

Fields are: frequency (Hz), position ``x y z`` (m), ``current`` (A), ``length``
(m), ``dip_angle`` and ``azimuth_angle`` (degrees). Two optional columns follow,
on every row or on none:

- ``transmitter`` - 1-based id. The records of a transmitter are summed into
  one right-hand side (a grounded wire or a loop given as segments) and must
  carry the same current. Without it every row is a transmitter.
- ``type`` - a word: ``electric`` (``e``, default), ``magnetic`` (``m``) or
  ``wire`` (``w``). Without ``transmitter`` each typed row is its own
  transmitter.

.. code-block::

   # freq x y z current length dip azimuth transmitter type
   1.0  -50 0 0  1  100  0  0   1  wire
   1.0   50 0 0  1  100  0  0   1  wire
   1.0    0 0 30 1  314  90 0   2  magnetic

.. list-table::
   :header-rows: 1
   :widths: 14 86

   * - Type
     - Right-hand side of the record
   * - ``electric``
     - Point dipole of moment :math:`I L \mathbf{d}` at ``x y z``:
       :math:`\langle N_j, I L \mathbf{d} \rangle`. Exact for a wire segment
       lying on a mesh edge at order 1.
   * - ``magnetic``
     - Point magnetic dipole of moment :math:`I A \mathbf{d}` at ``x y z``,
       with ``length`` the effective area :math:`A` (m², turns included):
       :math:`I A\, \mathbf{d} \cdot (\nabla \times N_j)`. A loop that lies
       in one cell gives the same right-hand side (Stokes). Small loops,
       tTEM and airborne transmitters.
   * - ``wire``
     - Straight segment of length ``length`` along :math:`\mathbf{d}`,
       centered at ``x y z``, carrying :math:`I` along :math:`\mathbf{d}`:
       :math:`I \int N_j \cdot \mathbf{d}\, dl`, integrated exactly on each
       piece of the segment inside a cell. The wire need not follow the mesh,
       it must stay inside it.

:math:`\mathbf{d} = (\cos a \cos \delta, \sin a \cos \delta, \sin
\delta)` with azimuth :math:`a` and dip :math:`\delta`.
``petgem.wireSourceRows(vertices, current, freq, transmitter, closed)`` turns a
polyline into ``wire`` rows.

Frequency-domain forward modeling (``-source_filename``) uses a single frequency shared by all
transmitters. Inverse modeling (``-im_source_filename``) carries one row per
``(frequency, record)``: the rows of one frequency and transmitter form one
entry, and entry ``k`` (in order of first appearance) matches row ``k`` of the
observed data.

Time-domain modeling (``-mode fm.tdcsem``) takes 7 fields per row, without the
frequency, followed by the optional ``transmitter`` and ``type`` columns:

.. code-block::

   x_pos y_pos z_pos current length dip_angle azimuth_angle [transmitter] [type]
   ...

Source waveform (``-tdcsem_waveform_filename``, time-domain only)
-----------------------------------------------------------------
Two columns, time (s) and the current normalized by the transmitter current.
``#`` comments are allowed. Times increase strictly and the first value of
``s`` is 0.

.. code-block::

   # t (s)  s(t)
   0.0     0.0
   1.0e-6  1.0

MT frequency (``-mt_frequency_filename``, MT only)
--------------------------------------------------
The frequencies (Hz): one for ``fm.mt``, one or more for ``im.mt``. ``#``
comments are allowed.

.. code-block::

   # Frequency (Hz)
   2.0

Receivers (``-receiver_filename``)
----------------------------------
Receiver positions, one Cartesian point per row. Columns may be separated by
whitespace **or** commas. ``#`` comments and blank lines are allowed.

.. code-block::

   x y z
   ...

Observed data (``-observed_filename``, inverse only)
----------------------------------------------------
The inversion target, in HDF5. Each entry of ``-observed_filename`` is ``file``
or ``component:file``, the component being one of ``Ex``, ``Ey``, ``Ez``,
``Hx``, ``Hy``, ``Hz``, ``Zxx``, ``Zxy``, ``Zyx``, ``Zyy``
(:math:`Z_{ij} = E_i/H_j`) for ``im.csem``, and one of ``Zxx``, ``Zxy``,
``Zyx``, ``Zyy``, ``Tzx``, ``Tzy`` (the MT impedance and tipper) for
``im.mt``. NaN marks a missing datum.

- ``/<component>`` - complex ``[N_freq, N_recv]`` dataset (``complex128``,
  stored as an ``{r, i}`` compound), one per component. Row order matches the
  inverse sources. Column order matches the receiver list. All components
  present are read unless the entry names one. Real-valued datasets are
  rejected.
- ``/frequencies`` - the frequency of each row (Hz). Required. Preprocessing
  checks it row by row against the inverse sources (``im.csem``) or the MT
  frequencies (``im.mt``).
- optional root attribute ``error_level`` - the relative noise level
  (``im.csem``).
- optional ``/<component>_error`` - real ``[N_freq, N_recv]`` standard errors
  of ``/<component>`` (see :doc:`inverse_modeling` and
  :doc:`mt_inverse_modeling`). NaN leaves the error level (``im.csem``) or the
  floors (``im.mt``).

``utils/make_observed.py`` writes this file from ``fm.csem`` responses, and
``utils/make_observed_mt.py`` from ``fm.mt`` responses, one per frequency,
with the ``/<component>_error`` standard errors of the ``im.mt`` floors.
``utils/convert_observed.py`` writes it from text files, one per component,
with one row per frequency:

.. code-block::

   freq  Re(d_1) Im(d_1)  Re(d_2) Im(d_2)  ...  Re(d_N) Im(d_N)

and, with ``-errors component:file``, the standard errors from text files of
one row per frequency, ``freq e_1 e_2 ... e_N``.

.. code-block:: bash

   # Convert text data
   python3 utils/convert_observed.py -input ex:observed_ex.dat zxy:observed_zxy.dat \
       -output_filename observed.h5 -error_level 0.05

   # Build the input bundle
   python3 utils/preprocess.py -mode im.csem ... -observed_filename observed.h5

Background model (``-background_layers_file``, ``-background_sigma_file``)
--------------------------------------------------------------------------
The background conductivity of the secondary-field formulation
(``fm.csem`` and ``im.csem``, see :doc:`method`). Either file, or both, can be
given. ``-csem_primary`` selects the one used.

``-background_layers_file`` is a layered VTI model, one row per layer from top
to bottom. ``#`` comments and blank lines are allowed:

.. code-block::

   # z_top  sigma_h  [sigma_v]
   inf      1e-8              # air
   0        3.3333            # sea water
   -1000    1.0      0.5      # sediments (VTI)

- ``z_top`` - height of the top of the layer (m, z up): ``inf`` for the first
  layer, then strictly decreasing.
- ``sigma_h sigma_v`` - horizontal and vertical conductivity (S/m).
  ``sigma_v`` defaults to ``sigma_h``.

``-background_sigma_file`` has the format and rows of ``sigmas.txt``: one
background conductivity per material id of the mesh. The ``fixed`` column is
ignored.

Preprocessing embeds them into the bundle under ``/background`` and writes
``-csem_formulation secondary`` into the parameter file.
``petgem.readBackgroundLayers`` reads the layer file and
``petgem.writeBackgroundPayload`` adds ``/background`` to an existing bundle
or to a separate file (``-csem_background_file``).

Input bundle (``-input_filename``, default ``input.h5``)
--------------------------------------------------------
``utils/preprocess.py`` writes a single HDF5 bundle that the kernel reads in
full. All modes share the same skeleton - mesh, model, order, and receivers.
CSEM runs add ``/sources``, inverse runs also ``/observed`` and ``/im_meta``,
MT runs ``/mt``, and time-domain runs ``/sources`` and ``/tdcsem``.

.. list-table::
   :header-rows: 1
   :widths: 30 12 58

   * - Group / dataset
     - Mode
     - Contents
   * - DMPlex blocks
     - all
     - The mesh, written by PETSc's DMPlex viewer into its own top-level groups
       (``topology``, ``topologies``, ``geometry``, ``labels``). The per-cell
       model - ``sigma_x, sigma_y, sigma_z`` plus the material id - is the
       ``model_data`` Vec stored with them. Read back by the kernel. The exact
       nesting is PETSc's, not **PETGEM**'s.
   * - ``/order``
     - all
     - Polynomial order (length-1 Vec)
   * - ``/receivers``
     - all
     - Receiver positions, flattened ``[N_recv * 3]``
   * - ``/sources/*``
     - fm, im, td
     - Transmitters, as separate Vecs: ``freq``, ``position`` (flattened),
       ``current``, ``length``, ``dipAngle``, ``azimuthAngle`` - one entry each
       per record. ``freq`` is 0 in time-domain bundles. The optional
       ``transmitter`` Vec holds the 0-based transmitter of each record: the
       records of a transmitter are summed into one right-hand side and one
       ``/sources/src{k}`` output group (im.csem: one entry per frequency and
       transmitter). The optional ``type`` Vec holds 0 (electric dipole),
       1 (magnetic dipole) or 2 (wire). Without it every record is an
       electric dipole.
   * - ``/observed/<component>``
     - inverse
     - Observed data, one dataset per component. The ``@error_level``
       attribute of ``/observed`` holds the relative noise level
       (``im.csem``), ``/observed/<component>_error`` the standard errors
   * - ``/im_meta/fixed_materials``
     - inverse
     - 0-based material ids held fixed (int32)
   * - ``/mt/freq``
     - mt
     - Frequencies (Vec; length 1 for ``fm.mt``)
   * - ``/tdcsem/time``, ``/tdcsem/waveform``
     - td
     - Waveform sample times (s) and normalized current
   * - ``/background/layer_ztop``, ``/background/layer_sigma``
     - fm, im
     - Layered background (optional): top of each layer (m, first ``+inf``)
       and ``sigma_h, sigma_v`` per layer, flattened ``[2 * N_layers]``
   * - ``/background/material_sigma``
     - fm, im
     - Background conductivity per material (optional):
       ``sigma_x, sigma_y, sigma_z``, flattened ``[3 * N_materials]``

``petgem.readBundle(path)`` reads a CSEM bundle and returns ``receivers``
(``[N_recv, 3]``), ``order``, ``frequency`` (of the first transmitter) and
``sources`` (``[N_src, 8]``).

Output files
------------
Every kernel writes ``{output_dir}/{output_filename}.h5``, with the same
provenance attributes on the root group:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Root attribute
     - Meaning
   * - ``petgem_version``
     - Version of the code that produced the file
   * - ``simulation_type``
     - ``fm.csem``, ``fm.tdcsem``, ``fm.mt``, ``im.csem`` or ``im.mt`` - which kernel wrote it
   * - ``input_filename``
     - Path of the input bundle (which carries the mesh, model, and geometry)
   * - ``order``
     - Polynomial order actually used
   * - ``ksp_type`` / ``pc_type``
     - Solver and preconditioner from the options database, including
       command-line overrides (``default`` when unset)
   * - ``mpi_tasks``
     - Number of MPI ranks
   * - ``date``
     - Execution timestamp

Each kernel adds its own attributes, listed below.

Frequency-domain CSEM responses (``fm.csem``)
*********************************************
Layout::

    /                              root attrs (shared provenance block above)
    /sources/src1/                 per-source attrs: source_type ("electric dipole",
                                   "magnetic dipole", "wire" or "mixed"), current;
                                   grouped records: num_records, summed length
    /sources/src1/fields/Ex        complex PETSc Vec, length N_recv
    /sources/src1/fields/Ey
    /sources/src1/fields/Ez
    /sources/src1/fields/Hx
    /sources/src1/fields/Hy
    /sources/src1/fields/Hz
    /sources/src1/secondary_fields/Ex   secondary formulation only: E - E_p, H - H_p
    ...
    /sources/src2/                 (one such group per transmitter)
    ...

Additional root attributes: ``num_sources``, ``frequency`` (the run's operating
frequency), and ``formulation`` (``secondary``, absent for the total field).
``fields`` holds the total fields in both formulations.

Per-source attributes (``/sources/src{k}``, ``k`` 1-based): ``frequency``,
``x_pos``, ``y_pos``, ``z_pos``, ``current``, ``length``, ``dip_angle``,
``azimuth_angle``.

``petgem.readResponses(path, source=k)`` returns the six fields of transmitter
``k`` with its attributes. ``petgem.readAllResponses(path)`` returns all of
them (see :doc:`python_api`). Both take ``group="secondary_fields"``.

Time-domain CSEM responses (``fm.tdcsem``)
******************************************
Fields at every computed time step. Each field is a PETSc Vec with block size
``N_times``, stored as an ``[N_recv, N_times]`` dataset, with a trailing
real/imaginary axis on complex builds (the imaginary part is zero).

Layout::

    /                              root attrs (shared provenance block above)
    /times                         sample times (s), length N_times
    /sources/src1/                 per-source attrs
    /sources/src1/fields/Ex        [N_recv, N_times]
    /sources/src1/fields/Ey
    /sources/src1/fields/Ez
    /sources/src1/fields/dBxdt     dB/dt = -curl E (T/s)
    /sources/src1/fields/dBydt
    /sources/src1/fields/dBzdt
    /sources/src2/                 (one such group per transmitter)
    ...

Additional root attributes: ``num_sources``, ``num_times``.

Per-source attributes (``/sources/src{k}``, ``k`` 1-based): ``x_pos``,
``y_pos``, ``z_pos``, ``current``, ``length``, ``dip_angle``,
``azimuth_angle``.

``petgem.readTdResponses(path, source=k)`` returns the times and the six
fields of transmitter ``k`` as real arrays (see :doc:`python_api`).

MT responses (``fm.mt``)
************************
Fields of both polarizations and the MT transfer functions at the receivers.
Every dataset is a complex PETSc Vec of length ``N_recv``. Apparent resistivity
and phase are real values stored in the real part.

Layout::

    /                              root attrs (shared provenance block above)
    /polarizations/x/fields/Ex     x-polarization fields: Ex Ey Ez Hx Hy Hz
    ...
    /polarizations/y/fields/Ex     y-polarization fields: Ex Ey Ez Hx Hy Hz
    ...
    /impedance/xx                  Z_xx  (also xy, yx, yy)
    /apparent_resistivity/xx       rho_xx in Ohm.m  (also xy, yx, yy)
    /phase/xx                      phi_xx in degrees, atan2(Im Z, Re Z)  (also xy, yx, yy)
    /tipper/x                      T_x  (also y)

Additional root attributes: ``frequency``, ``num_receivers``.

The phase follows the :math:`e^{-i\omega t}` convention with :math:`z` up (a
half-space gives ``phi_xy = 135``, ``phi_yx = -45``). See :doc:`method`.

Inversion results (``im.csem``, ``im.mt``)
******************************************
Layout::

    /                              root attrs (shared provenance block above)
    /conductivity                  recovered model, 3 components per cell, bundle cell order
    /log_perturbation              model parameters x, bundle cell order; (num_cells, 2) with -im_anisotropy vti
    /hessian_diagonal              Gauss-Newton diagonal D of the L-BFGS H0 (-im_precond_probes), same layout
    /rms_history                   RMS misfit, one entry per objgrad evaluation
    /grad_norm_history             gradient norm, one entry per accepted iteration
    /predicted_<component>         each fitted component of the recovered model, (num_frequencies, num_receivers)

Additional root attributes: ``num_frequencies``, ``lambda``, ``anisotropy`` (``iso`` or
``vti``), ``lambda_anisotropy`` (``vti`` only), ``huber``, ``error_level``
(``im.csem``) or ``error_floor_z`` and ``error_floor_t`` (``im.mt``),
``num_iterations``, ``num_objgrad_evaluations``, ``convergence_reason``,
``data_components``, ``rms_predicted``.

``/predicted_<component>`` comes from one extra forward solve per frequency on
the recovered model, after the optimization. Rows follow the order of the
sources (``im.csem``) or of the frequencies (``im.mt``), columns the order of
the receivers, as in ``/observed/<component>``.
``rms_predicted`` is the RMS of all of them against the observed data.

``/hessian_diagonal`` is the last estimate of :math:`D` (see :doc:`method`),
with respect to the model parameters, 0 on the fixed cells.

With ``-im_anisotropy vti`` the two values of a cell in ``/log_perturbation``
and ``/hessian_diagonal`` are those of :math:`\log\rho_h` and
:math:`\log\rho_v`, in this order; the off-diagonal of the :math:`2\times 2`
cell blocks of the preconditioner is not written.

``num_iterations`` counts accepted L-BFGS steps. ``num_objgrad_evaluations``
counts objective-gradient evaluations and is the length of ``/rms_history``.
It is larger because it includes rejected line-search trials, so
``/rms_history`` is not monotone.
``/grad_norm_history`` has one entry per accepted step, plus one for the
starting model. It is the Euclidean norm of the gradient with respect to the
model parameters. The run log prints it as ``|g|``, next to the ratio
``|g|/|x|`` used by ``-im_gtol``.

With ``-im_gradient_check`` the file holds only the check, one entry per
step, and the root attribute ``data_components``::

    /gradient_check_eps                 step sizes
    /gradient_check_fd                  central difference of the data misfit in log(rho)
    /gradient_check_adjoint             adjoint directional derivative
    /gradient_check_objective_fd        central difference of the objective in x
    /gradient_check_objective_gradient  directional derivative of the L-BFGS gradient

With ``-im_jacobian`` the file holds the Jacobian products at the model of
the run (the starting model or the ``-im_restart`` model)::

    /conductivity                  model, 3 components per cell, bundle cell order
    /log_perturbation              model parameters x, same layout as above
    /sensitivity                   s_m = sum_j |J_jm|^2 per model value, 0 on the fixed cells, layout of /log_perturbation
    /predicted_<component>         each fitted component of the model, (num_frequencies, num_receivers)
    /jacobian                      J_jm = w_j dd_j/dlog(rho) (-im_jacobian_write), (num_cells, num_data) complex, bundle cell order
    /jacobian_check_eps            step sizes of -im_jacobian_check
    /jacobian_check_fd_error       |J dm - w (d(m + eps dm) - d(m - eps dm)) / (2 eps)| / |w (...) / (2 eps)| per step
    /prior_std                     prior standard deviation of log10(rho) (-im_posterior), layout of /log_perturbation
    /posterior_std                 posterior standard deviation of log10(rho), layout of /log_perturbation
    /posterior_eigenvalues         eigenvalues theta_i of J C_m J^T, descending
    /posterior_modes               w_i / sqrt(theta_i) in log10(rho) (-im_posterior_modes), (num_cells, nc num_modes), bundle cell order
    /posterior_psf                 point-spread functions (-im_posterior_psf), (num_cells, nc nc num_points), bundle cell order
    /posterior_psf_points          x, y, z of every point
    /posterior_psf_cells           bundle cell index of every point

Root attributes: the provenance block, ``num_frequencies``, ``anisotropy``,
``error_level`` or ``error_floor_z`` and ``error_floor_t``,
``data_components``, ``rms_predicted``, ``jacobian_data`` (complex data
:math:`N_d`), ``jacobian_adjoint_solves``, and with ``-im_jacobian_check``
``jacobian_check_adjoint_error``. Column :math:`j` of ``/jacobian`` is datum
``(i * num_frequencies + k) * num_receivers + r`` of component :math:`i`,
row :math:`k` and receiver :math:`r` of ``/predicted_<component>``; columns
of missing data are 0. With ``-im_anisotropy vti`` a row holds the
:math:`N_d` values of :math:`\log\rho_h` and then those of
:math:`\log\rho_v`, ``(num_cells, 2 N_d)``. The file
``{output_dir}/{output_filename}_sensitivity.pvtu``, with one
``_rRRRR.vtu`` piece per rank, has the cell fields ``rho`` and
``sensitivity``, and ``rho_v`` and ``sensitivity_v`` with
``-im_anisotropy vti``.

With ``-im_posterior`` the root attributes add ``posterior_precision``
(:math:`N_d/N`, the prior precision is this times :math:`\lambda I + \lambda_a
A`), ``posterior_rank``, ``posterior_rank_limit`` (largest basis),
``posterior_converged`` (1 when the tolerance
stopped the eigendecomposition), ``posterior_products``, ``posterior_tol``,
``lambda`` (and ``lambda_anisotropy`` in VTI), and with
``-im_posterior_check`` ``posterior_check_eigenvalue_error`` (of the largest
eigenvalue), ``posterior_check_std_error`` (of the largest prior standard
deviation) and ``posterior_check_psf_error`` (of the largest value).
``nc`` is 1, or 2 in VTI. Column ``i`` of ``/posterior_modes`` is mode ``i``,
values ``v * num_modes + i`` of a row with ``v`` the value of the cell
(:math:`\rho_h`, :math:`\rho_v`). Column ``p * nc + a`` of
``/posterior_psf`` is the response to a unit change of value ``a`` in the
cell of point ``p``, in the same row layout. With one column the dataset has
one dimension. The VTU adds ``prior_std``, ``posterior_std``, ``mode_<i>``
and ``psf_<p>`` (the response of value ``a`` to value ``a``), each with a
``_v`` field in VTI.

With ``-im_snapshot_interval N`` the kernel also writes the model every N
accepted steps, and the last accepted step, to ``snapshots/`` under the output
directory. If no step is accepted, ``iter0000`` holds the initial model::

    {output_dir}/snapshots/iter0001.pvtu       (open this in ParaView)
    {output_dir}/snapshots/iter0001_r0000.vtu  (one piece per rank)

Each snapshot has the cell field ``rho`` (resistivity in Ohm.m, the
horizontal one :math:`1/\sigma_x`), and ``rho_v`` (:math:`1/\sigma_z`) with
``-im_anisotropy vti``. The
directory name is fixed, so runs that share an output directory overwrite each
other's snapshots. A run on fewer ranks than a previous one leaves the extra
pieces of the old run in place. Clear the directory between runs.
