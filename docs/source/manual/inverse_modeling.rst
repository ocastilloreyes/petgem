=====================
CSEM inverse modeling
=====================

``im.csem`` recovers a conductivity model from observed data at several
frequencies: the field components :math:`E_x, E_y, E_z, H_x, H_y, H_z` and
the ratios :math:`Z_{ij} = E_i/H_j`, alone or jointly. The unknown is the
log-resistivity of every cell, except the cells of materials marked as
fixed. Each iteration solves the forward and adjoint problems for every
frequency, computes the gradient of the regularized misfit, and updates the
model with L-BFGS (see :doc:`method`).

Inputs
------
``preprocess.py -mode im.csem`` needs, besides the mesh, receivers and
starting model:

``-im_source_filename``
   One row per (frequency, record), 8 fields each:
   ``freq x y z current length dip azimuth``, with the optional
   ``transmitter`` and ``type`` columns of :doc:`formats`. The rows of one
   frequency and transmitter form one entry (one right-hand side). Entry
   ``k``, in order of first appearance, matches row ``k`` of the observed
   data. A transmitter repeated at several frequencies keeps its records.
   The entries of one frequency share the operator and its preconditioner
   setup. The run log reports the setups as ``Operator setups``.

``-observed_filename``
   One or more observed-data HDF5 files, each ``file`` or ``component:file``,
   with one ``[N_freq, N_recv]`` array per component and the frequency of each
   row (see :doc:`formats`). A file without a component prefix gives all the
   components it holds. Preprocessing checks the frequencies against the
   sources and every shape against the sources and the receivers. NaN marks a
   missing datum. Optional ``<component>_error`` arrays hold the standard
   error :math:`e` of each datum. The datum is weighted by
   :math:`1/\max(\epsilon\,|d^{\mathrm{obs}}|, e)`, with :math:`\epsilon` the
   error level. A NaN error keeps :math:`\epsilon\,|d^{\mathrm{obs}}|`.
   Without :math:`e`, a datum near a null of its field component gets a
   weight far above the rest. Set :math:`e` to the noise floor there, or
   mark the datum as missing.

``-error_level`` (optional)
   Relative noise level used to weight the misfit. It overrides the
   ``error_level`` attribute of the observed-data file.

``-background_layers_file``, ``-background_sigma_file`` (optional)
   Background model of the secondary-field formulation, as for ``fm.csem``
   (see :doc:`formats`). ``-background_sigma_file`` has one row per material
   of the inversion mesh.

Materials with a non-zero ``fixed`` column in ``sigmas.txt`` (for example,
air) are held fixed: their cells are neither updated nor smoothed (see
:doc:`method`). Their ids are stored in the bundle. The ``sigmas.txt`` values
of all materials form the starting model.

Kernel options
--------------
``im.csem`` takes the common options of :doc:`overview` and the following.
Defaults apply when an option is set neither in the parameter file nor on the
command line.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56

   * - Option
     - Default
     - Meaning
   * - ``-im_max_iter``
     - 80
     - Maximum number of L-BFGS iterations.
   * - ``-im_lbfgs_memory``
     - 5
     - Number of correction pairs kept by L-BFGS.
   * - ``-im_lambda``
     - 0.1
     - Tikhonov regularization weight.
   * - ``-im_anisotropy``
     - ``iso``
     - Model parameters per cell: ``iso``, :math:`\log\rho`; ``vti``,
       :math:`\log\rho_h` and :math:`\log\rho_v` (see :doc:`method`). The
       starting model must have :math:`\sigma_x = \sigma_y = \sigma_z` for
       ``iso`` and :math:`\sigma_x = \sigma_y` for ``vti``.
   * - ``-im_lambda_anisotropy``
     - 0
     - Weight :math:`\lambda_a` of :math:`\lambda_a \|x_h - x_v\|^2/N`,
       which keeps :math:`\rho_v/\rho_h` close to the starting model. With 0,
       :math:`\rho_h` and :math:`\rho_v` are independent and an anomaly can be
       split between them. :math:`\lambda_a > 0` damps :math:`x_h - x_v` first
       in the cells where :math:`2\lambda_a/N` exceeds the data diagonal
       :math:`D` (``/hessian_diagonal``); a large :math:`\lambda_a` gives every
       cell the starting ratio, also a target with another anisotropy. Needs
       ``-im_anisotropy vti``.
   * - ``-im_error_level``
     - 0.01
     - Relative data error. Overrides the value in the bundle. With
       ``/observed/<component>_error``, the floor of the standard errors.
   * - ``-im_huber``
     - 0 (L2)
     - Huber threshold, in data errors. Weighted residuals above it enter the
       misfit linearly (see :doc:`method`). For Gaussian errors a fraction
       :math:`e^{-c^2/2}` of the data lies above :math:`c` (13.5 % for 2,
       1.1 % for 3). The RMS and the ``-im_rms_tol`` target stay L2;
       the ``-im_rms_rtol`` stall test follows the RMS of the Huber misfit.
   * - ``-im_gtol``
     - 1e-5
     - Stop when the ratio :math:`|g|/|x|` of the gradient norm to the model
       norm falls below this value.
   * - ``-im_rms_tol``
     - 0 (off)
     - Stop when the RMS misfit falls below this value.
   * - ``-im_rms_rtol``
     - 1e-3
     - Stop when the relative RMS improvement stays below this value for
       ``-im_rms_stall_window`` iterations. 0 disables it.
   * - ``-im_rms_stall_window``
     - 3
     - Iterations used by ``-im_rms_rtol``.
   * - ``-im_precond_probes``
     - 0 (off)
     - Probes :math:`K` of the Gauss-Newton diagonal :math:`D` that scales the
       initial inverse Hessian of L-BFGS (see :doc:`method`). Each estimate
       costs one forward solve per frequency and :math:`K` adjoint solves per
       frequency, reported as ``L-BFGS H0 solves``. :math:`D` is written as
       ``/hessian_diagonal``. Needs ``-im_lambda`` > 0.
   * - ``-im_precond_power``
     - 0.5
     - Exponent :math:`p` of the diagonal :math:`(D + 2\lambda/N)^{-p}`
       (:math:`2\times 2` cell blocks with ``-im_anisotropy vti``, see
       :doc:`method`), in (0, 1].
   * - ``-im_precond_refresh``
     - 0 (once)
     - Iterations between estimates of :math:`D`. With 0, :math:`D` is
       estimated once, at the starting model.
   * - ``-im_fixed_materials``
     - from bundle
     - Comma-separated material ids to hold fixed. Overrides the bundle.
   * - ``-im_snapshot_interval``
     - 0 (off)
     - Write a VTU snapshot of the model every N accepted steps, and of the
       last one.
   * - ``-im_restart``
     - none
     - Start from ``/log_perturbation`` of a previous inversion output of the
       same bundle and ``-im_anisotropy``, on any number of ranks. The L-BFGS
       memory starts empty.
   * - ``-im_data_components``
     - ``Ex``
     - Comma-separated data components fitted jointly: ``Ex``, ``Ey``,
       ``Ez``, ``Hx``, ``Hy``, ``Hz``, ``Zxx``, ``Zxy``, ``Zyx``, ``Zyy``.
   * - ``-im_observed_mode``
     - ``external``
     - ``external`` reads ``/observed/<component>`` from the bundle (or from
       ``-im_observed_file``). ``fm_native`` reads an ``fm.csem`` output
       file, using transmitter ``k`` as frequency row ``k``.
   * - ``-im_observed_file``
     - the bundle
     - File with the observed data. Required with ``fm_native``. Noise is
       not added by the kernel.
   * - ``-im_gradient_check``
     - off
     - Compare the adjoint derivative of the data misfit with central
       differences at the starting model, write the result and stop. See
       `Gradient check`_.
   * - ``-im_gradient_check_eps``
     - ``1e-1,1e-2,1e-3,1e-4``
     - Step sizes of the gradient check and of ``-im_jacobian_check``, in
       :math:`\log\rho`.
   * - ``-im_jacobian``
     - off
     - Compute the Jacobian of the data and the sensitivity of every model
       value at the starting model (or the ``-im_restart`` model), write them
       and stop. See `Jacobian and sensitivity`_.
   * - ``-im_jacobian_check``
     - off
     - Compare the Jacobian with the adjoint gradient and
       :math:`J\,\delta m` with central differences of the data.
   * - ``-im_jacobian_write``
     - off
     - Write :math:`J` to the output file.
   * - ``-im_jacobian_batch``
     - ``16``
     - Adjoint right-hand sides per solve of the Jacobian.
   * - ``-im_jacobian_memory``
     - ``1``
     - Memory limit of the Jacobian per rank, in GiB, with the posterior
       when requested. The run stops before the first solve when the
       estimate is larger.
   * - ``-im_posterior``
     - off
     - With ``-im_jacobian``: linearized posterior of the regularized
       problem, prior and posterior standard deviations of every model value.
       Needs ``-im_lambda`` > 0. See `Linearized posterior`_.
   * - ``-im_posterior_rank``
     - ``0``
     - Most eigenpairs of the randomized eigendecomposition. 0: the most
       whose basis fits ``-im_jacobian_memory`` on rank 0, at most the
       number of real data rows.
   * - ``-im_posterior_tol``
     - ``0.03``
     - Eigenvalue below which the eigendecomposition stops (10 Ritz values
       below it).
   * - ``-im_posterior_modes``
     - ``0``
     - Leading eigenvectors written.
   * - ``-im_posterior_psf``
     - none
     - Points ``x,y,z,...`` (at most 16) whose cells get a point-spread
       function. A point in a fixed cell stops the run before the first
       solve.
   * - ``-im_posterior_check``
     - off
     - Compare with the dense eigendecomposition of the data-space matrix
       (one product per data row; small problems).

The field formulation options ``-csem_formulation``, ``-csem_primary`` and
``-csem_background_file`` are those of ``fm.csem`` (see :doc:`fd_modeling`).
With ``-csem_formulation secondary``, the background conductivity is compared
with the starting model, :math:`\mathbf{E}_p` is computed on the free cells and
on the cells that differ from the background, and the predicted data are the
total fields. With ``-csem_primary layered``, the cells that contain the
transmitters must be fixed.

Parameter file
--------------
``preprocess.py -mode im.csem`` writes:

.. code-block::

   -input_filename <case_dir>/<input_filename>
   -dm_mat_type is
   -ksp_type fgmres
   -pc_type bddc
   -pc_bddc_use_deluxe_scaling 1
   -pc_bddc_coarse_pc_type lu
   -ksp_rtol 1.0e-10
   -im_max_iter                150
   -im_lbfgs_memory            5
   -im_lambda                  0.1
   -im_gtol                    1.0e-5
   -im_rms_tol                 1.05
   -im_snapshot_interval       1
   -output_dir <case_dir>/
   -output_filename responses_p<order>

``-im_error_level`` and ``-im_fixed_materials`` are left out because their
values come from the bundle. To use MUMPS instead of BDDC, see
:doc:`solver`.

Running
-------
.. code-block:: bash

   # Run the inversion
   mpirun -n 4 build/im.csem -options_file params.txt -im_max_iter 30

   # Run the inversion with several components
   mpirun -n 4 build/im.csem -options_file params.txt -im_data_components Ex,Zxy

The bundle may hold more components than the run fits. Only those named by
``-im_data_components`` are read.

Output
------
``<output_dir>/<output_filename>.h5`` holds the recovered conductivity, the
model vector, the RMS history and the predicted data of each fitted
component. The conductivity and the model vector follow the cell order of
the bundle mesh, whatever the number of ranks. Snapshots go to
``<output_dir>/snapshots/``. See :doc:`formats`.

Gradient check
--------------
``-im_gradient_check`` perturbs :math:`\log\rho` of the cells that are not
fixed along a smooth direction :math:`\delta m` and compares, for each step
:math:`\varepsilon`,

.. math::

   \frac{\Phi_d(m + \varepsilon\,\delta m) - \Phi_d(m - \varepsilon\,\delta m)}{2\varepsilon}
   \quad\text{with}\quad \nabla\Phi_d \cdot \delta m,

where :math:`\Phi_d` is the data misfit and the right-hand side comes from
the adjoint solve. The model smoothing is not applied. A second table,
"Objective gradient check", compares the gradient that L-BFGS receives with
central differences of the objective :math:`\Phi(x)` along the same
direction, at :math:`x = \delta m/2`. It includes the model smoother and the
regularization. In both tables the relative difference should fall as
:math:`\varepsilon^2` until round-off. The tables are printed in the run log
and written to ``<output_dir>/<output_filename>.h5`` (see :doc:`formats`). No
inversion is run.

.. code-block:: bash

   # Check the gradient
   mpirun -n 4 build/im.csem -options_file params.txt -im_data_components Zxy \
       -im_gradient_check -im_gradient_check_eps 1e-2,1e-3

Jacobian and sensitivity
------------------------
``-im_jacobian`` computes, at the starting model or the ``-im_restart``
model, :math:`J_{jm} = w_j\,\partial d_j/\partial m` for every datum of the
fitted components and every model value :math:`m` (:math:`\log\rho` of a
cell, or :math:`\log\rho_h` and :math:`\log\rho_v` with
``-im_anisotropy vti``), with :math:`w_j` the data weight, and the
sensitivity :math:`s_m = \sum_j |J_{jm}|^2`. Rows of fixed cells and columns
of missing data are 0 (see :doc:`method`). No inversion is run.

The cost is one adjoint solve per vector of a basis of the adjoint sources
of each receiver and frequency, whatever the number of cells and of
transmitters: one per fitted field for ``im.csem`` (1 for ``Ex``, 2 for
``Ex,Zxy``), 2 per site for the ``im.mt`` impedances and 3 with the tipper.
:math:`J` is held in memory, 16 bytes per model value and complex datum,
distributed over the ranks by cells. The run log prints the estimate per
rank; above ``-im_jacobian_memory`` the run stops before the first solve.

.. code-block:: bash

   # Jacobian and sensitivity of an inversion result, with the check
   mpirun -n 4 build/im.csem -options_file params.txt -im_data_components Ex,Zxy \
       -im_restart outputs/responses_p2.h5 -output_filename jacobian_p2 \
       -im_jacobian -im_jacobian_check -im_gradient_check_eps 1e-1,1e-2,1e-3

The products are ``/sensitivity`` and ``/predicted_<component>`` in
``<output_dir>/<output_filename>.h5``, ``/jacobian`` with
``-im_jacobian_write``, and ``<output_filename>_sensitivity.pvtu`` with the
cell fields ``rho`` and ``sensitivity`` (see :doc:`formats`). In the check,
both relative errors should fall as :math:`\varepsilon^2` until round-off;
the adjoint one is of the order of the solver tolerance.

Linearized posterior
--------------------
``-im_posterior`` adds, after the Jacobian, the Gaussian posterior of the
problem linearized at that model, with the prior that the regularization
defines (:math:`\lambda`, and :math:`\lambda_a` in VTI; see :doc:`method`).
It is the uncertainty of the regularized inversion: a smaller
:math:`\lambda` gives a wider prior and a wider posterior. The standard
deviation is the spread about the model of the run. It does not include the
bias of the regularization, so the error against the true model can exceed
it, and the map shows where the model is constrained relative to the rest.
The data weights are taken as inverse standard errors, so the model should
fit the data at an RMS of about 1.

The eigendecomposition uses products with the stored :math:`J` and no
further solves. Its rank grows by blocks of 32 until the eigenvalues fall
below ``-im_posterior_tol``. The run log prints the rank, the eigenvalue
range, the number of eigenvalues above 1 (directions determined by the data),
the rank limit and whether the tolerance or the limit stopped it. Rank 0
holds the basis (real data rows × rank values) and, with
``-im_posterior_check``, the dense matrix (real data rows squared). The
memory estimate is that of rank 0, with its share of :math:`J`.

.. code-block:: bash

   # Uncertainty and resolution of an inversion result
   mpirun -n 4 build/im.csem -options_file params.txt -im_restart outputs/responses_p2.h5 \
       -output_filename posterior_p2 -im_jacobian -im_posterior -im_posterior_modes 5 \
       -im_posterior_psf 0,0,-200,500,0,-400

The products are ``/prior_std`` and ``/posterior_std`` (standard deviation of
:math:`\log_{10}\rho`, decades), ``/posterior_eigenvalues``,
``/posterior_modes`` and ``/posterior_psf`` in the output file, and the same
fields in ``<output_filename>_sensitivity.pvtu`` (see :doc:`formats`). The
ratio of the posterior to the prior standard deviation shows where the data
constrain the model. A point-spread function is the response of the
linearized estimate to a unit change of :math:`\log\rho` in the cell of the
point; its spread shows the resolution length there.

Teams
-----
``-petgem_teams G`` splits the MPI ranks into G teams of consecutive ranks.
Each team loads the mesh on its ranks and solves whole frequencies (a task:
every entry of one frequency, one operator setup); the misfit, gradient,
predicted data, Gauss-Newton probes and Jacobian columns of all teams are
summed. Team 0 runs L-BFGS, writes every output and prints the log, which
adds a ``Teams`` section with the time of the tasks of each team.
Results agree with one team to rounding.

- G must divide the number of ranks and be given on the command line or in
  the ``PETGEM_TEAMS`` environment variable, not in a parameter file. G = 1
  (default) is the run without teams.
- ``-petgem_teams auto`` takes the largest divisor of the number of ranks
  that does not exceed the number of frequencies (``fm.tdcsem``: of
  transmitters), read from the bundle of ``-input_filename`` (command line,
  ``-options_file`` on the command line, or ``PETSC_OPTIONS``). The log shows
  the choice and the ranks per team under ``Teams (auto)``. The rule ignores
  memory: ``-petgem_team_min_ranks n`` (same sources, default 1) keeps at
  least n ranks per team, e.g. the ranks of one node when one frequency
  needs a node's memory. The ``Memory`` section of a short run gives the
  peak per rank and per node.
- A team should hold whole sockets (the log warns otherwise): with
  ``srun --distribution=block:block --hint=nomultithread``, ranks per team a
  multiple of the ranks per socket. Ranks not bound to cores count as one
  socket per node. ``--hint=nomultithread`` gives each rank
  ``--cpus-per-task`` physical cores; with ``--cpu-bind=cores`` on nodes with
  hyperthreading, ``--cpus-per-task=2`` gives one core and its sibling thread,
  and the ranks of a node fill the first socket only. Without Slurm,
  ``mpirun`` with consecutive ranks on consecutive cores gives the same
  layout: Open MPI ``--map-by core --bind-to core``, MPICH
  ``-bind-to core -map-by core`` (with a hostfile for several nodes).
- Memory per node is that of one frequency on the ranks of a team, so G
  teams need G times the nodes of one run of the same team size. A G above
  the number of frequencies leaves teams idle.
- ``-petgem_team_schedule static`` (default) assigns the tasks by decreasing cost
  to the least loaded team and reassigns them after an evaluation when the
  measured times lower the largest team load by more than 5 %. A
  reassignment that does not lower the measured load by 2.5 % at the next
  evaluation is undone, and the assignment is then kept (the times of a task
  also depend on the nodes of its team).
  ``-petgem_team_schedule dynamic`` gives each task to the next team that is
  free, for costs that change between evaluations (iterative solves); the
  sums then follow the order in which the tasks complete.

``fm.csem`` and ``fm.mt`` solve one frequency per run;
``scripts/mn5/run_fm_sweep.slurm`` (Slurm) and
``scripts/generic/run_fm_sweep.sh`` (``mpirun``, optionally one hostfile per
run) run the bundles of a sweep concurrently.
``fm.tdcsem`` splits its transmitters between the teams (see
:doc:`td_modeling`).

.. _csem-inverse-examples:

Examples
--------
``examples/im_csem_block`` and ``examples/im_csem_checkerboard`` run the full
inversion workflow on synthetic data:

.. code-block::

   true model -> fm.csem -> synthetic observations + noise -> im.csem -> recovered model

No observed data is shipped. The forward stage produces it, so each run
exercises the whole chain. Both cases share the scripts in
``examples/shared/`` and the same layout. Their ``README.md`` files describe
every file.

Common setup
~~~~~~~~~~~~
- A 100 Ω·m half-space under air (``1e8`` Ω·m), with ``z = 0`` at the
  surface and ``z`` negative downward.
- One x-directed electric dipole at ``(0, -4000, 0)`` m, unit current and
  length.
- 441 receivers on a 21 × 21 surface grid.
- Frequencies 1, 10, 50, 100, 300, 800 and 1500 Hz.
- 1 % Gaussian noise on the real and imaginary parts of :math:`E_x`, with a
  fixed seed stored in ``observed.h5``.
- Inversion from a uniform 100 Ω·m model with :math:`\lambda = 0.1`. Only the
  ``INVERT`` region is updated. Air and background are fixed in
  ``survey/sigmas_im.txt``.
- L-BFGS memory 5, initial inverse Hessian scaled with 8 probes
  (``-im_precond_probes 8``, ``-im_precond_power 0.5``) and
  ``-ksp_rtol 1e-8`` (``configs/params_im.txt``).
- Second-order basis functions (:math:`p=2`).

Each case has two meshes built from one ``geometry/mesh.geo``:
``mesh.msh`` (``AIR``, ``BG``, ``INVERT``) for the inversion and
``mesh_true.msh`` (adding the bodies) for the true model. The bodies are
assigned by re-tagging cells after meshing, so both meshes have the same
topology. ``scripts/build_meshes.py -verify`` checks the shipped tags and
``-force`` re-meshes (needs Gmsh).

Running
~~~~~~~
From the repository root, for ``im_csem_block`` (the same for
``im_csem_checkerboard``):

.. code-block:: bash

   # Build PETGEM
   make

   # Simulate the true model
   bash examples/im_csem_block/scripts/build_bundles.sh fm
   (cd examples/im_csem_block && sbatch --account=<account> --qos=<queue> scripts/run_fm.slurm)

   # Build the observed data
   bash examples/im_csem_block/scripts/make_observations.sh

   # Run the inversion
   bash examples/im_csem_block/scripts/build_bundles.sh im
   (cd examples/im_csem_block && sbatch --account=<account> --qos=<queue> scripts/run_im.slurm)

   # Check the recovered model against reference/
   python3 examples/im_csem_block/scripts/analyze_inversion.py \
       -run_dir examples/im_csem_block/outputs \
       -reference examples/im_csem_block/reference/reference_metrics.json

   # Plot the RMS history and the model sections
   python3 examples/shared/postprocessing_im.py examples/im_csem_block

Each script stops if the products of the previous stage are missing. Without
Slurm, run the kernel line of the ``.slurm`` script with ``mpirun -n <ranks>``
in place of ``srun``. The jobs use BDDC (``configs/solver_bddc.txt``).
``SOLVER=mumps`` in the environment of ``sbatch`` selects
``configs/solver_mumps.txt``.

``analyze_inversion.py`` prints the metrics and reports **PASS** when they are
within the tolerances of ``reference_metrics.json``. The reference runs used
112 MPI tasks. The L-BFGS path follows the iterative solves, which depend on
the domain decomposition, so compare runs at that rank count. Two runs of the
same job follow the same RMS for the first tens of steps and can end a few
steps apart.

``reference/`` also holds the L-BFGS log (``lbfgs_log.txt``, one row per
accepted step) and the RMS history (``rms_history.txt``, one row per
objective-gradient evaluation). The second is longer because it includes the
rejected line-search trials.

Conductive block (``examples/im_csem_block``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
A 200 m cube of 10 Ω·m centered at ``(0, 0, -200)`` m, top 100 m below the
surface. Receivers cover ``x, y`` in ``[-200, 200]`` m at 20 m spacing.

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Quantity
     - Reference run
   * - RMS of the true model
     - 0.994
   * - Initial / final RMS
     - 11.058 / 1.0488
   * - Termination
     - ``CONVERGED_RMSTOL`` after 30 steps (33 evaluations)
   * - Minimum recovered resistivity
     - 4.47 Ω·m (true 10 Ω·m)
   * - Lateral / vertical offset of the conductor
     - 4.1 m / +9.5 m (shallower)
   * - Conductor volume (ρ < 30 Ω·m)
     - 5.44 × 10⁶ m³ (true 8.0 × 10⁶)

The conductor is found at the right place, slightly shallow and with 68 % of
the true volume. The minimum is a single cell below the true 10 Ω·m. Source
and receivers lie on the surface, so the airwave dominates the data and the
depth resolution is limited.

.. figure:: /_static/images/im_block_rms.png
   :alt: RMS misfit of every objective-gradient evaluation
   :align: center
   :width: 50%

   RMS misfit of every objective-gradient evaluation.

.. figure:: /_static/images/im_block_section.png
   :alt: Recovered resistivity, section ``y = 0``
   :align: center
   :width: 50%

   Recovered resistivity at the last step (iteration 30), section ``y = 0``.
   Dashed lines: true body.

Checkerboard (``examples/im_csem_checkerboard``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Four 200 m cubes at 100 to 300 m depth with 100 m gaps: two conductors
(10 Ω·m) at ``(+150, -150)`` and ``(-150, +150)`` m and two resistors
(1000 Ω·m) at ``(+150, +150)`` and ``(-150, -150)`` m. Receivers cover
``x, y`` in ``[-500, 500]`` m at 50 m spacing.

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Quantity
     - Reference run
   * - RMS of the true model
     - 0.9864
   * - Initial / final RMS
     - 6.1086 / 1.0500
   * - Termination
     - ``CONVERGED_RMSTOL`` after 26 steps (27 evaluations)
   * - Conductors C1 / C2, mean resistivity
     - 21.5 / 20.3 Ω·m (true 10)
   * - Resistors R1 / R2, mean resistivity
     - 196.8 / 197.5 Ω·m (true 1000)
   * - Wrong-sign cells inside the true bodies
     - 0 of 6330

All four bodies come back with the right sign and position. The conductors
recover more of their contrast than the resistors.

.. figure:: /_static/images/im_checkerboard_rms.png
   :alt: RMS misfit of every objective-gradient evaluation
   :align: center
   :width: 50%

   RMS misfit of every objective-gradient evaluation.

.. figure:: /_static/images/im_checkerboard_section.png
   :alt: Recovered resistivity, section ``z = -200`` m
   :align: center
   :width: 50%

   Recovered resistivity at the last step (iteration 26), section
   ``z = -200`` m. Dashed lines: true bodies.
