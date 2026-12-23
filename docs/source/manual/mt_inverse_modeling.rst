===================
MT inverse modeling
===================

``im.mt`` recovers a conductivity model from MT transfer functions at several
frequencies: the impedance :math:`Z_{xx}, Z_{xy}, Z_{yx}, Z_{yy}` and the
tipper :math:`T_{zx}, T_{zy}`, alone or jointly. The forward problem is that
of ``fm.mt`` (see :doc:`mt_modeling`): both polarizations are solved together,
as a two-column right-hand side, at every frequency. The unknown, the
regularization and the L-BFGS update are those of ``im.csem`` (see
:doc:`inverse_modeling` and :doc:`method`).

Inputs
------
``preprocess.py -mode im.mt`` needs, besides the mesh, receivers and
starting model:

``-mt_frequency_filename``
   The frequencies (Hz), one or more values, ``#`` comments allowed. Row
   ``k`` of the observed data matches frequency ``k``.

``-observed_filename``
   One or more observed-data HDF5 files, each ``file`` or ``component:file``,
   with one complex ``[N_freq, N_recv]`` array per transfer function
   (``Zxx``, ``Zxy``, ``Zyx``, ``Zyy``, ``Tzx``, ``Tzy``), optional real
   ``<component>_error`` arrays of standard errors, and the frequency of each
   row (see :doc:`formats`). Preprocessing checks the frequencies and every
   shape. NaN marks a missing datum.

``utils/make_observed_mt.py`` builds this file from ``fm.mt`` runs of a true
model, one per frequency, with Gaussian noise of the standard errors of the
floors below:

.. code-block:: bash

   # Synthetic observed data from fm.mt runs at 0.1, 1 and 10 Hz
   python3 utils/make_observed_mt.py -case_dir <case> -pattern "outputs/fm_mt_f{freq}.h5" \
       -freqs 0.1,1,10 -seed 7 -output_filename outputs/observed_mt.h5

The observed data are in the PETGEM frame: :math:`x`, :math:`y` horizontal,
:math:`z` up, and the :math:`e^{-i\omega t}` convention, as in the ``fm.mt``
output. Data in another convention are converted before preprocessing.

Materials with a non-zero ``fixed`` column in ``sigmas.txt`` (for example,
air) are held fixed, as in ``im.csem``.

Error model
~~~~~~~~~~~
The misfit of datum :math:`d` is :math:`|(d_{obs} - d)/s|^2`, with the
standard error

.. math::

   s_{Z_{ij}} = \max\left(e_{Z_{ij}},\; f_Z \sqrt{|Z^{obs}_{xy}\,Z^{obs}_{yx}|}\right),
   \qquad
   s_{T_{zj}} = \max\left(e_{T_{zj}},\; f_T\right),

where :math:`e` is the ``<component>_error`` value (0 when absent),
:math:`f_Z` and :math:`f_T` are the floors ``-im_mt_error_floor_z`` and
``-im_mt_error_floor_t``, and the observed :math:`Z_{xy}`, :math:`Z_{yx}` are
those of the same receiver and frequency. When either of them is missing, the
impedance floor is relative to :math:`|Z^{obs}_{ij}|`. A datum with a zero
standard error stops the run.

Fixed cells
~~~~~~~~~~~
The boundary field of ``fm.mt`` on the lateral faces
(:math:`\Gamma_2`-:math:`\Gamma_5`, see :doc:`method`) is the 1D solution of
the layered conductivity of those faces, and the bottom face :math:`\Gamma_6`
takes :math:`H = 0`. The cells with a face on :math:`\Gamma_2`-:math:`\Gamma_6`
are therefore always fixed, so the right-hand side does not depend on the free
cells. ``-im_mt_core_box`` also fixes every cell whose centroid lies outside a
box, for example the padding region. The run log reports both counts.

Kernel options
--------------
``im.mt`` takes the common options of :doc:`overview`, the teams of
:doc:`inverse_modeling` (``-petgem_teams``, ``-petgem_team_schedule``), the
inversion options of :doc:`inverse_modeling` (``-im_max_iter``,
``-im_lbfgs_memory``, ``-im_lambda``, ``-im_anisotropy``,
``-im_lambda_anisotropy``, ``-im_gtol``, ``-im_rms_tol``, ``-im_rms_rtol``,
``-im_rms_stall_window``, ``-im_fixed_materials``,
``-im_snapshot_interval``, ``-im_restart``, ``-im_huber``,
``-im_precond_probes``, ``-im_precond_power``, ``-im_precond_refresh``,
``-im_observed_file``, ``-im_gradient_check``, ``-im_gradient_check_eps``,
``-im_jacobian``, ``-im_jacobian_check``, ``-im_jacobian_write``,
``-im_jacobian_batch``, ``-im_jacobian_memory``, ``-im_posterior``,
``-im_posterior_rank``, ``-im_posterior_tol``, ``-im_posterior_modes``,
``-im_posterior_psf``, ``-im_posterior_check``) and the following.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Option
     - Default
     - Meaning
   * - ``-im_mt_components``
     - ``Zxx,Zxy,Zyx,Zyy``
     - Comma-separated transfer functions fitted jointly: ``Zxx``, ``Zxy``,
       ``Zyx``, ``Zyy``, ``Tzx``, ``Tzy``.
   * - ``-im_mt_error_floor_z``
     - 0.05
     - Impedance floor :math:`f_Z`, relative to
       :math:`\sqrt{|Z_{xy} Z_{yx}|}`.
   * - ``-im_mt_error_floor_t``
     - 0.02
     - Tipper floor :math:`f_T`, absolute.
   * - ``-im_mt_core_box``
     - none
     - ``xmin,xmax,ymin,ymax,zmin,zmax`` (m). Cells with the centroid outside
       are fixed.

Parameter file
--------------
``preprocess.py -mode im.mt`` writes the inversion block of ``im.csem`` and
the direct solver of ``fm.mt``:

.. code-block::

   -input_filename <case_dir>/<input_filename>
   -dm_mat_type aij
   -ksp_type preonly
   -pc_type lu
   -pc_factor_mat_solver_type mumps
   -im_max_iter                150
   -im_lbfgs_memory            5
   -im_lambda                  0.1
   -im_gtol                    1.0e-5
   -im_rms_tol                 1.05
   -im_snapshot_interval       1
   -output_dir <case_dir>/
   -output_filename responses_p<order>

Running
-------
.. code-block:: bash

   # Run the inversion on the full impedance tensor
   mpirun -n 4 build/im.mt -options_file params.txt -im_max_iter 30

   # Run the inversion on the off-diagonal impedance and the tipper
   mpirun -n 4 build/im.mt -options_file params.txt -im_mt_components Zxy,Zyx,Tzx,Tzy

Output
------
``<output_dir>/<output_filename>.h5`` has the layout of the ``im.csem``
output, with ``simulation_type = im.mt``, one ``predicted_<component>``
dataset per fitted transfer function and the ``error_floor_z`` and
``error_floor_t`` attributes in place of ``error_level``. See :doc:`formats`.

Gradient check
--------------
``-im_gradient_check`` compares the adjoint gradient with central differences,
as in ``im.csem`` (see :doc:`inverse_modeling`).

.. code-block:: bash

   # Check the gradient
   mpirun -n 4 build/im.mt -options_file params.txt -im_mt_components Tzx,Tzy \
       -im_gradient_check -im_gradient_check_eps 1e-2,1e-3

Jacobian and sensitivity
------------------------
``-im_jacobian`` computes the Jacobian of the fitted transfer functions and
the sensitivity of every cell, as in ``im.csem`` (see
:doc:`inverse_modeling`), with 2 adjoint solves per site and frequency for
the impedances and 3 with the tipper. ``-im_posterior`` adds the linearized
posterior (prior and posterior standard deviations, modes and point-spread
functions).

.. code-block:: bash

   # Sensitivity and uncertainty of the recovered model
   mpirun -n 4 build/im.mt -options_file params.txt -im_restart outputs/responses_p2.h5 \
       -output_filename jacobian_p2 -im_jacobian -im_posterior

.. _mt-inverse-examples:

Examples
--------
Trapezoidal hill (``examples/im_mt_hill``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
``examples/im_mt_hill`` inverts synthetic data of the trapezoidal hill of
``examples/fm_mt_hill`` (see :ref:`mt-examples`) at 244 sites and six
frequencies from 1 Hz to 300 Hz, in two stages:

- ``topo``: the true model is the 100 Ω·m earth and hill, the data are
  computed on the inversion mesh with standard errors of 5 %, and the
  inversion starts from a 1000 Ω·m core. The exact answer is 100 Ω·m.
- ``block``: a 10 Ω·m block below the hill is recovered from data computed on
  a mesh that conforms to it, with standard errors of 2.5 %, starting from
  100 Ω·m.

Only the core volume of the inversion mesh is free. Air and the earth around
it are fixed through the ``fixed`` column of the conductivity table. ``scripts/check_meshes.py`` measures the topographic
signal, the modeling error of the inversion mesh, the signal of the block and
the discretization error at the sites from the symmetry of the hill. The
case ``README.md`` lists the steps.

.. figure:: /_static/images/im_mt_hill_topo.png
   :alt: True and recovered resistivity of the topo stage
   :align: center
   :width: 100%

   Stage ``topo``: true (left) and recovered (right) resistivity at the last
   step (iteration 66), section ``y = 0`` (top) and slice ``z = -250`` m
   (bottom). RMS 16.32 at the 1000 Ω·m start, 0.9997 at the end.

.. figure:: /_static/images/im_mt_hill_block.png
   :alt: True and recovered resistivity of the block stage
   :align: center
   :width: 100%

   Stage ``block``: true (left) and recovered (right) resistivity at the last
   step (iteration 3), section ``y = 0`` (top) and slice ``z = -750`` m
   (bottom). Dashed lines: true block. RMS 1.27 at the start, 1.04 at the end.
