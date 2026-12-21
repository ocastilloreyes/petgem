=======
Testing
=======

The `pytest <https://docs.pytest.org/>`_ suite under ``tests/`` covers the
five kernels. The C harnesses link against the unchanged ``src/`` files, and
the end-to-end tests run the built binaries. ``tests/README.md`` lists the
files and the exact checks.

Test levels
-----------
.. list-table::
   :header-rows: 1
   :widths: 10 30 12 48

   * - Level
     - What it checks
     - Orders
     - How
   * - 1
     - Basis functions
     - 1-6
     - C harness ``test_basis.c``
   * - 2
     - Ordering of the dofs
     - 1-6
     - C harness ``test_dofs.c``
   * - 3
     - Element matrices
     - 1-6
     - C harness ``test_elements.c``
   * - 4
     - Global assembly
     - 1-3
     - ``fm.csem`` on ``examples/fm_csem_unit_cube``
   * - 5
     - Fields at the receivers
     - 1-3
     - ``fm.csem`` with MUMPS against golden responses
   * - 5
     - Frequency sweep without Slurm
     - 1
     - ``scripts/generic/run_fm_sweep.sh``: three bundles, 2 runs at a time,
       identical responses; a missing bundle fails the sweep only
   * - 6
     - Order of accuracy (MMS)
     - 1, 3, 6
     - ``build/mms`` against golden error norms
   * - MT
     - Boundary quadrature, 1D field, boundary right-hand side
     - 1-6
     - C harnesses ``test_boundary.c``, ``test_mt1d.c``, ``test_mt_rhs.c``
   * - CSEM
     - Dipole fields in a layered VTI medium
     - -
     - C harness ``test_csem_layered.c`` against `empymod`_ and the closed-form
       whole space
   * - CSEM
     - Formulation options and background model input
     - -
     - C harness ``test_csem_background.c``; ``tests/unit/test_background_io.py``
   * - CSEM
     - Primary field, secondary right-hand side and receivers on interfaces
     - 1-3
     - C harness ``test_csem_primary.c`` on 1 and 3 ranks
   * - IM
     - Neighbor smoother: transpose (dot-product identity), fixed cells, two
       values per cell, explicit :math:`S^2` matrix
     - -
     - C harness ``test_smoother.c`` on 1 and 3 ranks
   * - CSEM
     - Response readers, total and secondary fields
     - -
     - ``tests/unit/test_responses_io.py``
   * - Pre
     - VTK view (``-output_vtk``) and conductivity summary of
       ``utils/preprocess.py``
     - -
     - ``tests/unit/test_preprocess_vtk.py``: legacy ``.vtk`` data types
       accepted by the VTK reader, ``.vtk``/``.vtu`` read back, list or range
       of the conductivity values
   * - MT
     - Half-space response
     - 2
     - ``fm.mt`` on 1 and 3 ranks
   * - IM
     - Reduced ``im_csem_block`` inversion
     - 1
     - ``im.csem``, 2 L-BFGS iterations against a golden; ``-im_restart``
       from its output on 3 ranks
   * - IM
     - Data components
     - 1
     - ``im.csem -im_gradient_check`` on ``Hy`` and ``Ex,Zxy``; 1 L-BFGS
       iteration on ``Zxy``
   * - IM
     - Entries and data misfit
     - 1
     - Two transmitters per frequency (twice the derivatives, same operator
       setups); ``-im_huber`` gradient check and L2 RMS;
       ``/observed/Ex_error`` weights
   * - IM
     - L-BFGS preconditioner
     - 1
     - ``-im_precond_probes`` 8 with 4 receivers: ``/hessian_diagonal``
       against central differences of the predicted data at two cells; 2
       preconditioned L-BFGS iterations
   * - IM
     - VTI model
     - 1
     - ``-im_anisotropy vti`` from :math:`\rho_v = 2\rho_h`: gradient checks
       of the data misfit and the objective with ``-im_lambda_anisotropy``; 2
       preconditioned L-BFGS iterations, fixed cells and
       :math:`\sigma_x = \sigma_y` kept; ``-im_restart`` on 3 ranks; an
       isotropic run on the anisotropic model stops
   * - IM
     - Jacobian
     - 1
     - ``im.csem -im_jacobian`` on ``Ex,Zxy``: 2 adjoint solves per receiver
       and frequency; :math:`J` against the adjoint gradient of a probe
       (:math:`10^{-10}`) and :math:`J\,\delta m` against central
       differences of the data; sensitivity 0 only at the fixed cells;
       ``-im_posterior`` (rank 32): posterior standard deviation at most the
       prior one
   * - IM MT
     - Layered earth with an analytic 1D response
     - 1-2
     - ``im.mt`` predictions against the 1D impedance (order 2);
       ``-im_gradient_check`` on the impedance and the tipper (2 ranks), on
       ``Zxy,Tzx,Tzy`` (3 ranks) and on ``Zxy,Zyx`` with ``-im_anisotropy vti``; ``-im_huber`` gradient check; 1 L-BFGS
       iteration; ``/hessian_diagonal`` of 64 probes against central
       differences at two cells; ``-im_jacobian`` checks on the impedance
       (2 solves per site), with the tipper (3, 3 ranks) and in VTI,
       :math:`J` of 1 and 3 ranks, memory limit; ``-im_posterior_check``
       (randomized against dense eigendecomposition) on the impedance at the
       default tolerance and at full rank and in VTI, posterior of 1 and 3
       ranks, input errors stop the run before the solves
   * - IM
     - Teams
     - 1
     - ``-petgem_teams`` 2 and 3 with the static and dynamic schedules:
       L-BFGS (CSEM, MT with an idle team), probes (isotropic, VTI),
       gradient check and Jacobian against one team; ``fm.csem`` with 2
       teams stops; ``-petgem_teams auto`` (2 teams for 2 frequencies on 4
       ranks, 1 team on 3 ranks or with ``-petgem_team_min_ranks 3``)
       against one team, and its errors; C
       harnesses ``test_teams.c`` (request, auto rule, split) and
       ``test_tasks.c``
   * - TD
     - Half-space step-on response
     - 1-2
     - ``fm.tdcsem`` against `empymod`_ (order 2), 1 and 3 ranks (order 1)
   * - TD
     - Teams
     - 1
     - Three transmitters on 2 and 3 teams and ``auto`` against one team
       (:math:`10^{-10}`); more teams than transmitters stops
   * - Secondary
     - Secondary-field formulation
     - 1
     - ``fm.csem`` and ``im.csem`` on ``examples/im_csem_block`` with the
       model and layered backgrounds, against the total field; Jacobian
       check with the model background, sensitivity equal to the total field
   * - Extrae
     - Event types and labels
     - 1
     - C harness ``test_trace.c`` (labels of every type, distinct labels of
       the phase, step and operation values); ``tests/extrae/smoke.sh``
       (traces of ``fm.csem``, ``fm.mt``, ``fm.tdcsem`` and ``im.mt`` with 2
       teams; events and report timers checked by
       ``tests/extrae/check_trace.py``) in the
       ``release-check`` job

Levels 4 and 5 stop at order 3: orders 1, 2 and 3 already have edge, face and
interior dofs, and higher orders only add more of the same. Level 6 runs the
manufactured-solution program described in :doc:`method`.

``tests/unit/test_layers.py`` checks the module layering described in
:doc:`contributing`.

Running
-------
.. code-block:: bash

   # Levels 1-3, the CSEM and MT harnesses and the Python input tests (needs PETSc and mpicc)
   pytest tests/unit

   # Levels 4-5
   bash examples/fm_csem_unit_cube/scripts/build_bundles.sh
   PETGEM_FM_CSEM=build/fm.csem PETGEM_NP=2 pytest tests/e2e

   # Level 6 (make mms)
   bash tests/mms/build_bundle.sh 4
   PETGEM_MMS=build/mms PETGEM_NP=2 pytest tests/mms

   # MT half-space
   bash tests/mt/build_bundle.sh
   PETGEM_FM_MT=build/fm.mt pytest tests/mt

   # Reduced inversion
   bash tests/im/build_bundle.sh
   PETGEM_IM_CSEM=build/im.csem pytest tests/im

   # MT inversion on a layered earth
   bash tests/im_mt/build_bundle.sh
   PETGEM_IM_MT=build/im.mt pytest tests/im_mt

   # Time-domain CSEM half-space
   bash tests/tdcsem/build_bundle.sh
   PETGEM_FM_TDCSEM=build/fm.tdcsem pytest tests/tdcsem

   # Secondary-field formulation
   bash tests/secondary/build_bundle.sh
   PETGEM_FM_CSEM=build/fm.csem PETGEM_IM_CSEM=build/im.csem pytest tests/secondary

A bare ``pytest`` runs everything available. Tests whose toolchain, binary or
bundle is missing are skipped; with the ``CI`` environment variable set they
fail instead. Without the ``PETGEM_*`` variables the binaries
are looked up in ``build/``, the current directory and ``PATH``.
``PETGEM_NP`` sets the number of MPI ranks. ``pytest -m "not slow"`` runs
only the tests that do not start a kernel.

Tolerances
----------
- Levels 1-3 check analytic properties (dof counts, reproduction of constant
  fields, partition of unity, symmetry, :math:`K_e G_e = 0`, Nédélec
  interpolation) to about ``1e-9``.
- The layered dipole matches `empymod`_ to ``1e-7`` and the closed-form whole
  space to ``1e-6`` (``2e-5`` at the source depth).
- Level 5 compares against the goldens with a relative tolerance of ``1e-3``.
- Level 6 uses ``atol + rtol*|golden|`` with ``rtol = 1e-3``, ``atol = 1e-8``,
  and requires :math:`\|Ax-b\|/\|b\| < 10^{-10}`.
- The MT half-space must give :math:`\rho = 100` Ω·m within 1 % and
  :math:`\phi_{xy} = 135^\circ`, :math:`\phi_{yx} = -45^\circ` within 0.5°.
- The reduced inversion matches its golden RMS history and model norm to
  ``rtol = 1e-8``.
- The gradient check differs from the adjoint by less than ``1e-6`` at
  :math:`\varepsilon = 10^{-3}`, and the difference falls at least 50 times
  from :math:`\varepsilon = 10^{-2}`. One L-BFGS iteration on ``Zxy`` lowers
  the RMS.
- The ``im.mt`` predictions of the layered model match the 1D
  :math:`\rho_a` within 0.2 % and the phase within 0.25°; the diagonal
  impedance stays below ``5e-3`` :math:`|Z_{xy}|` and the tipper below
  ``2e-3``. The ``im.mt`` gradient check differs from the adjoint by less
  than ``1e-6`` at :math:`\varepsilon = 10^{-4}`, and the difference falls at
  least 50 times from :math:`\varepsilon = 10^{-2}` to :math:`10^{-3}`.

Every test that solves a system uses a direct MUMPS solve, so none depends
on iterative convergence.

The goldens are regenerated only after an intended change of the results:

.. code-block:: bash

   # Regenerate the goldens of levels 4-5
   bash examples/fm_csem_unit_cube/scripts/regen_golden.sh

   # Regenerate the goldens of level 6
   bash tests/mms/regen_golden.sh

   # Regenerate the layered-dipole reference (needs empymod)
   python3 tests/csrc/make_csem_layered_reference.py

Continuous integration
----------------------
``.github/workflows/ci.yml`` checks the format of the C sources and the syntax of
the Python and shell scripts, builds the binaries and the MMS
program in the CI image with ``-Werror``, and runs one job per suite: ``unit`` (harnesses), ``e2e`` (levels 4-5),
``mms`` (level 6), ``mt``, ``im``, ``im_mt``, ``tdcsem`` and ``secondary``. On a push to ``develop``, the
jobs run only when the code or the docs change. Pull requests to ``master`` run
everything, plus ``release-check`` (version, Extrae build and smoke, Python
package) and ``container`` (the CI image converted to Apptainer builds the
``fm_csem_unit_cube`` bundle through ``scripts/mn5/sif_exec.sh``). Manual runs
select the same jobs. The ``ci-ok`` job fails unless every selected job
succeeded.

Each test job runs ``scripts/ci/run_suite.sh``, which reproduces it locally in
the CI image:

.. code-block:: bash

   docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD":/workspace -w /workspace petgem-env:latest \
       bash -c "make -j2 all mms && bash scripts/ci/run_suite.sh mt"

.. _empymod: https://doi.org/10.1190/geo2016-0626.1
