============
Installation
============

**PETGEM** is built with ``make`` against an existing PETSc installation. It targets Linux
systems. A Docker image with the full dependency stack is provided.

Requirements
------------
- `PETSc <https://petsc.org/release/>`_ built with MPI and **complex** scalars.
  The Docker image configures it with:

  .. code-block:: bash

     # Configure PETSc with complex scalars
     ./configure --with-cc=gcc --with-cxx=g++ --with-fc=gfortran \
                 --download-mpich --download-fblaslapack \
                 --with-scalar-type=complex --with-64-bit-indices \
                 --download-mumps --download-scalapack --download-ptscotch \
                 --download-hdf5 --download-triangle --download-cmake \
                 --with-debugging=0 --with-fortran-bindings=0

- ``petsc4py`` (used by the Python preprocessing).
- `Gmsh <http://gmsh.info/>`_ - mesh generation.
- Python 3 with ``numpy``, ``h5py``, ``meshio``; ``matplotlib`` for the example
  post-processing scripts, ``pytest`` for the test suite.
- `Extrae <https://tools.bsc.es/extrae>`_ - optional, for performance tracing
  (``make USE_EXTRAE=1``).
- ``doxygen`` plus the packages in ``docs/requirements.txt`` - optional, to
  build the documentation.

The Makefile reads ``PETSC_DIR``, and ``PETSC_ARCH`` for a PETSc built in its
source tree (a ``--prefix`` install needs only ``PETSC_DIR``). It stops with
an error if ``PETSC_DIR`` does not point at a PETSc installation.

Docker
------
``docker/Dockerfile`` builds the image: PETSc (complex scalars), Gmsh,
Extrae, and the Python stack. ``docker/ci-image.txt`` holds the reference of the
published image used by the CI. The repository is mounted, not copied:

.. code-block:: bash

   # Get the code
   git clone https://github.com/ocastilloreyes/petgem.git
   cd petgem

   # Get the image
   docker pull "$(cat docker/ci-image.txt)"
   docker tag "$(cat docker/ci-image.txt)" petgem-env

   # Start a container with the repository mounted
   docker run --rm -it -u $(id -u):$(id -g) -v $(pwd):/workspace -w /workspace petgem-env bash

   # Build PETGEM inside the container
   make

To build the image locally instead of pulling it:

.. code-block:: bash

   # Build the image
   docker build -t petgem-env -f docker/Dockerfile .

See :doc:`quickstart` for a first run.

Building
--------
``make`` builds all six binaries into ``build/``:

- ``build/fm.csem`` - frequency-domain CSEM forward kernel
- ``build/fm.tdcsem`` - time-domain CSEM forward kernel
- ``build/fm.mt`` - MT forward kernel
- ``build/im.csem`` - CSEM inverse kernel
- ``build/im.mt`` - MT inverse kernel
- ``build/petgem`` - dispatcher

With ``USE_EXTRAE=1`` the binaries are suffixed ``.extrae``
(``build/fm.csem.extrae``, ...). A single binary can be built on its own, e.g.
``make build/fm.csem``.

Makefile targets
****************

.. list-table::
   :header-rows: 1

   * - Target
     - Description
   * - ``all`` (default)
     - Build ``fm.csem``, ``fm.tdcsem``, ``fm.mt``, ``im.csem``, ``im.mt`` and ``petgem``
   * - ``mms``
     - Build the verification program ``build/mms`` (see :doc:`testing`)
   * - ``clean``
     - Remove ``build/`` and object files
   * - ``docs``
     - Build the HTML documentation (Doxygen XML, API pages, Sphinx)
   * - ``docs_pdf``
     - Build the PDF documentation (needs ``xelatex`` and ``latexmk``)
   * - ``clean_doc``
     - Remove generated documentation artifacts
   * - ``help``
     - List targets and build options

Build options
*************
Set as ``make <target> OPTION=1``:

.. list-table::
   :header-rows: 1

   * - Option
     - Description
   * - ``USE_EXTRAE=1``
     - Build with Extrae instrumentation (requires ``EXTRAE_HOME``)
   * - ``USE_INTEL=1``
     - Force Intel compiler flags. They are detected from PETSc's ``$(PCC)``.
       ``USE_INTEL=0`` forces gcc flags.
   * - ``V=1``
     - Echo full compiler and linker command lines
   * - ``NO_COLOR=1``
     - Disable colored build output

MareNostrum 5 (MN5)
-------------------
MareNostrum 5 (MN5) is the supercomputer of the Barcelona Supercomputing
Center (BSC). ``scripts/mn5`` holds the scripts that build PETSc and PETGEM on
it and run the kernels with Slurm. They load Environment Modules (``oneapi``,
``hdf5``, ``cmake``) and use Intel MPI. Module lists, compilers and paths are
environment variables of the scripts, so other Slurm systems can reuse them.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Script
     - Purpose
   * - ``compile_petsc.sh``
     - Builds and installs one PETSc version (complex scalars, 64-bit indices,
       MUMPS, MKL) and writes its ``petgem_env.sh`` (modules and
       ``PETSC_DIR``). The ``petsc4py`` step adds petsc4py to the install.
   * - ``build_petgem.sh``
     - Builds one copy of PETGEM in its ``build/`` against one PETSc install
   * - ``set_env.sh``
     - Loads the PETSc environment of a copy. The job scripts source it.
   * - ``run_fm_sweep.slurm``
     - Frequency sweep of ``fm.csem`` or ``fm.mt`` in one allocation
   * - ``run_extrae.slurm``
     - Extrae trace of a kernel run
   * - ``sif_exec.sh``, ``run_sif.slurm``
     - Commands inside the Singularity image (see below)

The job scripts of ``scripts/mn5`` and ``examples/`` hold the placeholders
``<ACCOUNT>`` and ``<QUEUE>``. The account and the QoS are given to ``sbatch``:

.. code-block:: bash

   # From an example directory
   sbatch --account=<account> --qos=<queue> scripts/run_fm.slurm

   # Or once per session
   export SBATCH_ACCOUNT=<account> SBATCH_QOS=<queue>

Builds
******
Each PETGEM version is a separate copy of the repository named
``petgem_v<version>`` (the version of ``include/version.h``), built in its own
``build/`` against one PETSc install of ``scripts/mn5/compile_petsc.sh``.
The PETSc source of each version is unpacked in ``$PETSC_BASE/petsc-v<version>``:

.. code-block:: text

   $PETSC_BASE/petsc-v3.26.0/install/petgem_env.sh    # compile_petsc.sh
   $PETSC_BASE/petsc-current -> petsc-v3.26.0/install
   $PETSC_BASE/petgem_v2.2.0/build/                   # build_petgem.sh
       fm.csem  im.csem  fm.mt  im.mt  fm.tdcsem  petgem  petsc_prefix

.. code-block:: bash

   export PETSC_BASE=/gpfs/scratch/<group>/$USER
   cd $PETSC_BASE/petgem_v2.2.0

   # PETSc (login node, once per PETSc version)
   PETSC_VERSION=3.26.0 bash scripts/mn5/compile_petsc.sh

   # PETGEM (login node, once per copy)
   PETSC_VERSION=3.26.0 bash scripts/mn5/build_petgem.sh

``build_petgem.sh`` stops when the directory name does not match the version
(a suffix after ``-`` or ``_`` is accepted). It records the PETSc install in
``build/petsc_prefix`` and rebuilds from scratch when the PETSc install
changes. ``scripts/mn5/set_env.sh`` of the same copy loads that install
(``PETSC_PREFIX`` and ``PETSC_VERSION`` take precedence). The job scripts of
the examples run the binaries of ``build/`` and source ``set_env.sh`` of the
copy they are submitted from.

Singularity/Apptainer
*********************
Preprocessing needs Gmsh, petsc4py, meshio and h5py. On MN5 they come from the
image of the CI (see Docker above) converted to Singularity. The login nodes of
MN5 have no internet access, so the image is built on another machine and
copied:

.. code-block:: bash

   # On a machine with Apptainer and internet
   apptainer build petgem-env.sif "docker://$(cat docker/ci-image.txt)"

   # Or from the local docker image, with the Apptainer container
   docker run --rm --privileged -v /var/run/docker.sock:/var/run/docker.sock \
       -v "$PWD":/work -w /work ghcr.io/apptainer/apptainer:latest \
       apptainer build petgem-env.sif docker-daemon://petgem-env:latest

``scripts/mn5/sif_exec.sh`` runs any command inside the image, with the same
paths as outside it (the repository, the current directory and
``/gpfs/scratch`` and ``/gpfs/projects`` are bound). ``scripts/mn5/run_sif.slurm``
runs it as a one-node job, for meshes that exceed a login node:

.. code-block:: bash

   # Login node
   bash scripts/mn5/sif_exec.sh python3 utils/preprocess.py -mode fm.csem ...

   # Compute node, from the repository root (2 GB per core: --cpus-per-task
   # sets the memory)
   sbatch --account=<account> --qos=<queue> --cpus-per-task=32 --export=ALL,PETGEM_DIR=$PWD \
       scripts/mn5/run_sif.slurm bash examples/fm_mt_hill/scripts/build_bundles.sh 2 4

``SIF`` selects the image (default ``petgem-env.sif`` in the repository) and
``SIF_BIND`` the extra bind paths. The host environment is not passed to the
container. The kernels of the image use its MPICH, without Slurm or fabric
support, so simulations on MN5 use the native build.

Python helpers
--------------
The scripts under ``utils/`` run directly from a clone and always use the code
next to them, so no install step is required:

.. code-block:: bash

   # Run a helper script from the clone
   python3 utils/preprocess.py -mode fm.csem ...

To import the package as ``petgem`` from your own scripts:

.. code-block:: bash

   # Install the Python package
   pip install -e .
