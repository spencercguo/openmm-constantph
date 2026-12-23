Installation and Build Guide
============================

OpenMM Constant pH consists of two repositories:

- **Workflow package (``omm_cph``):**
  `spencercguo/openmm-constantph <https://github.com/spencercguo/openmm-constantph>`__
- **OpenMM C++ and GPU fork:**
  `spencercguo/openmm (branch cphmd-aho2022) <https://github.com/spencercguo/openmm/tree/cphmd-aho2022>`__

Because ``ConstantPHForce`` modifies core OpenMM nonbonded and PME kernels, you
must compile OpenMM from the ``cphmd-aho2022`` fork rather than using a standard
upstream OpenMM package.

Prerequisites
-------------

Install the minimal system toolchain for your operating system before building:

.. list-table::
   :header-rows: 1
   :widths: 20 30 30 20

   * - Component
     - macOS (Apple Silicon)
     - Linux (NVIDIA CUDA)
     - Notes
   * - C++ compiler
     - Apple ``clang++`` via ``xcode-select --install``
     - ``g++`` 8 or newer
     - Requires C++17 and AVX intrinsics (``_mm256_setr_m128i``)
   * - GPU toolchain
     - Apple Metal and OpenCL frameworks (Xcode Command Line Tools)
     - NVIDIA driver (``nvidia-smi``) and CUDA Toolkit (``nvcc``)
     - CPU-only builds work without a GPU
   * - Package manager
     - `Pixi <https://pixi.sh>`__ (recommended) or Conda/Mamba
     - `Pixi <https://pixi.sh>`__ (recommended) or Conda/Mamba
     - Pixi locks all build and Python dependencies in ``pixi.lock``

Install with Pixi (recommended)
-------------------------------

`Pixi <https://pixi.sh>`__ provisions the locked ``conda-forge`` build and
runtime environment defined in ``pyproject.toml`` and ``pixi.lock`` (Python
3.11--3.13, CMake, Ninja, SWIG, Doxygen, Cython, NumPy, SciPy, pytest, and an
editable install of ``omm_cph``). Pixi activation also configures
``OPENMM_PLUGIN_DIR`` (and ``LD_LIBRARY_PATH`` on Linux) automatically.

1. Install Pixi:

   .. code-block:: bash

      # macOS (Homebrew)
      brew install pixi

      # macOS or Linux (installer script)
      curl -fsSL https://pixi.sh/install.sh | bash

2. Clone ``openmm-constantph`` and create the environment:

   .. code-block:: bash

      git clone https://github.com/spencercguo/openmm-constantph.git
      cd openmm-constantph
      pixi install

3. Clone the OpenMM fork, configure CMake and Ninja, compile the C++ libraries
   and platform plugins, and install the Python bindings into the Pixi prefix:

   .. code-block:: bash

      pixi run build

   By default, ``scripts/build_openmm.sh`` clones
   ``https://github.com/spencercguo/openmm.git`` (branch ``cphmd-aho2022``) into
   ``openmm/`` if it is not already present, enables ``Metal``, ``OpenCL``, and
   ``CPU`` on Apple Silicon macOS, and enables ``CUDA`` (when ``nvcc`` is
   detected) and ``CPU`` on Linux.

4. Run incremental rebuilds or pass custom CMake options as needed:

   .. code-block:: bash

      # Fast incremental rebuild after editing C++ or kernel source files
      pixi run build-openmm

      # Reconfigure with custom build flags (for example, enable CTest or OpenCL)
      BUILD_TESTING=ON BUILD_OPENCL=ON BUILD_JOBS=8 pixi run configure
      pixi run build-openmm

   Supported environment overrides for ``scripts/build_openmm.sh`` include
   ``OPENMM_REPO``, ``OPENMM_BRANCH``, ``OPENMM_DIR``, ``BUILD_DIR``,
   ``INSTALL_DIR``, ``BUILD_JOBS``, ``BUILD_TESTING``,
   ``BUILD_C_FORTRAN_WRAPPERS``, ``BUILD_OPENCL``, ``BUILD_CUDA``, and
   ``BUILD_METAL``.

Google Colab and Linux CUDA quickstart
--------------------------------------

On a Linux GPU host or Google Colab runtime with ``g++``, ``nvidia-smi``, and
``nvcc`` available, you can automate Pixi installation, the OpenMM CUDA build,
platform verification, the test suite, and the scaling benchmark with one
command:

.. code-block:: bash

   bash <(curl -fsSL https://raw.githubusercontent.com/spencercguo/openmm-constantph/main/scripts/colab_cuda_verify.sh)

From inside an existing clone, run ``bash scripts/colab_cuda_verify.sh``.

Manual installation without Pixi (optional)
-------------------------------------------

If you prefer an existing Conda environment or Python virtual environment
instead of Pixi, build the OpenMM fork manually with CMake and install
``omm_cph`` with ``pip``.

1. Ensure the following build tools are available in your active environment:
   ``cmake`` (>= 3.24), ``ninja`` (or ``make``), ``swig`` (>= 4.1), ``doxygen``,
   ``cython`` (>= 3.0), ``numpy`` (>= 1.24), ``scipy`` (>= 1.10),
   ``setuptools``, and ``wheel``.

2. Clone both repositories:

   .. code-block:: bash

      git clone https://github.com/spencercguo/openmm-constantph.git
      cd openmm-constantph
      git clone -b cphmd-aho2022 https://github.com/spencercguo/openmm.git openmm

3. Configure, compile, and install OpenMM and its Python bindings into your
   active prefix (for example ``$CONDA_PREFIX`` or ``/usr/local/openmm``):

   .. code-block:: bash

      export OPENMM_INSTALL_DIR="${CONDA_PREFIX:-$PWD/openmm/install}"

      cmake -S openmm -B openmm/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="${OPENMM_INSTALL_DIR}" \
        -DPYTHON_EXECUTABLE="$(which python)" \
        -DSWIG_EXECUTABLE="$(which swig)" \
        -DDOXYGEN_EXECUTABLE="$(which doxygen)" \
        -DOPENMM_BUILD_CPU_LIB=ON \
        -DOPENMM_BUILD_PME_PLUGIN=ON \
        -DOPENMM_BUILD_PYTHON_WRAPPERS=ON \
        -DOPENMM_BUILD_CUDA_LIB=ON      # Set OFF on macOS; enable OPENMM_BUILD_METAL_LIB=ON on Apple Silicon

      cmake --build openmm/build --target install -j
      cmake --build openmm/build --target PythonInstall -j

4. Install ``omm_cph`` in editable mode:

   .. code-block:: bash

      pip install --no-build-isolation -e .

5. Export runtime library paths if you installed OpenMM outside a Conda
   environment:

   .. code-block:: bash

      export OPENMM_PLUGIN_DIR="${OPENMM_INSTALL_DIR}/lib/plugins"
      export LD_LIBRARY_PATH="${OPENMM_INSTALL_DIR}/lib:${LD_LIBRARY_PATH:-}"   # Linux

Verify your installation
------------------------

Confirm that Python imports the compiled OpenMM fork and detects all expected
platforms, then run the test suite:

.. code-block:: bash

   # Inspect the loaded OpenMM path and available platforms
   pixi run verify-platforms

   # Run fast pure-Python workflow unit tests
   pixi run test-unit

   # Run the full multi-platform test suite
   pixi run test

   # Override target platforms explicitly
   OMM_CPH_PLATFORMS=Reference,CPU pixi run test

Build the documentation locally
-------------------------------

To build this HTML documentation site locally (running Doxygen for the C++ API
and Sphinx for the guides and Python API):

.. code-block:: bash

   pixi run docs

The compiled site is written to ``docs/_build/html/index.html``.

Troubleshooting
---------------

``Unable to determine number of GPU cores`` on macOS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A macOS application sandbox or restricted subprocess environment is blocking
Metal and OpenCL device queries. Run tests and benchmarks in a standard
interactive terminal session.

``All Forces must have identical exclusions``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

OpenMM requires every ``NonbondedForce`` and ``CustomNonbondedForce`` in a
``System`` to share identical exclusion lists. Always build ``ConstantPHForce``
through :meth:`omm_cph.builder.ConstantPHBuilder.build_constant_ph_force`, which
synchronizes all exceptions and exclusions automatically. If you assemble forces
manually, add every ``NonbondedForce`` exception pair as an exclusion on every
``CustomNonbondedForce`` before creating a ``Context``.

``Lambda coordinate ... left parameterized bounds (-0.15, 1.15)``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A :math:`\lambda` coordinate drifted outside its valid parameterized domain.
Common causes include using uncalibrated ``[0.0]`` polynomial coefficients,
skipping minimization or frozen-:math:`\lambda` equilibration, choosing a
``lambdaMass`` that is too small for the timestep, or using too few ``BUF``
buffer particles so :math:`\lambda_{\mathrm{buf}}` saturates. Calibrate
``dvdl_coefficients`` for your force field and cutoff settings, minimize with
``freeze_lambda=True``, and verify the buffer count with
:meth:`omm_cph.builder.ConstantPHBuilder.recommended_buffer_count`.

Missing ``ConstantPHForce`` or stale CMake cache
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Verify with ``pixi run verify-platforms`` that Python loads ``openmm`` from
``.pixi/envs/default`` rather than a system installation. If CMake cached paths
from a different Python environment, remove ``openmm/build`` and run
``pixi run build``.
