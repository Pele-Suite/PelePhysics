.. highlight:: rst


Developer Guidelines
====================

The following developer guidelines apply to all code that is to be committed to the `Pele` suite. 

Before adding files for a commit to be pushed to a branch of `PelePhysics`, first run the following formatting tools depending on the type of code:


C++ Code
--------
All C++ code should be processed by the Clang formatter prior to being added for commit.
PelePhysics, PeleC and PeleLMeX share one ``.clang-format`` (PeleC and PeleLMeX keep a copy,
which their CI checks against PelePhysics') and one ``clang-format`` version, the one pinned in ``Support/ceptr/pyproject.toml``
which CEPTR also formats the generated mechanisms with. Other versions can format some code
differently from CI; ``pipx`` runs the pinned one without installing it. From the PelePhysics
directory::

    v=$(sed -n 's/^ *"clang-format==\([^"]*\)",\{0,1\}$/\1/p' Support/ceptr/pyproject.toml)
    pipx run clang-format==${v} -i FILE.cpp FILE.H

Will apply all of the correct formatting and make the changes directly to the cpp source files.


clang-tidy
----------
PelePhysics, PeleC and PeleLMeX share one set of ``clang-tidy`` checks: AMReX's
(``Submodules/amrex/.clang-tidy``) with the Pele changes in
``Support/clang-tidy/pele-checks.txt``. Both are combined into the generated
``.clang-tidy`` at the root of PelePhysics, which PeleC and PeleLMeX keep a copy of
(their CI checks it against their PelePhysics submodule's), so editors (``clangd``) and plain
``clang-tidy`` runs find the same checks as CI. ``clang-tidy`` 19 or later is
needed, for the header exclusions.

After editing ``pele-checks.txt``, or updating the AMReX submodule to a
version whose ``.clang-tidy`` changed, regenerate the file and commit it; CI
fails while it is out of date::

    python3 Support/clang-tidy/pele_clang_tidy.py config

To check a file by hand, with the compile commands of a CMake build
(``-DCMAKE_EXPORT_COMPILE_COMMANDS=ON``)::

    clang-tidy -p BUILD_DIR FILE.cpp

To check as CI does, configure PeleC or PeleLMeX with the shared settings
(nothing needs building) and check every Pele translation unit, or those whose
path matches a regular expression; ``--checks`` narrows the checks and
``--fix`` applies the fixes clang-tidy offers::

    cmake -C Submodules/PelePhysics/Support/clang-tidy/build.cmake -B BUILD_DIR .
    python3 Submodules/PelePhysics/Support/clang-tidy/pele_clang_tidy.py check \
        --build-dir BUILD_DIR [--checks '-*,performance-avoid-endl'] [--fix] [Source/Spray]

In PelePhysics, the CMake build of the tests (``Testing/Exec``) gives the
compile commands, for 2D, or 3D with EB as CI checks too
(``-DPELE_DIM=3 -DPELE_ENABLE_EB=ON``)::

    cmake -C Support/clang-tidy/build.cmake -B BUILD_DIR .
    python3 Support/clang-tidy/pele_clang_tidy.py check --build-dir BUILD_DIR

CI uses clang-tidy 21: pass ``--clang-tidy`` to use another executable than
the ``clang-tidy`` on the ``PATH``. A suppression names its check and gives the
reason on the line above it::

    // The layers own their parameters
    // NOLINTNEXTLINE(cppcoreguidelines-special-member-functions)

CI runs clang-tidy in PeleC's and PeleLMeX's builds (``Downstream-CI``) and
in PelePhysics' test builds, 2D and 3D with EB (``Pele-CI / Lint-clang-tidy``), each
checking only the translation units that changed since its last run on
``development`` or on the pull request (see
``.github/actions/setup-clang-tidy``), with the header filters anchored at the
checkouts: ``python3 Support/clang-tidy/pele_clang_tidy.py args`` prints those
arguments, and ``Support/clang-tidy/PeleClangTidy.cmake`` gives them to a
CMake target.


CodeQL
------
CI analyses the C++ code with CodeQL (the ``CodeQL / Lint-codeql`` jobs), over the
CMake build of the tests in ``Testing/Exec`` (its covering set,
``pele-covering-set``, in 2D and in 3D with EB; not the mechanisms), and
reports what it finds in the repository's code scanning alerts. PelePhysics, PeleC and PeleLMeX share the
action (``.github/actions/codeql``) and its configuration
(``.github/codeql/codeql-config.yml``); PeleC and PeleLMeX leave PelePhysics'
own code to this analysis.


Shared CI workflows
-------------------
PelePhysics, PeleC and PeleLMeX run the same CI jobs from reusable workflows
in PelePhysics' ``.github/workflows``, each calling them with its own
directories, configurations and build target:

* ``pele-checks.yml``: clang-format and codespell, which a code's builds
  can wait for (PelePhysics' run alongside);
* ``pele-tests.yml``: the host builds and their tests, one job per
  configuration (compiler, dimension, the ``checked`` or ``coverage`` preset,
  MPI, the ctest labels that run, a comparison with the base branch's plot
  files), with the results and coverage by area in the job summaries;
* ``pele-ci.yml``: the GPU builds (CUDA, HIP and SYCL, compile-only) and
  clang-tidy;
* ``pele-codeql.yml``: CodeQL, apart so that a code can leave it out of the
  checks a pull request needs;
* ``pele-gnumake.yml``: the GNUmake builds a code lists, each optionally run
  for a few steps;
* ``pele-docs.yml``: the Sphinx build and its GitHub Pages deploy;
* the ``ci-status`` action: the one check a pull request needs, failing if any
  job failed or was cancelled.

A code pins them to its PelePhysics submodule's commit
(``uses: Pele-Suite/PelePhysics/.github/workflows/pele-ci.yml@<sha>``), whose
scripts and actions they use; ``pele-ci.yml`` warns when the two differ. Each
file's header shows a call.

Only what all three share lives here. A code keeps what is its own: its
configurations and cases, and its third-party libraries (PeleLMeX's hypre,
PeleC's MASA), which ``pele-tests.yml`` builds with the code's own script
and caches (a configuration's ``install``, ``install_path`` and
``install_key``).

Shared tests
------------

The codes' tests are registered with the same CMake functions, in
``Support/testing/PeleTesting.cmake``, which PeleC and PeleLMeX include
from their PelePhysics submodule:

* ``pele_add_test`` runs one executable on one input, and its exit code is
  the check (for example a ``pele::testing::Checker`` in a unit test).
  PelePhysics' own tests use it.
* ``pele_add_case`` runs one of a code's cases for a few steps and checks
  the run. A code first describes how its runs are driven
  (``pele_testing_setup``), then lists its cases, each with the checks it
  needs: ``conservation`` (constant volume integrals in a closed domain,
  closed budgets in an open one), ``bounds`` (finite fields, positive
  temperature and density, mass fractions in [0, 1]), ``value`` (summary
  values within a case's tolerances), ``restart`` (a restarted run matches
  an unbroken one exactly), ``ranks`` (a run on one rank matches the
  parallel run), ``order`` (the observed order of accuracy over a set of
  resolutions) and ``script`` (a case's own check).

The numbers the checks read come from :ref:`DiagSummary <sec_diagnostics>`:
``pele_add_case`` adds one to each case's run, so that a case needs no set up
of its own. Both functions run the tests in the same way: on ``PELE_NP``
MPI ranks, with the FPE traps when AMReX is built for them, and with the
OpenMP threads of ``PELE_OMP_THREADS``. ``Support/testing/README.md``
documents the functions' arguments, the checks' tolerances, the format of
the values files, and how gold plot files are saved and compared.


Python
------

The tools necessary to format Python code (currently only used within CEPTR) are maintained through uv. They
are `ruff <https://docs.astral.sh/ruff/>`_ commands, run from ``Support/ceptr``.

1) Run the linter, fixing what it can (including the sorting of imports)::

    uv run ruff check --fix .

This lists the remaining issues that need to be addressed to adhere to current Python best practices.

2) Format the code::

    uv run ruff format .

Once all ``ruff check`` messages have been addressed, the code will match the `Pele` suite standard.

