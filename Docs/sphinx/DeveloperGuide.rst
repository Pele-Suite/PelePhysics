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

    v=$(sed -n 's/^clang-format = "==\(.*\)"$/\1/p' Support/ceptr/pyproject.toml)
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

In PelePhysics, the GNUmake test builds give the compile commands instead:
``gnumake`` adds a build's to a directory's ``compile_commands.json``, without
compiling, and ``.github/scripts/test_builds.sh`` adds those of every build CI
checks. Both need the SUNDIALS of ``make TPL COMP=llvm DEBUG=TRUE`` (in any
test directory) for the builds that use it; give an absolute ``BUILD_DIR``.
CI adds ``XTRA_CXXFLAGS=-dD``, which only matters for its database of checked
units::

    cd Testing/Exec/ReactEval
    make TPL COMP=llvm DEBUG=TRUE
    python3 ../../../Support/clang-tidy/pele_clang_tidy.py gnumake \
        --build-dir BUILD_DIR COMP=llvm DEBUG=TRUE Eos_Model=Fuego Chemistry_Model=drm19
    cd ../../..
    .github/scripts/test_builds.sh commands 2d BUILD_DIR    # or every build
    python3 Support/clang-tidy/pele_clang_tidy.py check --build-dir BUILD_DIR

CI uses clang-tidy 21: pass ``--clang-tidy`` to use another executable than
the ``clang-tidy`` on the ``PATH``. A suppression names its check and gives the
reason on the line above it::

    // The layers own their parameters
    // NOLINTNEXTLINE(cppcoreguidelines-special-member-functions)

CI runs clang-tidy in PeleC's and PeleLMeX's builds (``Downstream-CI``) and
in PelePhysics' test builds (``Lint-clang-tidy``), each checking only the
translation units that changed since its last run on
``development`` or on the pull request (see
``.github/actions/setup-clang-tidy``), with the header filters anchored at the
checkouts: ``python3 Support/clang-tidy/pele_clang_tidy.py args`` prints those
arguments, and ``Support/clang-tidy/PeleClangTidy.cmake`` gives them to a
CMake target.


CodeQL
------
CI analyses the C++ code with CodeQL (the ``Lint-codeql`` job), over the
test builds in ``Testing/Exec``, and reports what it finds in the
repository's code scanning alerts. PelePhysics, PeleC and PeleLMeX share the
action (``.github/actions/codeql``) and its configuration
(``.github/codeql/codeql-config.yml``); PeleC and PeleLMeX leave PelePhysics'
own code to this analysis.


Python
------

The tools necessary to format Python code (currently only used within CEPTR) are maintained through Poetry.

1) Run ``isort``::

    poetry run isort . 

This will perform proper sorting of the installed Python libraries.

2) Run ``black``::

    poetry run black . 

This will perform proper formatting of all Python files to be consistent with all current files.

3) Run ``flake8``::

    poetry run flake8 . 

This will run diagnostics on all the Python files and will list a series of issues that need to be addressed to adhere to current Python best practices.


Once all ``flake8`` messages have been addressed, the code will match the `Pele` suite standard.

