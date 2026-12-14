.. highlight:: rst

.. _sec:ceptr:

CEPTR: Chemistry Evaluation for Pele Through Recasting
======================================================

We use CEPTR to generate C++ mechanism files from `Cantera <https://cantera.org>`_ YAML chemistry files. CEPTR is a python package part of the PelePhysics source code.

.. _sec_ceptr_software:

Software requirements
---------------------

The CEPTR package uses `uv <https://docs.astral.sh/uv/getting-started/installation/>`_ to manage the Python dependencies. uv can typically be installed through system package managers (e.g. HomeBrew) or following the instructions in uv's documentation.

To install CEPTR and its dependencies::

  $ cd ${PELE_PHYSICS_HOME}/Support/ceptr
  $ uv sync --locked

This installs the exact versions recorded in ``Support/ceptr/uv.lock``, so that every user generates the same mechanisms.

CEPTR supports Python 3.13 and 3.14. You do not need to install these yourself: if the system Python is older (e.g. 3.12 on Ubuntu 24.04), uv downloads and uses a managed Python 3.13 (set in ``Support/ceptr/.python-version``), leaving the system Python untouched. Only a ``pip`` install (see the note below) needs a 3.13 or 3.14 interpreter already present.

The plotting packages (matplotlib, networkx and SciPy) are an optional ``plot`` extra: they are only needed for
``qssa --visualize`` and for the plotting scripts elsewhere in PelePhysics (``plotPMF.py``, ``gen_hit_ic.py``).
To install them too::

  $ uv sync --locked --extra plot

``uv sync`` removes what it is not asked for, so a later ``uv sync --locked`` uninstalls them again: give
``--extra plot`` to every sync (or to ``uv run``) when you need them.

The committed mechanisms are what CEPTR generates with these versions: the CI regenerates every mechanism in
``Mechanisms/list_mech`` and ``Mechanisms/list_qss_mech`` (for the QSS mechanisms including ``qssa.yaml``, whose Cantera
version and date header lines are ignored) on Linux and fails if any differs. The comparison (``uv run
check-mechanisms``, which can also be run locally after regenerating, see :ref:`sec:ceptr:testing`) allows the fitted transport coefficients, printed
as ``%.8E``, to differ by up to two units in their last digit, because they are computed with numpy/LAPACK and their
rounding can depend on the CPU. Everything else must match exactly: all other numbers, the order of operations, line
endings and file modes; deleted and new files fail the check too. When the check fails, the ``regenerated-mechanisms``
artifact of the CI run holds the remaining differences as a patch::

  $ gh run download <run-id> -n regenerated-mechanisms
  $ git apply mechanisms.patch

.. note:: The symbolic QSS Jacobians (``aJacobian`` of the QSS mechanisms) also depend on the platform, not only on
   the package versions: symengine stores the terms of sums and products in ``std::unordered_map``, whose iteration
   order differs between C++ standard libraries (libstdc++ on Linux, libc++ on macOS), and that order decides how its
   common subexpression elimination names and groups the subexpressions. The result is equivalent (it differs only by
   round-off), but can differ textually, so QSS mechanisms regenerated on macOS may not pass the check. In that case
   use the ``regenerated-mechanisms`` patch from the CI run instead.

.. note:: CEPTR is a standard Python package, so it can also be installed with ``pip install -e .`` from ``Support/ceptr``. pip then picks any versions allowed by ``pyproject.toml``, which may generate mechanisms that differ from the committed ones.

Usage
-----

Generating YAML chemistry files: converting from CHEMKIN files
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. _sec_convertCK:

We rely on Cantera's ``ck2yaml`` utility to convert CHEMKIN files to the Cantera YAML format::

  $ cd ${PELE_PHYSICS_HOME}/Support/ceptr
  $ uv run ck2yaml --input=${PATH_TO_CHEMKIN_DIR}/mechanism.inp --thermo=${PATH_TO_CHEMKIN_DIR}/therm.dat --transport=${PATH_TO_CHEMKIN_DIR}/tran.dat --permissive

Of course, the files ``tran.dat`` and ``therm.dat`` are optional if already included in the ``mechanism.inp`` file.


Generating Pele-compatible mechanisms for a single chemistry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

There are three ways to use CEPTR to generate C++ mechanism files for a given chemistry.

1. Using CEPTR directly:

   Executed from the ``${PELE_PHYSICS_HOME}/Support/ceptr`` directory, the most general usage of CEPTR is::

     $ uv run convert -f ${PELE_PHYSICS_HOME}/Mechanisms/${chemistry}/mechanism.yaml \
       --chemistry {chemistry-type} \
       --gas_name {gas-name} \
       --interface_name {interface-name} \
       --plog_pressure {value in Pa}

   The ``--chemistry`` (or ``-c``) argument allows users to convey if the ``${chemistry}`` of interest is either one of two valid options, namely, ``homogeneous`` or ``heterogeneous``. The default value for ``{chemistry-type}`` is ``homogeneous``.
   The ``--gas_name`` argument allows users to specify the names of the homogeneous phase to use, as several different ones can be defined in the corresponding ``mechanism.yaml`` file (under the ``phases:`` item). The default value for ``{gas-name}`` is ``gas``.
   Finally, the ``--interface_name`` arguments allow users to specify the name of the gas-solid interface, also prescribed in the corresponding ``mechanism.yaml`` file. The default value for ``{interface-name}`` is ``None``.

   Note that if ``--chemistry heterogeneous`` is specified, the user must necessarily specify a corresponding ``{interface-name}``.

   An example of directly using CEPTR for homogeneous mechanisms is::

     $ cd ${PELE_PHYSICS_HOME}/Support/ceptr
     $ uv run convert -f ${PELE_PHYSICS_HOME}/Mechanisms/LiDryer/mechanism.yaml

   .. note:: CEPTR interpretations of heterogeneous mechanisms is currently a work in progress.

   .. note:: The generated code evaluates pressure-dependent Arrhenius (PLOG) reactions at the pressure of each call, as Cantera does:
             :math:`\ln k` is interpolated linearly in :math:`\ln P` between the tabulated pressures, and takes the value at the
             nearer end outside them; the expressions given at the same pressure add up. The pressure is the ideal-gas pressure of
             the concentrations and temperature the rates are evaluated with, so ``productionRate``, ``CKWC`` and the codes that
             call them take no pressure; with the SRK equation of state, the PLOG rates are therefore evaluated at the ideal-gas
             pressure, not the real-gas one. The analytical Jacobian has the rates' dependence on the concentrations and the
             temperature through the pressure (at constant volume, ``consP = 0``; at constant pressure it has none on the
             concentrations, as for the third-body concentrations). QSS mechanisms with PLOG reactions are not supported.

             With ``--plog_pressure`` (in Pa), the PLOG reactions are instead evaluated at that pressure only, and the
             generated code, valid at that pressure only, is saved in a pressure-specific directory, for example
             ``${PELE_PHYSICS_HOME}/Mechanisms/POLIMI2020/1_000atm/``.

   .. note:: Chebyshev reactions are evaluated as Cantera does, at the same pressure as the PLOG reactions (the runtime
             ideal-gas pressure, or that of ``--plog_pressure``): :math:`\log_{10} k` is the sum of the coefficients times the
             Chebyshev polynomials of the reduced inverse temperature and reduced :math:`\log_{10} P` over the fit's ranges.
             Like Cantera, the polynomials are extrapolated outside the ranges, where a fit may be far off: a mechanism's fits
             should cover the conditions it is used at. A Chebyshev reaction with an explicit collider (``+ AR``) is a
             three-body reaction, as in Cantera; QSS mechanisms with Chebyshev reactions are not supported.

   .. note:: CEPTR supports the reduced-pressure linear mixture rule LMR-R of Burke and coworkers (Cantera's ``linear-Burke``
             reactions), evaluated as Cantera does. The colliders' efficiencies :math:`\epsilon_k(T)`, relative to the
             reference collider ``M``, give the effective pressure :math:`P_\mathrm{eff} = R T \sum_k \epsilon_k C_k`
             (:math:`\epsilon_k = 1` for the species not listed); a collider given by its efficiency alone takes the rate of
             ``M`` at :math:`P_\mathrm{eff}`, and one with its own rate is weighted by its share
             :math:`\epsilon_i C_i / \sum_k \epsilon_k C_k`, at :math:`P_\mathrm{eff}/\epsilon_i`. The efficiencies may
             also be given as ``eig0``, relative to that of ``M``. The rates of ``M`` and of the colliders are PLOG,
             Chebyshev or Troe falloffs (as in C3MechV4, whose ``LOWMX``/``LOWSP`` rates Cantera reads as such), a Troe rate
             at the third-body concentration :math:`P_\mathrm{eff}/(R T)`; QSS mechanisms with LMR-R reactions are not
             supported. LMR-R rates are always at the runtime pressure: ``--plog_pressure`` is refused for a
             mechanism that also has PLOG reactions, and ignored otherwise. The analytical Jacobian has the rates' dependence on the
             temperature and the concentrations through the efficiencies and the effective pressure.


2. Using a helper script in the directory containing the ``mechanism.yaml`` file::

     $ ./convert.sh

   .. note:: The helper scripts run CEPTR with ``uv run --locked``, installing the dependencies on first use. Without uv,
             they fall back to ``python3`` in the current environment, which then needs CEPTR and its dependencies
             installed (e.g. with ``pip install -e ${PELE_PHYSICS_HOME}/Support/ceptr``).

3. Using a helper script in the ``Mechanisms`` directory::

     $ bash ${PELE_PHYSICS_HOME}/Mechanisms/converter.sh -f ./LiDryer/mechanism.yaml


Generating a reduced, QSS chemistry file
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The first step consists in generating a QSS chemistry YAML file from a skeletal or a detailed YAML file. To do so, one needs: the mechanism YAML file ``skeletal.yaml``, as well as a list of non-QSS species, ``non_qssa_list.yaml``. The following command will generate a QSS YAML file, ``qssa.yaml``::

    $ cd ${PELE_PHYSICS_HOME}/Support/ceptr
    $ uv run qssa -f ${PATH_TO_YAML}/skeletal.yaml -n ${PATH_TO_YAML}/non_qssa_list.yaml

The full list of options is::

  $ uv run qssa -h
  usage: qssa [-h] -f FNAME -n NQSSA [-m {0,1,2}] [-v]

  Mechanism converter

  optional arguments:
    -h, --help            show this help message and exit
    -f FNAME, --fname FNAME
                          Mechanism file
    -n NQSSA, --nqssa NQSSA
                          Non-QSSA species list
    -m {0,1,2}, --method {0,1,2}
                          QSSA method (default: 2)
    -v, --visualize       Visualize quadratic coupling and QSSA dependencies

For a detailed description of these options and a further information on the way QSS mechanism are treated in CEPTR the reader may consult :ref:`the QSS section <sec_qss>`.

To generate a QSS C++ mechanism from the ``.yaml`` file thus created, tailored to your needs, please refer to Tutorials :ref:`Generating NC12H26 QSS mechanism with analytical jacobian <sec_tutqss1>` and :ref:`Generating NC12H26 QSS mechanism without analytical jacobian <sec_tutqss2>`.

.. _sec:ceptr:batched:

Batched generation of Pele-compatible mechanisms
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. note::

   If you are using batched generation as outlined here, it will automatically use multiprocessing to generate the files in parallel using all CPUs detected on the machine. If you want to change that you can pass the optional argument ``-n NPCU``, wheren ``NCPU`` is an integer indicating the number of processes you want to use.


For non-reduced chemistries, CEPTR can take a file with a list of ``mechanism.yaml`` files to convert::

  $ cd ${PELE_PHYSICS_HOME}/Support/ceptr
  $ uv run convert -l ${PELE_PHYSICS_HOME}/Mechanisms/list_mech

The list files take one mechanism per line; blank lines and lines starting with ``#`` are skipped. A mechanism with PLOG
reactions is evaluated at the runtime pressure, or at a fixed pressure in Pa given on its line as
``mechanism.yaml --plog=101325.0``; for the lines without it, ``--plog_pressure`` gives the pressure for the whole list.
The pressure must be finite and positive.
A mechanism listed twice at the same pressure (with ``--plog_pressure``, as POLIMI2020 and C3MechLite are) is converted once.

For reduced chemistries, CEPTR can take a file with a list of ``qssa.yaml`` and ``qssa_input.toml`` to convert::

  $ cd ${PELE_PHYSICS_HOME}/Support/ceptr
  $ uv run convert -lq ${PELE_PHYSICS_HOME}/Mechanisms/list_qss_mech

For generating ``qssa.yaml`` for reduced chemistries, CEPTR can take a file with a list of ``skeletal.yaml`` and ``non_qssa_list.yaml``::

  $ cd ${PELE_PHYSICS_HOME}/Support/ceptr
  $ uv run qssa -lq ${PELE_PHYSICS_HOME}/Mechanisms/list_qss_mech

To generate all mechanisms::

  $ uv run convert -l ${PELE_PHYSICS_HOME}/Mechanisms/list_mech
  $ uv run qssa -lq ${PELE_PHYSICS_HOME}/Mechanisms/list_qss_mech
  $ uv run convert -lq ${PELE_PHYSICS_HOME}/Mechanisms/list_qss_mech

.. _sec:ceptr:testing:

Testing
-------

Generating mechanisms does not check them. Three checks run in the CI of every pull request; run them locally, from
``Support/ceptr``, before opening one that changes CEPTR or a mechanism.

The unit tests, which convert a few mechanisms and check the generated code::

  $ uv run pytest

The comparison with Cantera::

  $ uv run pytest -m cantera -s -rx

converts a set of mechanisms into a temporary directory, compiles them against the AMReX headers (it needs a C++
compiler, ``make`` and the AMReX submodule: ``git submodule update --init Submodules/amrex``) and compares their
thermodynamics, rates of progress, production rates and transport with Cantera's at random states. ``-s`` prints the
measured errors and ``-rx`` the known discrepancies, reported as expected failures. The cases, in ``CASES`` of
``tests/test_cantera.py``, are chosen to cover every reaction type CEPTR supports, not every mechanism: it does not
compare the committed mechanisms. When CEPTR learns a new reaction type, or a mechanism uses a feature no case covers,
add a case: a mechanism in ``Mechanisms/``, or a small one written into the test.

The check that the committed mechanisms are what CEPTR generates: regenerate them all (see
:ref:`sec:ceptr:batched`), then compare::

  $ uv run check-mechanisms

It reports every file that differs, and ``git diff`` shows how. Commit the regenerated mechanisms with the CEPTR change
that causes them, or as a single commit of their own. The QSS reduction (``qssa -lq``) only needs re-running when CEPTR's
QSS code or a skeletal mechanism changes.

Together the three show that the generator agrees with Cantera on the reaction types it supports, and that the
committed mechanisms are exactly what it generates.
