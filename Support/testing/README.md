# Pele testing support

Shared by PelePhysics, PeleC and PeleLMeX (the codes through their
PelePhysics submodule), so that every test is registered and run the same
way, and the codes' cases are verified with the same checks. A code
describes how its runs are driven once; each case then names its input and
its checks, and everything else is here.

- `PeleTesting.cmake`:
  - `pele_add_test`: one executable on one input, whose exit code is the
    check (a `pele::testing::Checker` in it, say). For PelePhysics' tests and
    the codes' unit tests; needs no setup.
  - `pele_testing_setup` (once per code: how its runs are driven) and
    `pele_add_case` (once per case, with the checks it needs).

  See the comments at the top of the file.
- `pele_checks.py`: the checks, standard-library Python, also usable by hand.
- `checked.cmake`, `coverage.cmake`: initial caches (`cmake -C <file>`) for
  a checked build (sanitizers and AMReX's checks; `pele_add_test` and
  `pele_add_case` set the sanitizers' run-time options) and a coverage build
  (gcc, read with gcovr): the builds PelePhysics' CI runs its tests in.
  Give them a new build directory (or `--fresh`): an initial cache does not
  change what a cache already has.
- `ci_summary.py`: GitHub Actions job summaries, by area: ctest's results
  (`ctest --output-junit`), what a build compiled, and gcovr's coverage. A
  test's area is its label that is not a kind (`unit`, `regression`,
  `verification`, `no-ci`).
- `test_pele_checks.py`, `test_ci_summary.py`: tests of both on synthetic
  outputs (`python3 -m pytest Support/testing`), run by PelePhysics' CI.

## Running an executable: `pele_add_test`

```cmake
include(${CMAKE_SOURCE_DIR}/Submodules/PelePhysics/Support/testing/PeleTesting.cmake)
pele_add_test(NAME POneSingle COMMAND $<TARGET_FILE:POneSingle.exe>
              INPUT ${CMAKE_CURRENT_SOURCE_DIR}/inputs/inputs.tstPOneSingle
              RANKS 2 LABELS regression)
```

Both functions run every test the same way: under MPI on `PELE_NP` ranks (4,
or 2 with a GPU; `RANKS` overrides) when `PELE_ENABLE_MPI` is on, with
AMReX's FPE traps when `PELE_ENABLE_FPE_TRAP_FOR_TESTS` is on and AMReX is
built for them (`-DAMReX_TESTING=ON`, or a GCC Debug build; not on macOS:
see `pele_fpe_options`), and with the output kept in `<NAME>.log`.

The traps need AMReX compiled for them: a code calls
`pele_testing_amrex_options()` before adding AMReX. It defines
`PELE_ENABLE_FPE_TRAP_FOR_TESTS` (off by default; CI turns it on) and, when
it is on, builds AMReX in testing mode (`AMReX_TESTING`). Tests in a build
whose AMReX is not built for traps run without them, with a warning. Optimized code
otherwise evaluates both sides of guarded expressions such as `b > 0 ? a/b :
0`, and the traps report the exceptions, which change no result
(AMReX-Codes/amrex#6309).

## Where the numbers come from

The checks read PelePhysics' `DiagSummary` (`Source/Utility/Diagnostics`),
which both codes write the same way: one CSV row per step of volume
integrals, extrema and L1/L2/Linf norms, over the cells not covered by a
finer level or the EB. `pele_add_case` adds a `DiagSummary` named
`pele_summary` (written to `pele_summary.csv` every step) with the fields
its checks need, after the diagnostics the case's input already has. A case
doesn't set it up itself.

| Check | Reads |
|---|---|
| `conservation`, closed domain | `int_<field>` of `QUANTITIES` (default: the code's `CONSERVED`), constant to `RTOL` (1e-13) |
| `conservation`, open domain | PeleLMeX's temporals: budgets with boundary fluxes, which `DiagSummary` doesn't compute, closed to `RTOL` (1e-12) of the largest term |
| `bounds` | `min_`/`max_` of the code's `BOUNDS_FIELDS` at every step: finite, temperature and density positive, `Y(*)` in [0, 1] |
| `value` | the columns listed in the case's `VALUES` file (`<NAME>.values`), at the last step or every step |
| `order` | `L2_<field>` (or `ORDER_NORM`) of the error fields `ORDER_VARS`, one run per resolution (a case of its own: no other checks); or fcompare between first and last plot files, for a problem that returns to its initial state |
| `restart`, `ranks` | plot files (fcompare), and the two runs' summaries (`compare-summary`): `restart` exactly, `ranks` to `RANKS_TOL` (1e-10; a reacting case needs about 1e-8, as the chemistry integrator's tolerance moves trace species between box layouts) |

A values file has one summary column per line:

```
# column          min     max     [last|all]
L2_rhommserror    -       2.0e-4
int_density       0.999   1.001   all
```

## Registering

```cmake
include(${CMAKE_SOURCE_DIR}/Submodules/PelePhysics/Support/testing/PeleTesting.cmake)
pele_testing_setup(
  MAX_STEP_KEY amr.max_step
  DIAG_PREFIX peleLM
  CONSERVED density
  BOUNDS_FIELDS density temp "Y(*)"  # quoted: CMake splits it at the parentheses
  OPEN_BUDGET_OPTIONS peleLM.do_temporals=1 peleLM.temporal_int=1 peleLM.do_mass_balance=1
                      peleLM.do_energy_balance=1 peleLM.do_species_balance=1
  PLOT_OPTIONS amr.plot_file=@PREFIX@ amr.plot_int=@INT@
  NO_PLOT_OPTIONS amr.plot_int=-1
  CHECKPOINT_OPTIONS amr.check_file=chk amr.check_int=@STEP@
  RESTART_OPTIONS amr.restart=@CHECKPOINT@ amr.check_int=-1
  # Diagnostics that the solvers' tolerances, not the state, set: they
  # differ between box layouts by more than RANKS_TOL (gradpz too in 3D).
  RANKS_IGNORE avg_pressure gradpx gradpy "I_R(*)" HeatRelease
  ORDER_SOURCE fcompare)
pele_add_case(NAME covo-2d EXE_DIR PeriodicCases
              CHECKS conservation bounds restart ranks RESTART_STEP 5)
pele_add_case(NAME flamesheet-drm19-2d EXE_DIR FlameSheet
              CHECKS bounds value conservation DOMAIN open QUANTITIES mass rhoh species)
```

PeleC's adapter differs in `DIAG_PREFIX pelec`, `CONSERVED density rho_E`,
`BOUNDS_FIELDS density Temp "Y(*)"`, no `OPEN_BUDGET_OPTIONS` and the default
`ORDER_SOURCE summary`, with its MMS error fields:

```cmake
pele_add_case(NAME mms-1 EXE_DIR MMS CHECKS value)  # mms-1.values bounds L2_rhommserror, ...
pele_add_case(NAME cns-no-amr EXE_DIR MMS CHECKS order RESOLUTIONS 12 16 24
              ORDER_VARS rhommserror ummserror vmmserror wmmserror pmmserror ORDER_EXPECTED 2
              ORDER_PAIRS finest)  # 12 cells is not yet in the asymptotic range
```

The checks that compare plot files (`restart`, `ranks`, gold files, `order`
with fcompare) use `PELE_TESTING_FCOMPARE` if it is set, else AMReX's
`fcompare`: the code's, or one the testing support adds when the code doesn't
build AMReX's plotfile tools.
