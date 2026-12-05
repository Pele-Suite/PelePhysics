# Pele testing support

Shared by PeleC and PeleLMeX through their PelePhysics submodule, so that
both codes register cases the same way and verify them with the same checks.

- `PeleTesting.cmake`: `pele_testing_setup` (once per code: how its runs are
  driven) and `pele_add_case` (once per case, with the checks it needs). See
  the comments at the top of the file.
- `pele_checks.py`: the checks, standard-library Python, also usable by hand:
  - `conservation`: totals constant in a closed domain (PeleC's `datlog`,
    PeleLMeX's temporals), or budgets closed in an open one (PeleLMeX's
    `tempMass`, `tempEnergy`, `tempSpecies`). An open budget's imbalance is
    measured against `|total|/dt` as well as its terms: the rate is a
    difference of totals, with round-off of order `eps |total| / dt`. The
    default rtol of 1e-13 is a few hundred ulps.
  - `order`: observed order of accuracy from PeleC's `mmslog` files, from
    fcompare (a problem that returns to its initial state, such as a
    convected vortex) or from a CSV of errors.
  - `bounds`: no NaN or Inf, positive temperature and density, mass
    fractions in [0, 1], from PeleLMeX's `tempExtremas` or a plot file
    (fextrema).
  - `compare`: two plot files of the same problem agree (restart, rank
    count), optionally ignoring variables.
- `test_pele_checks.py`: tests of the checks on synthetic outputs
  (`python3 -m pytest Support/testing`), run by PelePhysics' CI.

```cmake
include(${CMAKE_SOURCE_DIR}/Submodules/PelePhysics/Support/testing/PeleTesting.cmake)
pele_testing_setup(
  MAX_STEP_KEY amr.max_step
  PLOT_OPTIONS amr.plot_file=@PREFIX@ amr.plot_int=@INT@
  NO_PLOT_OPTIONS amr.plot_int=-1
  CHECKPOINT_OPTIONS amr.check_file=chk amr.check_int=@STEP@
  RESTART_OPTIONS amr.restart=@CHECKPOINT@ amr.check_int=-1
  CONSERVATION_SOURCE temporals
  CONSERVATION_OPTIONS peleLM.do_temporals=1 peleLM.temporal_int=1 peleLM.do_mass_balance=1
  BOUNDS_SOURCE temporals
  BOUNDS_OPTIONS peleLM.do_temporals=1 peleLM.temporal_int=1 peleLM.do_extremas=1
  RANKS_IGNORE avg_pressure
  ORDER_SOURCE fcompare)
pele_add_case(NAME covo-2d EXE_DIR PeriodicCases
              CHECKS conservation bounds restart ranks RESTART_STEP 5)
pele_add_case(NAME flamesheet-drm19-2d EXE_DIR FlameSheet
              CHECKS conservation bounds DOMAIN open QUANTITIES mass rhoh species)
```
