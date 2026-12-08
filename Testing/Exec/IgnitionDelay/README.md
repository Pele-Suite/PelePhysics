# Ignition delay calculation

Compute ignition delay using a 0D reactor. Ignition delay is the time to reach initial temperature + 400K


Computation of ignition delay occurs in 2 pass

1. An estimate of the ignition delay is computed

2. The estimate is refined

## Compute ignition delay

`exec_ignDelay.sh` runs the first Pele executable it finds in this directory, or the executable given after the input's name (`bash exec_ignDelay.sh firstpass ./Pele2d.gnu.ex`). The Python scripts need numpy.

1. Link your mechanism in `GNUmakefile` (here using `dodecane_lu`)

2. Make sure equivalence ratio calculation is correct for you mechanism in `GPU_misc.H`

3. Adjust your parameters in `inputs/inputs.0d_firstpass`

4. Execute `bash exec_ignDelay.sh firstpass`. The result is outputted in `log`.

The CMake build (see the documentation) runs both cases as tests, `IgnitionDelay.dodecane` and `IgnitionDelay.Manifold`, each checked by `check_ignDelay.py`.
