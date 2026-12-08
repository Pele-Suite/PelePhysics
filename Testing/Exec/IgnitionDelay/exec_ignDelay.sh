#!/bin/bash
# The ignition delay of inputs/inputs.0d_<case>: a rough estimate, then a
# refined one, written to ./log. Here, after make, with the first Pele*.ex
# found:
#
#   bash exec_ignDelay.sh firstpass
#
# or in any directory, with the executable and run-time options to give it
# (the CMake test; the input is copied to ./inputs, where the refined input
# is written):
#
#   bash exec_ignDelay.sh firstpass ./IgnitionDelay-dodecane amrex.fpe_trap_invalid=1
#
# PYTHON names the Python to run the scripts with (default: python3).
set -e

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python=${PYTHON:-python3}
case=$1
shift
if [ $# -gt 0 ]; then
    execname=$1
    shift
else
    execname=$(find . -name "Pele*.ex" | head -1)
fi

if [ -z "$execname" ]
then
    echo ERROR: No executable found, cannot compute ignition delay
    echo Compile PelePhysics first
    exit 1
fi

input=inputs/inputs.0d_${case}
if [ ! -f "${input}" ]; then
    mkdir -p inputs
    cp "${here}/${input}" inputs/
fi
rm -f PPreaction.txt log

echo INFO: Using $execname to compute ignition delay
# Rough estimate of ignition time
$execname ${input} "$@"
${python} "${here}/computeIgnitionDelay.py" -v -est -f ${input}

# Refined estimate of ignition time
$execname inputs/inputs.0d_refine "$@"
${python} "${here}/computeIgnitionDelay.py" -ref -f inputs/inputs.0d_refine
