#!/bin/bash
# The ignition delay of inputs/inputs.0d_<case>, estimated then refined, in
# ./log; with --check, then checked (check_ignDelay.py). The executable is
# the first Pele*.ex here, or the one given, followed by run-time options
# (in another directory, the input is copied to ./inputs):
#
#   bash exec_ignDelay.sh [--check EXPECTED FACTOR] <case> [EXECUTABLE [OPTIONS...]]
#
# PYTHON names the Python to run the scripts with (default: python3), which
# needs numpy: without, the exit code is 77 (skipped, for ctest), or 1 in CI.
set -e

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python=${PYTHON:-python3}
check=()
if [ "$1" = --check ]; then
    check=("$2" "$3")
    shift 3
fi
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
if ! ${python} -c 'import numpy' 2> /dev/null; then
    echo "ERROR: ${python} has no numpy"
    [ -n "${CI}" ] && exit 1
    exit 77
fi

input=inputs/inputs.0d_${case}
if [ "$(pwd -P)" != "$(cd "${here}" && pwd -P)" ]; then
    mkdir -p inputs
    cp -f "${here}/${input}" inputs/
fi
rm -f PPreaction.txt log

echo INFO: Using $execname to compute ignition delay
# Rough estimate of ignition time
$execname ${input} "$@"
${python} "${here}/computeIgnitionDelay.py" -v -est -f ${input}

# Refined estimate of ignition time
$execname inputs/inputs.0d_refine "$@"
${python} "${here}/computeIgnitionDelay.py" -ref -f inputs/inputs.0d_refine

if [ ${#check[@]} -gt 0 ]; then
    ${python} "${here}/check_ignDelay.py" "${check[@]}"
fi
