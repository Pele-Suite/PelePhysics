#!/usr/bin/env bash

# make, with its output also appended to BUILD_LOG for count_warnings.sh.
# PeleC's and PeleLMeX's CI (through their PelePhysics submodule; not
# PelePhysics' own, which builds with CMake) start each counted build step
# with
#   make() { "${GITHUB_WORKSPACE}/<PelePhysics>/.github/scripts/logged_make.sh" "$@"; }
# -Otarget keeps each target's output together under -j, so a warning's
# lines are not interleaved with another compile's. A GNUmake build in a
# subdirectory (Testing/Exec/...) names its own sources, and the headers it
# finds through -I. (./prob.H), without a directory: those paths get the
# subdirectory's path in front, so that the gcc problem matcher annotates the
# right file and count_warnings.sh's exclusions see the full path. Other
# paths starting with / or . are left as they are. Needs GNU make 4 or later
# (-O), not macOS's make 3.81.

set -eu -o pipefail

prefix=
if [ "${PWD}" != "${GITHUB_WORKSPACE}" ]; then
  prefix=${PWD#"${GITHUB_WORKSPACE}"/}/
fi
command make -Otarget "$@" 2>&1 \
  | sed -E -e "s|^([^/. :][^ :]*:[0-9]+:)|${prefix//|/\\|}\1|" \
      -e "s|^\./([^ :]*:[0-9]+:)|${prefix//|/\\|}\1|" \
  | tee -a "${BUILD_LOG:?}"
