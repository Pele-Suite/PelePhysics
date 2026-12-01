#!/usr/bin/env bash
# Usage: count_warnings.sh LOG
#
# Print the unique compiler and clang-tidy diagnostics in a build log
# (file:line:column: warning|error: ..., the lines the gcc problem matcher
# annotates), leaving out those in third-party code (the submodules and
# ThirdParty) and in the generated QSS mechanisms, then a "Warnings: N" line. Fails when N is not zero. Other
# lines that say warning (CMake's, the linker's, GNU make's recipe overrides,
# a program's own output) do not have that form and are not counted. The
# matcher is on only while the filtered list prints, so the annotations match
# the count (on the raw build output it would also annotate the excluded
# warnings). Also counted: the compiler driver's own diagnostics, which
# have no line (cc1plus: warning: ... [-Wmissing-include-dirs],
# <command-line>: warning: "X" redefined, clang: warning: ...); not
# annotated, as the matcher needs a line.
# PeleC and PeleLMeX call this copy through their PelePhysics submodule.

set -u -o pipefail

# One argument only: an extra exclusion (the old second argument) would be
# ignored, and its warnings counted, without a word.
if [ $# -ne 1 ]; then
  echo "Usage: count_warnings.sh LOG" >&2
  exit 2
fi
log=$1
if [ ! -r "${log}" ]; then
  echo "count_warnings.sh: cannot read log ${log}" >&2
  exit 2
fi
# Also left out for now: the CEPTR-generated QSS mechanisms (Mechanisms/*_qss),
# whose generated code still has unused variables and parameters. Drop that
# entry once CEPTR stops generating them.
exclude='Submodules/amrex|Submodules/sundials|Submodules/AMReX-Hydro|ThirdParty|Mechanisms/[^/]*_qss/'

# CCACHE_BASEDIR makes the compiler print paths relative to the compile's
# directory: ../<repo>/Source/X.H from an out-of-tree build, ../../../Source/X.H
# from one inside the repo; an absolute path outside CCACHE_BASEDIR starts
# with the workspace. Strip all three to the repo-relative path, so the
# annotations land on the file and one warning reached by two routes counts
# once.
repo=$(basename "${GITHUB_WORKSPACE:-PelePhysics}")
# The pattern of gcc.json, then the driver's diagnostics.
warnings=$(grep -E -e '^.*:[0-9]+:[0-9]+:[[:space:]]+(fatal[[:space:]]+)?(warning|error):' \
  -e '^(cc1|cc1plus|<command-line>|gcc|g\+\+|c\+\+|clang|clang\+\+): (fatal )?(warning|error):' "${log}" | grep -Ev "${exclude}" \
  | sed -E -e "s#^${GITHUB_WORKSPACE:-/nonexistent}/##" -e "s#^(\.\./)+(${repo}/)?##" | sort -u)
count=0
if [ -n "${warnings}" ]; then
  # Annotate only if the matcher is there; the list and count print anyway.
  matcher="$(cd "$(dirname "$0")/../problem-matchers" 2>/dev/null && pwd)/gcc.json"
  if [ -r "${matcher}" ]; then
    echo "::add-matcher::${matcher}"
    # Removed only if added here: it may be registered for another step too.
    trap 'echo "::remove-matcher owner=gcc-problem-matcher::"' EXIT
  fi
  printf '%s\n' "${warnings}"
  count=$(printf '%s\n' "${warnings}" | grep -c '')
fi
echo "Warnings: ${count}"
[ "${count}" -eq 0 ]
