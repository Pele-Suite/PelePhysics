#!/usr/bin/env bash
# Usage: count_warnings.sh LOG
#
# Print the unique compiler and clang-tidy diagnostics in a build log
# (file:line:column: warning|error: ..., the lines the gcc problem matcher
# annotates), leaving out those in third-party code (the submodules and
# ThirdParty) and in the CEPTR-generated mechanisms, then a "Warnings: N"
# line. Fails when N is not zero. Other lines that say warning (CMake's, the
# linker's, a program's own output) do not have that form and are not
# counted. Also counted, but not annotated (the matcher needs a line): the
# compiler driver's own diagnostics (cc1plus: warning: ..., <command-line>:
# warning: ..., clang: warning: ...). The matcher is on only while the
# filtered list prints, so the annotations match the count.
# A missing LOG passes with a note: the job stopped before the build, and
# the failed step is the one to look at.
# PeleC and PeleLMeX call this copy through their PelePhysics submodule.

set -u -o pipefail

if [ $# -ne 1 ]; then
  echo "Usage: count_warnings.sh LOG" >&2
  exit 2
fi
log=$1
if [ ! -e "${log}" ]; then
  echo "count_warnings.sh: no log ${log}: the job stopped before the build."
  exit 0
fi
if [ ! -r "${log}" ]; then
  echo "count_warnings.sh: cannot read log ${log}" >&2
  exit 2
fi
# Also left out for now: the CEPTR-generated mechanisms (Mechanisms/), whose
# code still has warnings: the QSS ones' unused variables and parameters, and
# whole-number constants printed as integer literals (1350000000000), which
# clang flags when they are converted to a single-precision amrex::Real
# (-Wimplicit-const-int-float-conversion). Drop that entry once CEPTR is
# reworked and the mechanisms regenerated.
exclude='Submodules/amrex|Submodules/sundials|Submodules/AMReX-Hydro|ThirdParty|Mechanisms/'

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
