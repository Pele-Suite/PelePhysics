# shellcheck shell=bash
# Sourced by dependencies_{cuda,hip,dpcpp}.sh.
#
# amrex_deps_without SKIP SCRIPT [ARGS...]
#   Runs one of AMReX's dependency scripts as it is, except that its
#   `sudo apt-get install` lines leave out the packages whose whole name
#   matches the extended regex SKIP. So the builds follow AMReX's script as
#   it changes (repositories, versions, new packages) without installing
#   what no Pele GPU build uses. A package AMReX renames is installed again,
#   which costs time, not the build.

amrex_deps_without() {
  local skip=$1
  shift
  (
    export AMREX_DEPS_SKIP=${skip}
    # AMReX's scripts run sudo through PATH lookup, so this exported function
    # stands in for it there; `command sudo` is the real one.
    # shellcheck disable=SC2329  # called by AMReX's scripts
    sudo() {
      if [ "${1-}" = apt-get ] && [ "${2-}" = install ]; then
        local arg kept=()
        for arg in "$@"; do
          if [[ ${arg} =~ ^(${AMREX_DEPS_SKIP})$ ]]; then
            echo "Not installing ${arg}: no Pele GPU build uses it" >&2
          else
            kept+=("${arg}")
          fi
        done
        set -- "${kept[@]}"
      fi
      command sudo "$@"
    }
    export -f sudo
    "$@"
  )
}
