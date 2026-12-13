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
#
#   With AMREX_DEPS_ADD set (a space-separated list), those packages are
#   installed by the first install line that leaves one out: the parts of a
#   meta-package that the builds use, in place of the whole of it.

amrex_deps_without() {
  local skip=$1
  shift
  (
    export AMREX_DEPS_SKIP=${skip}
    export AMREX_DEPS_ADD=${AMREX_DEPS_ADD-}
    # AMReX's scripts run sudo through PATH lookup, so this exported function
    # stands in for it there; `command sudo` is the real one.
    # shellcheck disable=SC2329  # called by AMReX's scripts
    sudo() {
      if [ "${1-}" = apt-get ] && [ "${2-}" = install ]; then
        local arg kept=() skipped=0
        for arg in "$@"; do
          if [[ ${arg} =~ ^(${AMREX_DEPS_SKIP})$ ]]; then
            echo "Not installing ${arg}: no Pele GPU build uses it" >&2
            skipped=1
          else
            kept+=("${arg}")
          fi
        done
        if [ "${skipped}" = 1 ] && [ -n "${AMREX_DEPS_ADD}" ]; then
          echo "Installing ${AMREX_DEPS_ADD} in their place" >&2
          # shellcheck disable=SC2206  # a list of package names
          kept+=(${AMREX_DEPS_ADD})
          AMREX_DEPS_ADD=
        fi
        set -- "${kept[@]}"
      fi
      command sudo "$@"
    }
    export -f sudo
    "$@"
  )
}
