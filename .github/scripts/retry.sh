# Sourced by the CI actions (setup-ccache, setup-deps) for their installs,
# whose downloads (release CDN, apt mirrors, Homebrew) fail now and then.
#
# retry <attempts> <what> <command...>: run the command until it succeeds,
# at most <attempts> times; warn and back off after each failure. Returns 1
# if every attempt failed.
retry() {
  local attempts=$1 what=$2 attempt
  shift 2
  for ((attempt = 1; attempt <= attempts; attempt++)); do
    if "$@"; then
      return 0
    fi
    echo "::warning::${what}: attempt ${attempt} of ${attempts} failed"
    if [ "${attempt}" -lt "${attempts}" ]; then
      sleep $((attempt * 15))
    fi
  done
  return 1
}
