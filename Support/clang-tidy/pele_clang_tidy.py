#!/usr/bin/env python3
"""clang-tidy for the Pele codes: AMReX's checks plus pele-checks.txt.

PelePhysics, PeleC and PeleLMeX all use this script from PelePhysics (their
submodule), with the AMReX next to it, so a commit's checks follow the AMReX
it builds with.

  pele_clang_tidy.py args [--format shell|cmake]
      The clang-tidy arguments: AMReX's .clang-tidy, the Pele checks and the
      Pele header filter. CMake builds use them (PeleClangTidy.cmake).

  pele_clang_tidy.py setup --clang-tidy EXE --name NAME
  pele_clang_tidy.py run
      CI, as AMReX's own clang-tidy jobs (Tools/C_scripts/mmclt.py): build
      with ccache after `setup`, then `run` checks only the translation units
      that missed the cache and are not in a database of units that already
      passed. See .github/actions/setup-clang-tidy and run-clang-tidy.
"""

import argparse
import contextlib
import importlib.util
import os
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AMREX = os.path.join(HERE, "..", "..", "Submodules", "amrex")
CONFIG = os.path.join(AMREX, ".clang-tidy")
CHECKS = os.path.join(HERE, "pele-checks.txt")
LOG = "ccache.log.txt"  # in the database directory


def pele_roots():
    """PelePhysics' checkout, and PeleC's or PeleLMeX's when it is their
    submodule (<root>/Submodules/PelePhysics)."""
    roots = [os.path.abspath(os.path.join(HERE, "..", ".."))]
    parent = os.path.dirname(roots[0])
    if os.path.basename(parent) == "Submodules":
        roots.append(os.path.dirname(parent))
    return sorted({p for r in roots for p in (r, os.path.realpath(r))})


# The Pele code: Source, Exec, Mechanisms and Testing/Exec of those
# checkouts. Anchored at them, so that neither a checkout under a directory
# of one of those names (~/Source/PeleC) nor a submodule's own directory of
# one (AMReX, SUNDIALS and AMReX-Hydro have none today) counts. The header
# filter sees a header's path as included: absolute, or relative to a
# GNUmake build in the repository (-I../../../Source).
PELE_DIRS = "^({})/(Source|Exec|Mechanisms|Testing/Exec)/|^(\\.\\./)+(Source|Exec|Mechanisms)/".format(
    # Python's re.escape also escapes '-', which POSIX regular expressions
    # (clang-tidy's) do not define.
    "|".join(re.sub(r"([.^$|()\[\]{}*+?\\])", r"\\\1", r) for r in pele_roots()))
# Sources that are not Pele code although under those directories: AMReX's
# generated build info (in GNUmake's tmp_build_dir, or CMake's build tree),
# and the CEPTR-generated QSS mechanisms, which still have unused variables
# and parameters (as in .github/scripts/count_warnings.sh); drop that entry
# once CEPTR stops generating them.
NOT_PELE = r"/tmp_build_dir/|(^|/)AMReX_buildInfo\.cpp$|/Mechanisms/[^/]*_qss/"


def checks():
    """The Pele checks, comma-separated."""
    with open(CHECKS) as f:
        lines = (line.split("#", 1)[0].strip() for line in f)
        return ",".join(line for line in lines if line)


def clang_tidy_args():
    """The clang-tidy arguments for the Pele code."""
    return [
        f"--config-file={os.path.realpath(CONFIG)}",
        f"--checks={checks()}",
        f"--header-filter={PELE_DIRS}",
        f"--exclude-header-filter={NOT_PELE}",  # clang-tidy 19 or later
    ]


def ci_args():
    """clang-tidy_args, failing on any finding: a database entry means passed."""
    return clang_tidy_args() + ["--warnings-as-errors=*"]


def cmd_args(opts):
    args = clang_tidy_args()
    print(";".join(args) if opts.format == "cmake" else shlex.join(args))


def github_env(**variables):
    """Set variables for the job's later steps (or print them, outside CI)."""
    path = os.environ.get("GITHUB_ENV")
    with open(path, "a") if path else contextlib.nullcontext(sys.stdout) as f:
        for k, v in variables.items():
            f.write(f"{k}={v}\n" if path else f"export {k}={shlex.quote(v)}\n")


def cmd_setup(opts):
    temp = os.environ.get("RUNNER_TEMP", os.getcwd())
    db = os.path.join(temp, "clang-tidy-db")
    os.makedirs(db, exist_ok=True)
    try:
        version = subprocess.run([opts.clang_tidy, "--version"], check=True,
                                 capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit(f"pele_clang_tidy: cannot run {opts.clang_tidy}: {e}")
    # A ccache hit counts as passed, so whatever decides clang-tidy's result
    # must be in the ccache key: the version, the arguments and the files
    # they name. mmclt hashes the same into each database entry.
    # The comments too (CCACHE_COMMENTS), as mmclt's hash: ccache drops them
    # from the preprocessed source, so a NOLINT edit would hit the cache.
    key = os.path.join(db, "key.txt")
    with open(key, "w") as f:
        f.write(version + "\n".join(ci_args()) + "\n")
        for name in (CONFIG, CHECKS):
            with open(name) as g:
                f.write(g.read())
    extra = os.environ.get("CCACHE_EXTRAFILES")
    # Artifact names cannot hold every character of a workflow's name.
    artifact = re.sub(r"[^A-Za-z0-9._-]+", "-", "clang-tidy-db-{}-{}-{}".format(
        os.environ.get("GITHUB_WORKFLOW", "local"),
        os.environ.get("GITHUB_JOB", "local"), opts.name))
    github_env(
        CCACHE_COMMENTS="true",
        CCACHE_EXTRAFILES=f"{extra}:{key}" if extra else key,
        CCACHE_LOGFILE=os.path.join(db, LOG),
        PELE_CLANG_TIDY=opts.clang_tidy,
        PELE_CLANG_TIDY_DB=db,
        PELE_CLANG_TIDY_ARTIFACT=artifact,
        PELE_CLANG_TIDY_SCRIPT=os.path.abspath(__file__),
    )


def load_mmclt():
    path = os.path.join(AMREX, "Tools", "C_scripts", "mmclt.py")
    if not os.path.isfile(path):
        sys.exit(f"pele_clang_tidy: no {path}: is the AMReX submodule checked out?")
    spec = importlib.util.spec_from_file_location("mmclt", path)
    mmclt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mmclt)
    return mmclt


def cmd_run(opts):
    try:
        clang_tidy = os.environ["PELE_CLANG_TIDY"]
        db = os.environ["PELE_CLANG_TIDY_DB"]
        artifact = os.environ["PELE_CLANG_TIDY_ARTIFACT"]
    except KeyError as e:
        sys.exit(f"pele_clang_tidy: {e.args[0]} is not set: run setup first")
    mmclt = load_mmclt()

    # mmclt picks the compilations by a substring of the whole command line,
    # include paths and all, which would also pick AMReX's SUNDIALS bindings
    # (compiled into the PelePhysics library, with its include paths). Pick
    # them by the source's own path instead; the hit and miss counts, which
    # mmclt checks against ccache's statistics, stay those of the whole log.
    # Until mmclt can filter by source path itself: fail on a change of
    # read_compilations' form rather than check the wrong units.
    read_compilations = mmclt.read_compilations
    pele_dirs = re.compile(PELE_DIRS)
    not_pele = re.compile(NOT_PELE)

    def pele_compilations(logfile, identifier):
        compilations, nhits, nmisses = read_compilations(logfile, identifier)
        if any(len(c) != 5 for c in compilations):
            sys.exit("pele_clang_tidy: mmclt.read_compilations has changed")
        pele = [c for c in compilations  # (cwd, compiler, args, source, miss)
                if pele_dirs.search(src := os.path.realpath(os.path.join(c[0] or ".", c[3])))
                and not not_pele.search(src)]
        return pele, nhits, nmisses

    mmclt.read_compilations = pele_compilations

    makefile = os.path.join(db, "clang-tidy.mak")
    db_in = [os.path.join(root, f)
             for root, _, files in os.walk(os.path.join(db, "in"))
             for f in files if f.endswith(".txt")]
    argv = [
        "mmclt.py",
        "--identifier=",  # every compilation; pele_compilations selects
        f"--input={os.path.join(db, LOG)}",
        f"--output={makefile}",
        f"--db-out={os.path.join(db, 'out', artifact + '.txt')}",
        f"--db-dir={os.path.join(db, 'hashes')}",
        f"--clang-tidy={clang_tidy}",
        f"--clang-tidy-args={shlex.join(ci_args())}",
    ]
    if opts.clang:
        argv.append(f"--clang={opts.clang}")
    if db_in:
        argv += ["--db-in"] + db_in
    sys.argv = argv
    mmclt.mmclt(argv)
    # -k: report every failing unit, not just the first
    return subprocess.run(["make", "-k", f"-j{os.cpu_count()}", "-f", makefile]).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("args", help="print the clang-tidy arguments")
    p.add_argument("--format", choices=("shell", "cmake"), default="shell")
    p.set_defaults(func=cmd_args)
    p = sub.add_parser("setup", help="CI: set up ccache and the database names")
    p.add_argument("--clang-tidy", required=True, help="clang-tidy executable")
    p.add_argument("--name", required=True,
                   help="this job's database name, unique among the job's matrix entries")
    p.set_defaults(func=cmd_setup)
    p = sub.add_parser("run", help="CI: check the ccache misses not in the databases")
    p.add_argument("--clang", help="clang++ for hashing (default: that of the clang-tidy version)")
    p.set_defaults(func=cmd_run)
    opts = parser.parse_args()
    sys.exit(opts.func(opts))


if __name__ == "__main__":
    main()
