#!/usr/bin/env python3
"""clang-tidy for the Pele codes: AMReX's checks plus pele-checks.txt.

PelePhysics, PeleC and PeleLMeX all use this script from PelePhysics (their
submodule), with the AMReX next to it, so a commit's checks follow the AMReX
it builds with.

  pele_clang_tidy.py args [--format shell|cmake]
      The clang-tidy arguments: AMReX's .clang-tidy, the Pele checks and the
      Pele header filter. CMake builds use them (PeleClangTidy.cmake).

  pele_clang_tidy.py setup --clang-tidy EXE --name NAME
  pele_clang_tidy.py run --build-dir DIR
      CI, with AMReX's database of units that passed (Tools/C_scripts/mmclt.py):
      after `setup`, configure (no build) with build.cmake, which exports the
      compile commands; `run` hashes every Pele translation unit in them as
      clang sees it and checks only those whose hash is not in the database.
      See .github/actions/setup-clang-tidy and run-clang-tidy.
"""

import argparse
import contextlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AMREX = os.path.join(HERE, "..", "..", "Submodules", "amrex")
CONFIG = os.path.join(AMREX, ".clang-tidy")
CHECKS = os.path.join(HERE, "pele-checks.txt")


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
        subprocess.run([opts.clang_tidy, "--version"], check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit(f"pele_clang_tidy: cannot run {opts.clang_tidy}: {e}")
    # Artifact names cannot hold every character of a workflow's name.
    artifact = re.sub(r"[^A-Za-z0-9._-]+", "-", "clang-tidy-db-{}-{}-{}".format(
        os.environ.get("GITHUB_WORKFLOW", "local"),
        os.environ.get("GITHUB_JOB", "local"), opts.name))
    github_env(
        # SUNDIALS writes its configure time into sundials_config.h
        # (SUN_JOB_ID, SUN_JOB_START_TIME) unless these are set, which would
        # change every unit's hash on every run. Non-zero: SUNDIALS tests
        # them with if($ENV{...}), and 0 is false.
        CI_JOB_ID="1",
        CI_JOB_STARTED_AT="1",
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
    commands = os.path.join(opts.build_dir, "compile_commands.json")
    try:
        with open(commands) as f:
            entries = json.load(f)
    except (OSError, ValueError) as e:
        sys.exit(f"pele_clang_tidy: cannot read {commands} (configure with build.cmake, "
                 f"which exports it): {e}")

    # The Pele translation units of the build, by the source's own path (not
    # its include paths, which AMReX's SUNDIALS bindings, compiled into the
    # PelePhysics library, share), as mmclt's (cwd, compiler, arguments,
    # source, miss) compilations, every one a miss: the database alone
    # decides what to check.
    pele_dirs = re.compile(PELE_DIRS)
    not_pele = re.compile(NOT_PELE)
    #
    # A code's Source files are compiled once per executable (27 times for
    # PeleC's Advance.cpp), mostly with the same macros and a different
    # mechanism's headers. Check each source once per set of macros (the
    # EOS, transport, soot, spray... choices), not per mechanism: 2-3 times
    # fewer units, missing only code that a mechanism's own macros switch.
    compilations = []
    seen = set()
    for e in entries:
        src = os.path.realpath(os.path.join(e["directory"], e["file"]))
        if not pele_dirs.search(src) or not_pele.search(src):
            continue
        tokens = e.get("arguments") or shlex.split(e["command"])
        key = (src, frozenset(t for t in tokens if t.startswith("-D")))
        if key in seen:
            continue
        seen.add(key)
        while tokens and os.path.basename(tokens[0]).startswith("ccache"):
            tokens = tokens[1:]  # a compiler launcher
        parsed = mmclt.split_command(tokens)
        if parsed is None or len(parsed) != 3:
            sys.exit(f"pele_clang_tidy: cannot parse the compile command of {e['file']}")
        compilations.append((e["directory"], *parsed, True))
    if not compilations:
        sys.exit(f"pele_clang_tidy: no Pele translation units in {commands}")
    # mmclt reads its compilations from a ccache log; hand it these instead.
    # Until mmclt can read a compile_commands.json itself.
    mmclt.read_compilations = lambda logfile, identifier: (compilations, 0, len(compilations))

    makefile = os.path.join(db, "clang-tidy.mak")
    db_out = os.path.join(db, "out", artifact + ".txt")
    db_dir = os.path.join(db, "hashes")
    db_in = [os.path.join(root, f)
             for root, _, files in os.walk(os.path.join(db, "in"))
             for f in files if f.endswith(".txt")]
    argv = [
        "mmclt.py",
        f"--input={commands}",
        "--ccache=",  # no ccache statistics to check
        f"--output={makefile}",
        f"--db-out={db_out}",
        f"--db-dir={db_dir}",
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
    rc = subprocess.run(["make", "-k", f"-j{os.cpu_count()}", "-f", makefile]).returncode
    if rc:
        # mmclt lists the database only when every unit passes. The units
        # that passed are in db_dir all the same (a unit's hash is written
        # only after clang-tidy passes it, and the known ones up front):
        # keep them, so that a run with findings does not leave the next run
        # to check every unit again.
        with open(db_out, "w") as f:
            f.writelines(h + "\n" for h in sorted(os.listdir(db_dir)))
        print(f"pele_clang_tidy: findings; {len(os.listdir(db_dir))} units that passed kept in {db_out}")
    return rc


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("args", help="print the clang-tidy arguments")
    p.add_argument("--format", choices=("shell", "cmake"), default="shell")
    p.set_defaults(func=cmd_args)
    p = sub.add_parser("setup", help="CI: set up the database names")
    p.add_argument("--clang-tidy", required=True, help="clang-tidy executable")
    p.add_argument("--name", required=True,
                   help="this job's database name, unique among the job's matrix entries")
    p.set_defaults(func=cmd_setup)
    p = sub.add_parser("run", help="CI: check the units not in the databases")
    p.add_argument("--build-dir", required=True,
                   help="the configured build (with build.cmake), for its compile_commands.json")
    p.add_argument("--clang", help="clang++ for hashing (default: that of the clang-tidy version)")
    p.set_defaults(func=cmd_run)
    opts = parser.parse_args()
    sys.exit(opts.func(opts))


if __name__ == "__main__":
    main()
