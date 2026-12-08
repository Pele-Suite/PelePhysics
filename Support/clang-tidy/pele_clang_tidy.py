#!/usr/bin/env python3
"""clang-tidy for the Pele codes: AMReX's checks plus pele-checks.txt.

PelePhysics, PeleC and PeleLMeX all use this script from PelePhysics (their
submodule). The checks are in the .clang-tidy at the root of PelePhysics,
generated from the AMReX next to it and pele-checks.txt; PeleC and PeleLMeX
keep a copy of it (their CI checks it is the same), so editors (clangd) and
plain clang-tidy runs find the same checks as CI.

  pele_clang_tidy.py config [--check]
      Write the generated .clang-tidy, or with --check fail (and show the
      difference) when it is out of date: after an AMReX update that changes
      AMReX's checks, or an edit of pele-checks.txt.

  pele_clang_tidy.py args [--format shell|cmake]
      The clang-tidy arguments: the generated .clang-tidy, with the header
      filters anchored at the Pele checkouts. CMake builds use them
      (PeleClangTidy.cmake).

  pele_clang_tidy.py check --build-dir DIR [--checks CHECKS] [--fix]
                          [--clang-tidy EXE] [-j N] [FILE_REGEX ...]
      A local run of the units CI checks (without its database): every Pele
      translation unit of a configured build (cmake -C build.cmake), once per
      set of macros, or only those whose path matches a FILE_REGEX, with the
      run-clang-tidy of the same LLVM. --checks narrows the checks, e.g.
      '-*,performance-avoid-endl'; --fix applies the fixes clang-tidy offers.

  pele_clang_tidy.py gnumake --build-dir DIR [MAKE_ARGS ...]
      From a GNUmake build directory (Testing/Exec/*), add that build's
      compile commands (make -n -B MAKE_ARGS) to DIR/compile_commands.json,
      for `check` or `run`, without compiling: only the headers that AMReX's
      GNUmake generates (AMReX_Config.H, AMReX_Version.H) are made, in a
      build tree named after MAKE_ARGS unless they set TMP_BUILD_DIR. Several
      builds can share a DIR.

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
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
AMREX = os.path.join(HERE, "..", "..", "Submodules", "amrex")
AMREX_CONFIG = os.path.join(AMREX, ".clang-tidy")
CHECKS = os.path.join(HERE, "pele-checks.txt")
CONFIG = os.path.join(HERE, "..", "..", ".clang-tidy")


def pele_roots():
    """PelePhysics' checkout, and PeleC's or PeleLMeX's when it is their
    submodule (<root>/Submodules/PelePhysics)."""
    roots = [os.path.abspath(os.path.join(HERE, "..", ".."))]
    parent = os.path.dirname(roots[0])
    if os.path.basename(parent) == "Submodules":
        roots.append(os.path.dirname(parent))
    return sorted({p for r in roots for p in (r, os.path.realpath(r))})


# The Pele code: Source, Exec and Testing/Exec of those checkouts. Anchored
# at them, so that neither a checkout under a directory of one of those
# names (~/Source/PeleC) nor a submodule's own directory of one (AMReX has
# some, in its Tests) counts. The header filter sees a header's path as
# included: absolute, or relative to a GNUmake build in the repository
# (-I../../../Source, or -I../../../Submodules/PelePhysics/Source in PeleC's
# and PeleLMeX's).
PELE_DIRS = "^({})/(Source|Exec|Testing/Exec)/|^(\\.\\./)+(Submodules/PelePhysics/)?(Source|Exec)/".format(
    # Python's re.escape also escapes '-', which POSIX regular expressions
    # (clang-tidy's) do not define.
    "|".join(re.sub(r"([.^$|()\[\]{}*+?\\])", r"\\\1", r) for r in pele_roots()))
# Sources that are not Pele code although under those directories: AMReX's
# generated build info (in GNUmake's tmp_build_dir, or CMake's build tree),
# and the CEPTR-generated mechanisms, whose findings wait for the CEPTR
# overhaul (the QSS ones also have unused variables and parameters, as in
# .github/scripts/count_warnings.sh): drop that entry when CEPTR generates
# code that passes. Mechanisms are not under PELE_DIRS, so this entry only
# matters for a checkout under a directory named Source or Exec.
NOT_PELE = r"/tmp_build_dir/|(^|/)AMReX_buildInfo\.cpp$|/Mechanisms/"

# The same for the generated .clang-tidy, which editors and plain clang-tidy
# runs read wherever the code is checked out, so not anchored: any Source or
# Exec directory, except those of the third-party submodules and the
# installed third-party libraries, and NOT_PELE.
CONFIG_HEADER_FILTER = r"/(Source|Exec)/"
CONFIG_EXCLUDE_HEADER_FILTER = r"/Submodules/(amrex|sundials|AMReX-Hydro)/|/ThirdParty/|" + NOT_PELE


CHECK_GLOB = re.compile(r"-?[A-Za-z0-9.*-]+")


def pele_checks():
    """The entries of pele-checks.txt, in order."""
    with open(CHECKS) as f:
        lines = (line.split("#", 1)[0].strip() for line in f)
        entries = [line for line in lines if line]
    bad = [e for e in entries if not CHECK_GLOB.fullmatch(e)]
    if bad:
        sys.exit(f"pele_clang_tidy: {CHECKS}: not a check: {', '.join(bad)}")
    return entries


def amrex_config():
    """AMReX's Checks entries, in order, and its HeaderFileExtensions line.

    AMReX's .clang-tidy is YAML, read here without a YAML library (CI and
    developers need nothing installed): its top-level keys must be those
    below, and its Checks a block scalar of comma-separated globs. Anything
    else stops the generation rather than being dropped."""
    known = {"Checks", "HeaderFilterRegex", "HeaderFileExtensions"}
    with open(AMREX_CONFIG) as f:
        lines = f.read().splitlines()
    keys = {}
    current = None
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = re.match(r"([A-Za-z]+):(.*)", line)
        if m:
            current = m.group(1)
            if current not in known:
                sys.exit(f"pele_clang_tidy: {AMREX_CONFIG}: key {current} is new: "
                         "teach amrex_config() about it")
            keys[current] = [m.group(2).strip()]
        elif current and line[:1].isspace():
            keys[current].append(line.strip())
        else:
            sys.exit(f"pele_clang_tidy: {AMREX_CONFIG}: cannot read the line {line!r}")
    if keys.get("Checks", [""])[0] not in (">", ">-", "|", "|-"):
        sys.exit(f"pele_clang_tidy: {AMREX_CONFIG}: Checks is not a block scalar")
    text = " ".join(keys["Checks"][1:]).replace("'", "").replace('"', "")
    entries = [e.strip() for e in text.split(",") if e.strip()]
    bad = [e for e in entries if not CHECK_GLOB.fullmatch(e)]
    if not entries or bad:
        sys.exit(f"pele_clang_tidy: {AMREX_CONFIG}: cannot read Checks ({', '.join(bad)})")
    extensions = " ".join(keys.get("HeaderFileExtensions", []))
    return entries, extensions


def yaml_quote(s):
    return "'" + s.replace("'", "''") + "'"


def generated_config():
    """The text of the generated .clang-tidy."""
    amrex, extensions = amrex_config()
    out = [
        "# Generated by Support/clang-tidy/pele_clang_tidy.py config: do not edit.",
        "# AMReX's checks (Submodules/amrex/.clang-tidy), then the Pele changes",
        "# (Support/clang-tidy/pele-checks.txt; a later entry wins). Edit that file",
        "# and regenerate:",
        "#",
        "#   python3 Support/clang-tidy/pele_clang_tidy.py config",
        "#",
        "# PeleC and PeleLMeX keep a copy of this file: their CI checks it is",
        "# their PelePhysics submodule's (copy it again when bumping). CI anchors",
        "# the header filters at the checkouts (pele_clang_tidy.py args); these",
        "# hold for any checkout: the Pele Source and Exec directories, without",
        "# the third-party code and the mechanisms.",
        "# ExcludeHeaderFilterRegex needs clang-tidy (and clangd) 19 or later.",
        "Checks: >-",
    ]
    entries = amrex + pele_checks()
    out += [f"  {e}," for e in entries[:-1]] + [f"  {entries[-1]}"]
    out += [
        "WarningsAsErrors: ''",
        f"HeaderFilterRegex: {yaml_quote(CONFIG_HEADER_FILTER)}",
        f"ExcludeHeaderFilterRegex: {yaml_quote(CONFIG_EXCLUDE_HEADER_FILTER)}",
    ]
    if extensions:
        # The Pele headers end in .H, which is not among clang-tidy's defaults
        out.append(f"HeaderFileExtensions: {extensions}")
    out.append("FormatStyle: none")
    return "\n".join(out) + "\n"


def cmd_config(opts):
    text = generated_config()
    path = os.path.realpath(CONFIG)
    if opts.check:
        try:
            with open(path) as f:
                old = f.read()
        except OSError:
            old = ""
        if old == text:
            print(f"{path} is up to date")
            return 0
        import difflib
        sys.stdout.writelines(difflib.unified_diff(
            old.splitlines(True), text.splitlines(True), "committed", "generated"))
        print(f"\n{path} is out of date: run python3 {os.path.relpath(__file__)} config, "
              "and commit the result", file=sys.stderr)
        return 1
    with open(path, "w") as f:
        f.write(text)
    print(f"wrote {path}")
    return 0


def clang_tidy_args():
    """The clang-tidy arguments for the Pele code: the generated .clang-tidy,
    with the header filters anchored at the Pele checkouts."""
    return [
        f"--config-file={os.path.realpath(CONFIG)}",
        f"--header-filter={PELE_DIRS}",
        f"--exclude-header-filter={NOT_PELE}",  # clang-tidy 19 or later
    ]


def cmd_args(opts):
    args = clang_tidy_args()
    print(";".join(args) if opts.format == "cmake" else shlex.join(args))


def entry_tokens(e):
    """A compile_commands.json entry's command, as a list."""
    return e.get("arguments") or shlex.split(e["command"])


def pele_units(entries):
    """The Pele translation units of a compile_commands.json, by the source's
    own path (not its include paths, which AMReX's SUNDIALS bindings,
    compiled into the PelePhysics library, share): (entry, tokens), one per
    source and set of macros.

    A code's Source files are compiled once per executable (27 times for
    PeleC's Advance.cpp), mostly with the same macros and a different
    mechanism's headers. Check each source once per set of macros (the EOS,
    transport, soot, spray... choices), not per executable: 2-3 times fewer
    units. This misses what the skipped executables' own headers change in a
    source: a mechanism's macros, and the case's headers (PeleC puts each
    case's directory, with its prob.H and prob_parm.H, on the include path
    of every source), such as a template instantiated with a case's types.
    Those headers themselves are still checked, in their case's own units."""
    pele_dirs = re.compile(PELE_DIRS)
    not_pele = re.compile(NOT_PELE)
    seen = set()
    for e in entries:
        src = os.path.realpath(os.path.join(e["directory"], e["file"]))
        if not pele_dirs.search(src) or not_pele.search(src):
            continue
        tokens = entry_tokens(e)
        key = (src, frozenset(t for t in tokens if t.startswith("-D")))
        if key not in seen:
            seen.add(key)
            yield e, tokens


def read_compile_commands(build_dir):
    commands = os.path.join(build_dir, "compile_commands.json")
    try:
        with open(commands) as f:
            return commands, json.load(f)
    except (OSError, ValueError) as e:
        sys.exit(f"pele_clang_tidy: cannot read {commands} (configure with build.cmake, "
                 f"which exports it, or add a GNUmake build's with gnumake): {e}")


def cmd_check(opts):
    clang_tidy = shutil.which(opts.clang_tidy)
    if clang_tidy is None:
        sys.exit(f"pele_clang_tidy: cannot find {opts.clang_tidy}")
    # The helpers of the same LLVM: next to clang-tidy, or on the PATH with
    # its suffix (-21 on apt)
    bindir = os.path.dirname(os.path.realpath(clang_tidy))
    suffix = re.sub(r"^clang-tidy", "", os.path.basename(clang_tidy))

    def tool(name):
        for t in (os.path.join(bindir, name + suffix), os.path.join(bindir, name)):
            if os.path.isfile(t):
                return t
        return shutil.which(name + suffix) if suffix else None

    run_clang_tidy = tool("run-clang-tidy")
    if run_clang_tidy is None:
        sys.exit(f"pele_clang_tidy: no run-clang-tidy of the same LLVM as {clang_tidy}")
    commands, entries = read_compile_commands(opts.build_dir)
    units = [e for e, _ in pele_units(entries)]
    if not units:
        sys.exit(f"pele_clang_tidy: no Pele translation units in {commands}")
    argv = [
        run_clang_tidy, "-quiet", f"-j{opts.jobs}",
        f"-clang-tidy-binary={clang_tidy}",
        # run-clang-tidy spells clang-tidy's --options with one dash
        *(a[1:] for a in clang_tidy_args()),
    ]
    if opts.checks:
        argv.append(f"-checks={opts.checks}")
    if opts.fix:
        replacements = tool("clang-apply-replacements")
        if replacements is None:
            sys.exit("pele_clang_tidy: --fix needs clang-apply-replacements of the same LLVM")
        argv += ["-fix", f"-clang-apply-replacements-binary={replacements}"]
    if sys.platform == "darwin":
        # An LLVM clang-tidy (Homebrew's) does not find the SDK by itself
        with contextlib.suppress(OSError, subprocess.CalledProcessError):
            sdk = subprocess.run(["xcrun", "--show-sdk-path"], check=True,
                                 capture_output=True, text=True).stdout.strip()
            if sdk:
                argv.append(f"-extra-arg=-isysroot{sdk}")
    argv += opts.files  # run-clang-tidy's own filter on the units' paths
    # The units CI checks (pele_units), in a database of their own
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "compile_commands.json"), "w") as f:
            json.dump(units, f)
        return subprocess.run(argv + [f"-p={tmp}"]).returncode


PATH_OPTION = re.compile(r"(-isystem|-iquote|-idirafter|-include|-I)(.*)")


def absolute_paths(tokens, cwd):
    """A compile command's include paths absolute: clang-tidy's header
    filters (PELE_DIRS, NOT_PELE) see a header by the path it is included
    under, and GNUmake's are relative (-I., -I../../../Source)."""
    out = []
    after_option = False
    for t in tokens:
        m = PATH_OPTION.fullmatch(t)
        if after_option:
            t = os.path.normpath(os.path.join(cwd, t))
        elif m and m.group(2):
            t = m.group(1) + os.path.normpath(os.path.join(cwd, m.group(2)))
        after_option = bool(m) and not m.group(2)
        out.append(t)
    return out


def make_variables(make, make_args, *names):
    """The values of a GNUmake build's variables, by AMReX's print-%."""
    out = subprocess.run([make, *make_args, *(f"print-{n}" for n in names)], check=True,
                         capture_output=True, text=True).stdout
    values = []
    for n in names:
        found = re.search(rf"^{n} is (.*)$", out, re.M)
        if found is None:
            sys.exit(f"pele_clang_tidy: make print-{n} printed nothing (not an AMReX GNUmake build?)")
        values.append(found.group(1).strip())
    return values


def cmd_gnumake(opts):
    make = os.environ.get("MAKE", "make")
    args = list(opts.make_args)
    # A tree for each build: the generated AMReX_Config.H holds the build's
    # DEFINES (Eos_Model, NUM_SOOT_MOMENTS, ...), which srcTempDir's options
    # suffix does not tell apart. Named by the arguments, so stable across runs.
    if not any(a.startswith("TMP_BUILD_DIR=") for a in args):
        name = hashlib.sha256(shlex.join(args).encode()).hexdigest()[:12]
        args.append(f"TMP_BUILD_DIR=tmp_build_dir/{name}")
    (temp,) = make_variables(make, args, "srcTempDir")
    # The headers that the compiles need, made afresh with -B: their rule has
    # no prerequisites, and srcTempDir does not name every option they record
    headers = [os.path.join(temp, h) for h in ("AMReX_Config.H", "AMReX_Version.H")]
    subprocess.run([make, "-B", *args, *headers], check=True, stdout=subprocess.DEVNULL)
    dry = subprocess.run([make, "-n", "-B", *args], check=True,
                         capture_output=True, text=True).stdout

    commands = os.path.join(opts.build_dir, "compile_commands.json")
    entries = []
    if os.path.isfile(commands):
        _, entries = read_compile_commands(opts.build_dir)
    seen = {(e["directory"], tuple(entry_tokens(e))) for e in entries}
    sources = load_mmclt().SOURCE_EXTS
    cwd = os.getcwd()
    found = added = 0
    for line in dry.splitlines():
        try:
            tokens = shlex.split(line)
        except ValueError:
            if " -c " in line:
                print(f"pele_clang_tidy: skipping a command shlex cannot split: {line}",
                      file=sys.stderr)
            continue
        if "-c" not in tokens:
            continue
        i = tokens.index("-c")
        if i + 1 >= len(tokens) or not tokens[i + 1].endswith(sources):
            continue
        found += 1
        tokens = absolute_paths(tokens, cwd)
        source = os.path.normpath(os.path.join(cwd, tokens[i + 1]))
        tokens[i + 1] = source
        key = (cwd, tuple(tokens))
        if key not in seen:
            seen.add(key)
            entries.append({"directory": cwd, "file": source, "arguments": tokens})
            added += 1
    if not found:
        sys.exit(f"pele_clang_tidy: no compile commands in make -n -B {shlex.join(opts.make_args)}")
    os.makedirs(opts.build_dir, exist_ok=True)
    with open(commands, "w") as f:
        json.dump(entries, f, indent=1)
    print(f"pele_clang_tidy: {added} of {found} compile commands added to {commands}")
    return 0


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
    commands, entries = read_compile_commands(opts.build_dir)

    # The Pele translation units (pele_units) as mmclt's (cwd, compiler,
    # arguments, source, miss) compilations, every one a miss: the database
    # alone decides what to check.
    compilations = []
    for e, tokens in pele_units(entries):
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
        # Failing on any finding: a database entry means passed
        f"--clang-tidy-args={shlex.join(clang_tidy_args() + ['--warnings-as-errors=*'])}",
    ]
    if db_in:
        argv += ["--db-in"] + db_in
    # mmclt(argv) parses sys.argv, not its argument (until AMReX fixes it)
    sys.argv = argv
    mmclt.mmclt(argv)
    # mmclt's summary before clang-tidy's output, which make writes straight
    # to the file descriptor (stdout is a pipe, through tee, in CI)
    sys.stdout.flush()
    # -k: report every failing unit, not just the first
    rc = subprocess.run(["make", "-k", f"-j{os.cpu_count()}", "-f", makefile]).returncode
    if rc:
        # mmclt lists the database only when every unit passes. The units
        # that passed are in db_dir all the same (a unit's hash is written
        # only after clang-tidy passes it, and the known ones up front):
        # keep them, so that a run with findings does not leave the next run
        # to check every unit again.
        passed = sorted(os.listdir(db_dir))
        with open(db_out, "w") as f:
            f.writelines(h + "\n" for h in passed)
        print(f"pele_clang_tidy: findings; {len(passed)} units that passed kept in {db_out}")
    return rc


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("config", help="write the generated .clang-tidy")
    p.add_argument("--check", action="store_true",
                   help="fail when the committed .clang-tidy is out of date")
    p.set_defaults(func=cmd_config)
    p = sub.add_parser("args", help="print the clang-tidy arguments")
    p.add_argument("--format", choices=("shell", "cmake"), default="shell")
    p.set_defaults(func=cmd_args)
    p = sub.add_parser("check", help="a local run over a configured build")
    p.add_argument("--build-dir", required=True,
                   help="the build directory of the compile_commands.json (build.cmake or gnumake)")
    p.add_argument("--checks", help="clang-tidy's -checks, after the generated .clang-tidy's")
    p.add_argument("--fix", action="store_true", help="apply clang-tidy's fixes")
    p.add_argument("--clang-tidy", default="clang-tidy",
                   help="clang-tidy executable (CI uses version 21)")
    p.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1)
    p.add_argument("files", nargs="*", metavar="FILE_REGEX",
                   help="check only the units whose path matches one of these")
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("gnumake", help="add a GNUmake build's compile commands")
    p.add_argument("--build-dir", required=True,
                   help="the directory of the compile_commands.json to add to")
    p.add_argument("make_args", nargs=argparse.REMAINDER, metavar="MAKE_ARGS",
                   help="the build's make arguments (COMP=llvm DIM=3 ...)")
    p.set_defaults(func=cmd_gnumake)
    p = sub.add_parser("setup", help="CI: set up the database names")
    p.add_argument("--clang-tidy", required=True, help="clang-tidy executable")
    p.add_argument("--name", required=True,
                   help="this job's database name, unique among the job's matrix entries")
    p.set_defaults(func=cmd_setup)
    p = sub.add_parser("run", help="CI: check the units not in the databases")
    p.add_argument("--build-dir", required=True,
                   help="the build directory of the compile_commands.json (build.cmake or gnumake)")
    p.set_defaults(func=cmd_run)
    opts = parser.parse_args()
    sys.exit(opts.func(opts))


if __name__ == "__main__":
    main()
