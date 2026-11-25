"""Check that regenerated mechanism files match the committed ones.

Run after regenerating mechanisms in a git checkout. Every file under the
checked paths that differs from HEAD is reported, except for these tolerated
differences in files that git reports as modified:

- literals printed as ``%.8E`` (``d.ddddddddE+dd``, the fitted transport
  coefficients) may differ by a few units in their last digit, because their
  rounding (numpy/LAPACK) can depend on the CPU the generator runs on;
- the ``cantera-version``, ``git-commit`` and ``date`` header lines that
  Cantera writes into ``qssa.yaml`` are ignored.

Everything else must be identical: all other literals, the code, the order of
the lines, line endings, the final newline and the file mode. Deleted, added
and untracked files are reported as well.
"""

import argparse
import difflib
import pathlib
import re
import subprocess
import sys
from decimal import Decimal

NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
TRANSPORT_LITERAL = re.compile(r"[-+]?\d\.\d{8}E[-+]\d{2}")
VOLATILE_YAML_KEYS = ("cantera-version:", "git-commit:", "date:")


def git(*args, cwd=None):
    """Run a git command and return its stdout as bytes."""
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, cwd=cwd
    ).stdout


def last_digit_units(a, b):
    """Return how many units of the last printed digit separate two %.8E literals.

    The unit is that of the literal with the larger exponent, so values on either
    side of a power of ten (9.99999999E-03 vs 1.00000000E-02) compare correctly.
    """
    exponent = max(int(a.split("E")[1]), int(b.split("E")[1]))
    unit = Decimal(10) ** (exponent - 8)
    return abs(Decimal(a) - Decimal(b)) / unit


def literals_match(a, b, max_units):
    """Compare two numeric literals: %.8E ones within max_units, others exactly."""
    if a == b:
        return True
    if TRANSPORT_LITERAL.fullmatch(a) and TRANSPORT_LITERAL.fullmatch(b):
        return last_digit_units(a, b) <= max_units
    return False


def line_ending(line):
    """Return the line terminator of a line (empty for a last line without one)."""
    return line[len(line.rstrip("\r\n")) :]


def lines_match(a, b, max_units):
    """Compare two lines, terminators included, with the literal tolerance."""
    if a == b:
        return True
    if line_ending(a) != line_ending(b):
        return False
    num_a, num_b = NUMBER.findall(a), NUMBER.findall(b)
    return (
        NUMBER.sub("#", a) == NUMBER.sub("#", b)
        and len(num_a) == len(num_b)
        and all(
            literals_match(x, y, max_units) for x, y in zip(num_a, num_b, strict=True)
        )
    )


def show(line):
    """Return a line for a report, with its terminator made visible."""
    return repr(line) if line_ending(line) not in ("\n", "") else line.rstrip("\n")


def compare(path, committed, regenerated, max_units=2):
    """Return a list of the differences between two versions that are not tolerated."""
    old = committed.splitlines(keepends=True)
    new = regenerated.splitlines(keepends=True)
    if path.endswith(".yaml"):
        old = [x for x in old if not x.startswith(VOLATILE_YAML_KEYS)]
        new = [x for x in new if not x.startswith(VOLATILE_YAML_KEYS)]
    if len(old) != len(new):
        # Report where the files start to differ
        matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != "equal":
                committed_lines = "".join(
                    f"  - {show(x)}\n" for x in old[i1 : min(i2, i1 + 3)]
                )
                regenerated_lines = "".join(
                    f"  + {show(x)}\n" for x in new[j1 : min(j2, j1 + 3)]
                )
                return [
                    f"{path}: {len(old)} lines committed, {len(new)} regenerated;"
                    f" first difference at line {i1 + 1}:\n"
                    f"{committed_lines}{regenerated_lines}".rstrip("\n")
                ]
    problems = []
    for lineno, (a, b) in enumerate(zip(old, new, strict=True), start=1):
        if not lines_match(a, b, max_units):
            problems.append(f"{path}:{lineno}:\n  - {show(a)}\n  + {show(b)}")
    return problems


def changed_files(root, paths):
    """Return (status, old mode, new mode, path) for each file differing from HEAD."""
    fields = git(
        "diff", "--raw", "-z", "--no-renames", "HEAD", "--", *paths, cwd=root
    ).split(b"\0")
    changes = []
    # Each entry is ":oldmode newmode oldsha newsha status" followed by the path
    for meta, path in zip(fields[0:-1:2], fields[1::2], strict=True):
        old_mode, new_mode, _, _, status = meta.decode()[1:].split()
        changes.append((status, old_mode, new_mode, path.decode()))
    return changes


def main(argv=None):
    """Compare the regenerated files with the committed ones."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "paths",
        nargs="*",
        default=["Mechanisms"],
        help="paths relative to the repository root (default: Mechanisms)",
    )
    parser.add_argument(
        "--max-units",
        type=int,
        default=2,
        help="units in the last digit a %%.8E literal may differ by (default: 2)",
    )
    parser.add_argument(
        "--restore-tolerated",
        action="store_true",
        help="restore the committed version of files whose differences are all tolerated",
    )
    parser.add_argument(
        "--max-report", type=int, default=20, help="differences to print per file"
    )
    args = parser.parse_args(argv)

    root = pathlib.Path(git("rev-parse", "--show-toplevel").decode().strip())
    untracked = [
        p.decode()
        for p in git(
            "ls-files",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            *args.paths,
            cwd=root,
        ).split(b"\0")
        if p
    ]
    changes = changed_files(root, args.paths)

    failed = bool(untracked)
    tolerated = []
    for path in untracked:
        print(f"{path}: new file, not committed")
    for status, old_mode, new_mode, path in changes:
        if status == "D":
            failed = True
            print(f"{path}: deleted")
            continue
        if status == "A":
            failed = True
            print(f"{path}: new file, not committed")
            continue
        problems = []
        if old_mode != new_mode:
            problems.append(f"{path}: mode changed from {old_mode} to {new_mode}")
        problems += compare(
            path,
            git("show", f"HEAD:{path}", cwd=root).decode(),
            (root / path).read_bytes().decode(),
            args.max_units,
        )
        if problems:
            failed = True
            print(f"{path}: {len(problems)} difference(s) beyond tolerance")
            for p in problems[: args.max_report]:
                print(p)
        else:
            tolerated.append(path)
    print(
        f"{len(changes)} changed file(s), {len(tolerated)} within tolerance, "
        f"{len(untracked)} untracked"
    )
    if args.restore_tolerated and tolerated:
        git("checkout", "HEAD", "--", *tolerated, cwd=root)
        print(f"restored {len(tolerated)} file(s) within tolerance")
    if failed:
        print(
            "Committed mechanisms do not match the regenerated ones. Regenerate"
            " them with the locked versions (uv sync --locked) and commit the"
            " result, or apply the regenerated-mechanisms patch of the CI run"
            " (see Docs/sphinx/Ceptr.rst)."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
