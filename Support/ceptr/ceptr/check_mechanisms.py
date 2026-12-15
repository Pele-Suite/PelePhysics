"""Check that regenerated mechanism files match the committed ones.

Run after regenerating mechanisms in a git checkout. Every file under the
checked paths that differs from HEAD is reported, except for these tolerated
differences in files that git reports as modified:

- the fitted transport coefficients, printed as ``%.8E`` in the
  ``constexpr amrex::Real fit[...] = {...};`` tables of ``egtransetCOFETA``,
  ``egtransetCOFLAM``, ``egtransetCOFD`` and ``egtransetCOFTD``, may differ
  by a few units in their last digit, because their rounding (numpy/LAPACK)
  can depend on the CPU the generator runs on; an exact zero must stay zero;
- the ``cantera-version``, ``git-commit`` and ``date`` header lines that
  Cantera writes into ``qssa.yaml`` are ignored.

Everything else must be identical: all other literals, the code, the order of
the lines, line endings, the final newline and the file mode. Deleted, added
and untracked files are reported as well, untracked files even when a
.gitignore pattern matches them.

Exit status: 0 when everything matches, 1 when there are differences beyond
the tolerance, 2 when the check itself fails (an error, or bad arguments), so
that a caller can tell a broken check from a real difference.
"""

import argparse
import pathlib
import re
import subprocess
import sys
import traceback
from decimal import Decimal

from ceptr.writer import FIT_TABLE

# Only the polynomial fits of transport.py depend on numpy/LAPACK rounding; it
# writes them in tables named FIT_TABLE (write_fits), from FIT_START to the "};" that
# ends the initialiser. Its other %.8E values (EPS, SIG, ...) copy input values.
FIT_START = f"constexpr amrex::Real {FIT_TABLE}["
LITERAL = re.compile(r"([-+]?\d\.\d{8}E[-+]\d{2})")
VOLATILE_YAML_KEYS = ("cantera-version:", "git-commit:", "date:")

# Exit statuses: argparse already exits with 2 on bad arguments
MATCH, DIFFERENT, ERROR = 0, 1, 2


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


def fitted_values_match(a, b, max_units):
    """Compare two fitted-coefficient literals within max_units; zero only matches zero."""
    value_a, value_b = Decimal(a), Decimal(b)
    if value_a == 0 or value_b == 0:
        return value_a == value_b
    return last_digit_units(a, b) <= max_units


def fitted_lines(lines):
    """Return, for each line, whether it is in a table of fitted coefficients."""
    flags, inside = [], False
    for line in lines:
        inside = inside or FIT_START in line
        flags.append(inside)
        if inside and "};" in line:
            inside = False
    return flags


def line_ending(line):
    """Return the line terminator of a line (empty for a last line without one)."""
    return line[len(line.rstrip("\r\n")) :]


def lines_match(a, b, max_units, fitted):
    """Compare two lines, terminators included, with the fitted-coefficient tolerance.

    fitted: the line is in a table of fitted coefficients (fitted_lines).
    """
    if a == b:
        return True
    if not fitted or line_ending(a) != line_ending(b):
        return False
    # split: the text around the values at even positions, the values at odd
    parts_a, parts_b = LITERAL.split(a), LITERAL.split(b)
    return (
        len(parts_a) == len(parts_b)
        and parts_a[::2] == parts_b[::2]
        and all(
            fitted_values_match(x, y, max_units)
            for x, y in zip(parts_a[1::2], parts_b[1::2], strict=True)
        )
    )


def show(line):
    """Return a line for a report; repr() unless it ends with a plain newline."""
    return line.rstrip("\n") if line_ending(line) == "\n" else repr(line)


def first_real_difference(old, new, max_units, fitted):
    """Return the index of the first line pair that differs beyond tolerance.

    The lines before it match one for one (within tolerance), so a line-count
    mismatch is reported where it really starts: at the end of the shorter
    file if that is all there is. A linear walk: a diff of the 100k-line
    headers would take minutes.
    """
    for i, ((_, a), (_, b)) in enumerate(zip(old, new, strict=False)):
        if not lines_match(a, b, max_units, fitted[i]):
            return i
    return min(len(old), len(new))


def compare(path, committed, regenerated, max_units=2):
    """Return a list of the differences between two versions that are not tolerated.

    Line numbers in the report refer to the committed file.
    """
    old = list(enumerate(committed.splitlines(keepends=True), start=1))
    new = list(enumerate(regenerated.splitlines(keepends=True), start=1))
    if path.endswith(".yaml"):
        old = [x for x in old if not x[1].startswith(VOLATILE_YAML_KEYS)]
        new = [x for x in new if not x[1].startswith(VOLATILE_YAML_KEYS)]
    fitted = fitted_lines([line for _, line in old])
    if len(old) != len(new):
        i = first_real_difference(old, new, max_units, fitted)
        committed_lines = "".join(f"  - {show(x[1])}\n" for x in old[i : i + 3])
        regenerated_lines = "".join(f"  + {show(x[1])}\n" for x in new[i : i + 3])
        where = old[i][0] if i < len(old) else (old[-1][0] + 1 if old else 1)
        return [
            f"{path}: {len(old)} lines committed, {len(new)} regenerated;"
            f" first difference at line {where}:\n"
            f"{committed_lines}{regenerated_lines}".rstrip("\n")
        ]
    problems = []
    for (lineno, a), (_, b), in_fit in zip(old, new, fitted, strict=True):
        if not lines_match(a, b, max_units, in_fit):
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
    """Compare the regenerated files with the committed ones; return the exit status."""
    try:
        return check(argv)
    except Exception:
        traceback.print_exc()
        print("check-mechanisms failed: nothing was compared")
        return ERROR


def check(argv):
    """Parse the arguments, compare, and return MATCH or DIFFERENT."""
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
        help="units in the last digit a fitted transport coefficient may differ by"
        " (default: 2)",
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
    # Without --exclude-standard: the root .gitignore has broad patterns (out*,
    # plt*, chk*) that a generated file could match
    listing = git("ls-files", "--others", "-z", "--", *args.paths, cwd=root)
    untracked = [p.decode() for p in listing.split(b"\0") if p]
    changes = changed_files(root, args.paths)

    failed = bool(untracked)
    tolerated = []
    for path in untracked:
        print(f"{path}: new file, not committed")
    for status, old_mode, new_mode, path in changes:
        if status in ("D", "A"):
            failed = True
            print(
                f"{path}: {'deleted' if status == 'D' else 'new file, not committed'}"
            )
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
        return DIFFERENT
    return MATCH


if __name__ == "__main__":
    sys.exit(main())
