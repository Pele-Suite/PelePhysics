"""Check that regenerated mechanism files match the committed ones.

Run after regenerating mechanisms in a git checkout. Every file under the
checked paths that differs from HEAD is reported, except for these tolerated
differences in files that git reports as modified:

- the fitted transport coefficients, lines ``COFETA[i] = ...;``,
  ``COFLAM[i] = ...;``, ``COFD[i] = ...;`` and ``COFTD[i] = ...;`` printed as
  ``%.8E``, may differ by a few units in their last digit, because their
  rounding (numpy/LAPACK) can depend on the CPU the generator runs on; an
  exact zero must stay zero;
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
import difflib
import pathlib
import re
import subprocess
import sys
import traceback
from decimal import Decimal

# Only the polynomial fits of transport.py depend on numpy/LAPACK rounding; the
# other %.8E lines it writes (WT, EPS, SIG, DIP, POL, ZROT) copy input values
FITTED_LINE = re.compile(
    r"\s*(?:COFETA|COFLAM|COFD|COFTD)\[\d+\] = ([-+]?\d\.\d{8}E[-+]\d{2});\s*"
)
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
    if Decimal(a) == 0 or Decimal(b) == 0:
        return Decimal(a) == Decimal(b)
    return last_digit_units(a, b) <= max_units


def line_ending(line):
    """Return the line terminator of a line (empty for a last line without one)."""
    return line[len(line.rstrip("\r\n")) :]


def lines_match(a, b, max_units):
    """Compare two lines, terminators included, with the fitted-coefficient tolerance."""
    if a == b:
        return True
    if line_ending(a) != line_ending(b):
        return False
    fit_a, fit_b = FITTED_LINE.fullmatch(a), FITTED_LINE.fullmatch(b)
    if not (fit_a and fit_b):
        return False
    # Same array and index (the text around the value), values within tolerance
    skeleton_a = a[: fit_a.start(1)] + a[fit_a.end(1) :]
    skeleton_b = b[: fit_b.start(1)] + b[fit_b.end(1) :]
    return skeleton_a == skeleton_b and fitted_values_match(
        fit_a.group(1), fit_b.group(1), max_units
    )


def show(line):
    """Return a line for a report; repr() unless it ends with a plain newline."""
    return line.rstrip("\n") if line_ending(line) == "\n" else repr(line)


def first_real_difference(old, new, max_units):
    """Return (old index, new index) of the first change that is not tolerated.

    Blocks that only replace lines one for one with tolerated differences are
    skipped, so a line-count mismatch is reported where it really starts.
    """
    matcher = difflib.SequenceMatcher(
        None, [x[1] for x in old], [x[1] for x in new], autojunk=False
    )
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace" and i2 - i1 == j2 - j1:
            for k in range(i2 - i1):
                if not lines_match(old[i1 + k][1], new[j1 + k][1], max_units):
                    return i1 + k, j1 + k
            continue
        return i1, j1
    return None


def compare(path, committed, regenerated, max_units=2):
    """Return a list of the differences between two versions that are not tolerated.

    Line numbers in the report refer to the committed file.
    """
    old = list(enumerate(committed.splitlines(keepends=True), start=1))
    new = list(enumerate(regenerated.splitlines(keepends=True), start=1))
    if path.endswith(".yaml"):
        old = [x for x in old if not x[1].startswith(VOLATILE_YAML_KEYS)]
        new = [x for x in new if not x[1].startswith(VOLATILE_YAML_KEYS)]
    if len(old) != len(new):
        found = first_real_difference(old, new, max_units)
        i, j = found if found else (0, 0)
        committed_lines = "".join(f"  - {show(x[1])}\n" for x in old[i : i + 3])
        regenerated_lines = "".join(f"  + {show(x[1])}\n" for x in new[j : j + 3])
        where = old[i][0] if i < len(old) else (old[-1][0] + 1 if old else 1)
        return [
            f"{path}: {len(old)} lines committed, {len(new)} regenerated;"
            f" first difference at line {where}:\n"
            f"{committed_lines}{regenerated_lines}".rstrip("\n")
        ]
    problems = []
    for (lineno, a), (_, b) in zip(old, new, strict=True):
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
    untracked = [
        p.decode()
        for p in git("ls-files", "--others", "-z", "--", *args.paths, cwd=root).split(
            b"\0"
        )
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
        return DIFFERENT
    return MATCH


if __name__ == "__main__":
    sys.exit(main())
