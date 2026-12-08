#!/usr/bin/env python3
"""Checks on the output of a Pele run, shared by PeleC, PeleLMeX and PelePhysics.

  pele_checks.py conservation ...     totals conserved (closed domains) or
                                      budgets closed (open domains)
  pele_checks.py bounds ...           no NaN or Inf, quantities within bounds
  pele_checks.py value ...            summary columns within a case's bounds
  pele_checks.py order ...            observed order of accuracy over resolutions
  pele_checks.py compare ...          two plot files of the same problem agree
  pele_checks.py compare-summary ...  two summaries of the same problem agree

The numbers come from PelePhysics' DiagSummary (Source/Utility/Diagnostics),
which both codes write the same way: one CSV row per step of volume
integrals (int_<field>), extrema (min_<field>, max_<field>) and norms
(L1_<field>, L2_<field>, Linf_<field>), over the cells not covered by a finer
level or the EB. PeleTesting.cmake asks for the fields each check needs. Two
things DiagSummary does not give come from elsewhere: open-domain budgets
(PeleLMeX's temporals, which have the boundary fluxes) and whole-field
comparisons (fcompare on plot files).

Each prints what it measured and exits non-zero when a check fails (1) or
the output cannot be checked (2), so a ctest command can chain it after the
run. Only the Python standard library: test environments need nothing
installed.
"""

import argparse
import csv
import glob
import math
import os
import re
import subprocess
import sys

SUMMARY_FILE = "pele_summary.csv"  # PeleTesting.cmake's DiagSummary output


class CheckError(Exception):
    """A failed check, or output that cannot be checked."""


# ------------------------------------------------------------------ readers
def read_csv_log(path):
    """A CSV file a run appends to, with a header line starting "iter," at
    the start of each run or restart (DiagSummary, PeleLMeX's temporals):
    {column: [values]} of the rows after the last header."""
    with open(path) as f:
        lines = f.read().splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith("iter,")]
    if not starts:
        raise CheckError(f"{path}: no header line")
    rows = list(csv.reader(lines[starts[-1]:]))
    header, data = rows[0], [r for r in rows[1:] if r]
    if not data:
        raise CheckError(f"{path}: no data")
    for r in data:
        if len(r) != len(header):
            raise CheckError(f"{path}: a row has {len(r)} values, the header {len(header)}")
    return {h: [float(r[i]) for r in data] for i, h in enumerate(header)}


def column(cols, name, path):
    if name not in cols:
        raise CheckError(f"{path}: no column {name} (columns: {', '.join(cols)})")
    return cols[name]


def summary_extrema(cols):
    """{field: (min, max)} over every row of a summary's min_/max_ columns.
    A NaN anywhere stays NaN (DiagSummary writes NaN where a field is not
    finite), so that the bounds check fails on it."""
    ext = {}
    for k, v in cols.items():
        m = re.fullmatch(r"(min|max)_(.+)", k)
        if not m:
            continue
        lo, hi = ext.get(m.group(2), (math.inf, -math.inf))
        if m.group(1) == "min":
            lo = math.nan if any(math.isnan(x) for x in v) or math.isnan(lo) else min(lo, min(v))
        else:
            hi = math.nan if any(math.isnan(x) for x in v) or math.isnan(hi) else max(hi, max(v))
        ext[m.group(2)] = (lo, hi)
    return ext


# -------------------------------------------------------------- conservation
# PeleLMeX's open-domain budgets: quantity -> (file, total, rate, net
# boundary flux, balance).
TEMPORALS = {
    "mass": ("tempMass", "massNew", "dmdt", "netMassFlux", "balance"),
    "rhoh": ("tempEnergy", "rhoHNew", "drhoHdt", "netRhoHFlux", "balance"),
}


def check_constant(name, values, rtol):
    """A total that must not change: every value within rtol of the first."""
    v0 = values[0]
    if not all(math.isfinite(v) for v in values):
        print(f"  {name}: not finite FAILED")
        return False
    worst = max(abs(v - v0) for v in values)
    rel = worst / abs(v0) if v0 else worst
    ok = rel <= rtol
    print(f"  {name}: initial {v0:.17g}, largest change {worst:.3g} "
          f"(relative {rel:.3g}, rtol {rtol:g}) {'ok' if ok else 'FAILED'}")
    return ok


def check_balance(name, time, total, rate, flux, balance, rtol, atol, source=None):
    """An open-domain budget: |d(total)/dt - net flux - source| (PeleLMeX's
    balance column), after the first step. The rate is a difference of two
    totals over the step, (new - old) / dt, so its round-off is relative to
    |total| / dt, which is usually far larger than the rate itself: the
    imbalance is measured against the largest of that and the budget's terms.
    At rtol 1e-13, a few hundred ulps of the total."""
    ok = True
    worst = 0.0
    source = source or [0.0] * len(rate)
    for i in range(1, len(rate)):
        dt = time[i] - time[i - 1]
        if dt <= 0:
            raise CheckError(f"{name}: time does not increase at row {i}")
        scale = max(abs(rate[i]), abs(flux[i]), abs(source[i]),
                    max(abs(total[i]), abs(total[i - 1])) / dt)
        b = balance[i]
        worst = max(worst, b / scale if scale else b)
        if not b <= rtol * scale + atol:  # NaN fails too
            ok = False
    print(f"  {name}: largest |rate - flux - source| relative to max(terms, |total|/dt) "
          f"{worst:.3g} (rtol {rtol:g}, atol {atol:g}) {'ok' if ok else 'FAILED'}")
    return ok


def conservation_closed(opts):
    """Closed domain: the volume integral of each conserved field (density,
    PeleC's rho_E, ...) constant, from the summary's int_<field> columns."""
    cols = read_csv_log(opts.summary)
    if len(cols["iter"]) < 2:
        raise CheckError(f"{opts.summary}: fewer than two steps")
    print(f"conservation ({opts.summary}, closed domain):")
    ok = True
    for q in opts.quantities:
        ok &= check_constant(q, column(cols, "int_" + q, opts.summary), opts.rtol)
    return ok


def conservation_open(opts):
    """Open domain: PeleLMeX's budgets (rate of change against boundary
    fluxes, which DiagSummary does not compute)."""
    print(f"conservation ({opts.temporals}, open domain):")
    ok = True
    for q in opts.quantities:
        if q == "species":  # each species: its reactions are a source
            path = os.path.join(opts.temporals, "tempSpecies")
            cols = read_csv_log(path)
            names = [k[len("rhoYnew_"):] for k in cols if k.startswith("rhoYnew_")]
            if not names:
                raise CheckError(f"{path}: no rhoYnew_<species> columns")
            if len(cols["time"]) < 2:
                raise CheckError(f"{path}: fewer than two steps")
            for n in names:
                ok &= check_balance(n, cols["time"], cols["rhoYnew_" + n], cols["drhoYdt_" + n],
                                    cols["netFlux_" + n], cols["balance_" + n], opts.rtol,
                                    opts.atol, cols["rxnCons_" + n])
            continue
        if q not in TEMPORALS:
            raise CheckError(f"unknown open-domain quantity {q} (known: {', '.join(TEMPORALS)}, species)")
        fname, total, rate, flux, balance = TEMPORALS[q]
        path = os.path.join(opts.temporals, fname)
        cols = read_csv_log(path)
        if len(cols[total]) < 2:
            raise CheckError(f"{path}: fewer than two steps")
        ok &= check_balance(q, cols["time"], cols[total], cols[rate], cols[flux],
                            cols[balance], opts.rtol, opts.atol)
    return ok


def cmd_conservation(opts):
    if opts.rtol is None:
        opts.rtol = 1e-13 if opts.domain == "closed" else 1e-12
    if opts.domain == "closed":
        if not opts.summary:
            raise CheckError("a closed domain is checked from a summary (--summary)")
        return conservation_closed(opts)
    if not opts.temporals:
        raise CheckError("an open domain needs boundary fluxes, which only PeleLMeX's "
                         "temporals record (--temporals)")
    return conservation_open(opts)


# -------------------------------------------------------------------- bounds
def parse_bound(spec):
    """NAME=LO:HI, either side empty: (NAME, LO or None, HI or None)."""
    try:
        name, rng = spec.split("=", 1)
        lo, hi = rng.split(":", 1)
        return name, float(lo) if lo else None, float(hi) if hi else None
    except ValueError:
        raise CheckError(f"bound {spec!r} is not NAME=LO:HI") from None


def cmd_bounds(opts):
    """Every field in the summary's extrema finite, at every step; and the
    physical bounds: temperature and density positive, mass fractions in
    [0, 1] within a tolerance."""
    ext = summary_extrema(read_csv_log(opts.summary))
    if not ext:
        raise CheckError(f"{opts.summary}: no min_/max_ columns")
    tol = opts.y_tol
    rules = [  # (field pattern, lower, upper); None: no bound
        (r"temp|Temp|T", 0.0, None),
        (r"density|rho", 0.0, None),
        (r"Y\(.+\)", -tol, 1.0 + tol),
    ]
    for spec in opts.bound or []:
        name, lo, hi = parse_bound(spec)
        rules.insert(0, (re.escape(name), lo, hi))
    ok = True
    print(f"bounds ({opts.summary}):")
    for var, (lo, hi) in sorted(ext.items()):
        problems = []
        if not (math.isfinite(lo) and math.isfinite(hi)):
            problems.append("not finite")
        else:
            for pat, rlo, rhi in rules:
                if re.fullmatch(pat, var):
                    if rlo is not None and lo < rlo:
                        problems.append(f"min {lo:.6g} < {rlo:g}")
                    if rhi is not None and hi > rhi:
                        problems.append(f"max {hi:.6g} > {rhi:g}")
                    break
        if problems:
            ok = False
            print(f"  {var}: {', '.join(problems)} FAILED")
    print(f"  {len(ext)} fields " + ("ok" if ok else "FAILED"))
    return ok


# --------------------------------------------------------------------- value
def read_values(path):
    """A case's values file: one summary column per line,

        <column>  <min>  <max>  [last|all]

    '-' for no bound on that side; last (the default) checks the last step,
    all every step. '#' starts a comment. [(column, lo, hi, rows)]."""
    entries = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            w = line.split("#", 1)[0].split()
            if not w:
                continue
            if len(w) not in (3, 4) or (len(w) == 4 and w[3] not in ("last", "all")):
                raise CheckError(f"{path}:{n}: expected <column> <min> <max> [last|all]")
            try:
                lo = None if w[1] == "-" else float(w[1])
                hi = None if w[2] == "-" else float(w[2])
            except ValueError:
                raise CheckError(f"{path}:{n}: bounds must be numbers or '-'") from None
            entries.append((w[0], lo, hi, w[3] if len(w) == 4 else "last"))
    if not entries:
        raise CheckError(f"{path}: no values")
    return entries


def cmd_value(opts):
    """Summary columns within a case's bounds: an MMS error below a
    tolerance, an integral (a flame's consumption speed, a burnt-gas
    temperature) inside a reference band."""
    cols = read_csv_log(opts.summary)
    entries = read_values(opts.values) if opts.values else []
    for spec in opts.bound or []:
        name, lo, hi = parse_bound(spec)
        entries.append((name, lo, hi, "last"))
    if not entries:
        raise CheckError("no values to check (--values or --bound)")
    print(f"value ({opts.summary}):")
    ok = True
    for name, lo, hi, rows in entries:
        v = column(cols, name, opts.summary)
        checked = v if rows == "all" else v[-1:]
        bad = [x for x in checked if not math.isfinite(x)
               or (lo is not None and x < lo) or (hi is not None and x > hi)]
        good = not bad
        ok &= good
        shown = f"{checked[0]:.10g}" if rows == "last" else f"{min(checked):.10g} .. {max(checked):.10g}"
        rng = f"[{'-inf' if lo is None else f'{lo:g}'}, {'inf' if hi is None else f'{hi:g}'}]"
        print(f"  {name} ({rows}): {shown} in {rng} {'ok' if good else 'FAILED'}")
    return ok


# --------------------------------------------------------------------- order
def errors_from_summaries(root, fields, norm, resolutions=None, filename=SUMMARY_FILE):
    """One run per resolution, <root>/<n>/<filename>, n the cells per
    direction: the <norm>_<field> columns at the last step, e.g. the L2 norm
    of PeleC's MMS error fields (rhommserror, ...). Only the resolutions
    given, if any: a directory left by an earlier run is not read."""
    if resolutions:
        dirs = sorted((n, os.path.join(root, str(n))) for n in resolutions)
    else:
        dirs = sorted((int(d), os.path.join(root, d)) for d in os.listdir(root)
                      if re.fullmatch(r"[0-9]+", d) and os.path.isdir(os.path.join(root, d)))
    if len(dirs) < 2:
        raise CheckError(f"{root}: fewer than two resolution directories")
    errors = {}
    for n, d in dirs:
        path = os.path.join(d, filename)
        cols = read_csv_log(path)
        errors[n] = {f: column(cols, f"{norm}_{f}", path)[-1] for f in fields}
    return errors


def fcompare_table(fcompare, a, b, *args):
    """fcompare's differences between plot files a and b: {variable:
    (absolute, relative)}, the largest over the levels."""
    out = subprocess.run([fcompare, *args, a, b], capture_output=True, text=True)
    text = out.stdout + out.stderr
    if "ERROR" in text:
        raise CheckError(f"{fcompare} {a} {b}: " + next(l.strip() for l in text.splitlines() if "ERROR" in l))
    table = {}
    nan = float("nan")
    for line in out.stdout.splitlines():
        w = line.split()
        # "<name>  < NaN present in B >", "< variable not present in both files >":
        # no numbers for that variable, which fails every comparison.
        if len(w) > 1 and w[1] == "<" and ("NaN present" in line or "not present" in line):
            table[w[0]] = (nan, nan)
            continue
        if len(w) != 3 or line.lstrip().startswith("level"):
            continue
        try:
            e = (float(w[1]), float(w[2]))
        except ValueError:
            continue
        old = table.get(w[0], (0.0, 0.0))
        if any(math.isnan(x) for x in old):
            continue
        table[w[0]] = (max(old[0], e[0]), max(old[1], e[1]))
    if not table:
        raise CheckError(f"no differences in the output of {fcompare} {a} {b}")
    return table


def errors_from_fcompare(fcompare, pattern, resolutions, norm):
    """A problem that returns to its initial state (e.g. a vortex convected
    through a periodic domain), which has no error field to summarise: the
    error is fcompare's difference between the first and last plot files
    whose name starts with pattern, {n} replaced by the resolution."""
    fnorm = {"L1": "1", "L2": "2", "Linf": "0"}[norm]
    errors = {}
    for n in resolutions:
        plts = sorted(p for p in glob.glob(pattern.format(n=n) + "*")
                      if os.path.isdir(p) and ".old." not in os.path.basename(p))
        if len(plts) < 2:
            raise CheckError(f"fewer than two plot files {pattern.format(n=n)}*")
        errors[n] = {k: v[0] for k, v in fcompare_table(fcompare, plts[0], plts[-1], "-n", fnorm).items()}
    return errors


def errors_from_csv(path):
    """A CSV with a resolution column (cells per direction) and one column
    per variable."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {int(float(r["resolution"])): {k: float(v) for k, v in r.items() if k != "resolution"}
            for r in rows}


def cmd_order(opts):
    if opts.summary_root:
        if not opts.vars:
            raise CheckError("--summary-root needs --vars: the error fields")
        errors = errors_from_summaries(opts.summary_root, opts.vars, opts.norm, opts.resolutions)
    elif opts.fcompare:
        errors = errors_from_fcompare(opts.fcompare, opts.plotfiles, opts.resolutions, opts.norm)
    else:
        errors = errors_from_csv(opts.errors)
    res = sorted(errors)
    if len(res) < 2:
        raise CheckError("fewer than two resolutions")
    names = opts.vars or sorted(set.intersection(*(set(errors[n]) for n in res)))
    # Variables whose error is zero at every resolution (e.g. w in 2D) say nothing.
    names = [v for v in names if any(errors[n].get(v, 0.0) != 0.0 for n in res)]
    if not names:
        raise CheckError("no variables with a non-zero error")
    pairs = list(zip(res, res[1:]))
    checked = pairs[-1:] if opts.pairs == "finest" else pairs
    need = opts.expected - opts.tol
    print(f"order of accuracy ({opts.norm}, expected {opts.expected:g}, pass at {need:g} or more, "
          f"{'finest pair' if opts.pairs == 'finest' else 'every pair'}):")
    print("  " + "resolution".ljust(12) + "".join(v.rjust(14) for v in names))
    for n in res:
        print("  " + str(n).ljust(12) + "".join(f"{errors[n][v]:14.4e}" for v in names))
    ok = True
    for a, b in pairs:
        orders = []
        for v in names:
            ea, eb = errors[a][v], errors[b][v]
            p = math.log(ea / eb) / math.log(b / a) if ea > 0 and eb > 0 else float("nan")
            orders.append(p)
            if (a, b) in checked and not p >= need:  # NaN fails too
                ok = False
        mark = "" if (a, b) in checked else "  (not checked)"
        print("  " + f"{a}->{b}".ljust(12) + "".join(f"{p:14.3f}" for p in orders) + mark)
    print("  ok" if ok else "  FAILED")
    return ok


# ------------------------------------------------------------------- compare
def ignored(name, patterns):
    """name is one of patterns, or matches one with "(*)" (any species):
    I_R(*) matches I_R(H2)."""
    for p in patterns:
        if name == p or (p.endswith("(*)") and name.startswith(p[:-2]) and name.endswith(")")):
            return True
    return False


def cmd_compare(opts):
    """Two plot files of the same problem (a restart, another rank count)
    agree to rtol, variable by variable, except the ignored ones (e.g. a
    pressure whose constant depends on the solver's layout)."""
    table = fcompare_table(opts.fcompare, opts.a, opts.b, "-a")
    print(f"compare {opts.a} {opts.b} (rtol {opts.rtol:g}):")
    ok = True
    for var, (ab, rel) in table.items():
        if ignored(var, opts.ignore):
            print(f"  {var}: relative {rel:.3g} (ignored)")
            continue
        good = rel <= opts.rtol or ab <= opts.atol
        if not good or rel > 0:
            print(f"  {var}: absolute {ab:.3g}, relative {rel:.3g} {'ok' if good else 'FAILED'}")
        ok &= good
    missing = [p for p in opts.ignore if not any(ignored(v, [p]) for v in table)]
    if missing:
        raise CheckError(f"ignored variables not in the plot files: {', '.join(missing)}")
    if ok:
        print("  all agree")
    return ok


def cmd_compare_summary(opts):
    """Two summaries of the same problem (a restart, another rank count)
    agree at the last step of a, column by column: cheap, and when a plot
    file comparison fails it says which integral or extremum moved."""
    a, b = read_csv_log(opts.a), read_csv_log(opts.b)
    it = a["iter"][-1]
    if it not in b["iter"]:
        raise CheckError(f"{opts.b}: no step {it:g} (the last of {opts.a})")
    ia, ib = len(a["iter"]) - 1, b["iter"].index(it)
    print(f"compare-summary {opts.a} {opts.b} at step {it:g} (rtol {opts.rtol:g}):")

    def field(k):  # int_density -> density, min_Y(H2) -> Y(H2)
        return k.split("_", 1)[1] if "_" in k else k

    def scale(k, x, y):
        """An extremum is relative to the field's largest magnitude, as
        fcompare's errors are relative to the field's norm: a minimum near
        zero is not compared with itself."""
        s = max(abs(x), abs(y))
        if k.startswith(("min_", "max_")):
            for c in ("min_" + field(k), "max_" + field(k)):
                if c in a and c in b:
                    s = max(s, abs(a[c][ia]), abs(b[c][ib]))
        return s

    ok = True
    for k in a:
        if k in ("iter", "time") or ignored(k, opts.ignore) or ignored(field(k), opts.ignore):
            continue
        if k not in b:
            raise CheckError(f"{opts.b}: no column {k}")
        x, y = a[k][ia], b[k][ib]
        d = abs(x - y)
        rel = d / scale(k, x, y) if d else 0.0
        good = math.isfinite(x) and math.isfinite(y) and (rel <= opts.rtol or d <= opts.atol)
        if not good or d:
            print(f"  {k}: {x:.17g} and {y:.17g}, relative {rel:.3g} {'ok' if good else 'FAILED'}")
        ok &= good
    if ok:
        print("  all agree")
    return ok


# ---------------------------------------------------------------------- main
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("conservation", help="totals conserved or budgets closed")
    p.add_argument("--summary", help="closed domains: a DiagSummary CSV with int_<field> columns")
    p.add_argument("--temporals", help="open domains: PeleLMeX's temporals directory")
    p.add_argument("--domain", choices=("closed", "open"), default="closed",
                   help="closed: integrals constant; open: rate of change equals the net flux")
    p.add_argument("--quantities", nargs="+", default=["density"],
                   help="closed: the integrated fields (density, rho_E, ...); open: PeleLMeX "
                        "budgets (mass, rhoh, species: each species' budget with its reaction source)")
    p.add_argument("--rtol", type=float,
                   help="closed: relative change of an integral (default 1e-13); open: "
                        "|rate - flux - source| relative to the largest term (default 1e-12: "
                        "PeleLMeX's open budgets close to ~1e-16)")
    p.add_argument("--atol", type=float, default=0.0, help="open domains: absolute floor")
    p.set_defaults(func=cmd_conservation)

    p = sub.add_parser("bounds", help="finite and within physical bounds")
    p.add_argument("--summary", required=True, help="a DiagSummary CSV with min_/max_ columns")
    p.add_argument("--y-tol", type=float, default=1e-8, help="mass fractions in [-tol, 1+tol]")
    p.add_argument("--bound", action="append", help="FIELD=LO:HI, either side may be empty")
    p.set_defaults(func=cmd_bounds)

    p = sub.add_parser("value", help="summary columns within a case's bounds")
    p.add_argument("--summary", required=True, help="a DiagSummary CSV")
    p.add_argument("--values", help="the case's values file: <column> <min> <max> [last|all]")
    p.add_argument("--bound", action="append", help="COLUMN=LO:HI at the last step")
    p.set_defaults(func=cmd_value)

    p = sub.add_parser("order", help="observed order of accuracy")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--summary-root", help=f"a directory of <n>/{SUMMARY_FILE}, with --vars")
    src.add_argument("--fcompare", help="fcompare, for errors between first and last plot files")
    src.add_argument("--errors", help="a CSV: resolution and one column per variable")
    p.add_argument("--plotfiles", default="plt_{n}_", help="with --fcompare: plot file prefix")
    p.add_argument("--resolutions", type=int, nargs="+",
                   help="the resolutions (needed with --fcompare; with --summary-root, "
                        "default every <n> directory)")
    p.add_argument("--norm", choices=("L1", "L2", "Linf"), default="L2")
    p.add_argument("--vars", nargs="+", help="variables to check (default: all; "
                                             "with --summary-root, the error fields)")
    p.add_argument("--expected", type=float, default=2.0)
    p.add_argument("--tol", type=float, default=0.25)
    p.add_argument("--pairs", choices=("all", "finest"), default="all",
                   help="which consecutive resolution pairs must reach the order")
    p.set_defaults(func=cmd_order)

    p = sub.add_parser("compare", help="two plot files of the same problem agree")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--fcompare", required=True, help="AMReX's fcompare")
    p.add_argument("--rtol", type=float, default=0.0)
    p.add_argument("--atol", type=float, default=0.0)
    p.add_argument("--ignore", nargs="*", default=[],
                   help='variables not compared; "(*)" for every species, e.g. "I_R(*)"')
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("compare-summary", help="two summaries of the same problem agree")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--rtol", type=float, default=0.0)
    p.add_argument("--atol", type=float, default=0.0)
    p.add_argument("--ignore", nargs="*", default=[],
                   help="columns, or fields (every column of the field), not compared")
    p.set_defaults(func=cmd_compare_summary)

    opts = parser.parse_args(argv)
    if opts.command == "order" and opts.fcompare and not opts.resolutions:
        parser.error("--fcompare needs --resolutions")
    try:
        return 0 if opts.func(opts) else 1
    except (CheckError, OSError, KeyError, ValueError) as e:
        print(f"pele_checks {opts.command}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
