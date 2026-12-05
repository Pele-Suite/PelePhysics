#!/usr/bin/env python3
"""Checks on the output of a Pele run, shared by PeleC, PeleLMeX and PelePhysics.

  pele_checks.py conservation ...   totals conserved (closed domains) or
                                    budgets closed (open domains)
  pele_checks.py order ...          observed order of accuracy over resolutions
  pele_checks.py bounds ...         no NaN or Inf, quantities within bounds

Each prints what it measured and exits non-zero when a check fails, so a
ctest command can chain it after the run (PeleTesting.cmake). Only the
Python standard library: test environments need nothing installed.
"""

import argparse
import csv
import glob
import math
import os
import re
import subprocess
import sys


class CheckError(Exception):
    """A failed check, or output that cannot be checked."""


# ------------------------------------------------------------------ readers
def read_whitespace_table(path):
    """A table with a header line, columns separated by whitespace (PeleC's
    amr.data_log files, datlog and mmslog): {column: [values]}."""
    with open(path) as f:
        lines = [l.split() for l in f if l.strip()]
    if len(lines) < 2:
        raise CheckError(f"{path}: no data")
    header = lines[0]
    cols = {h: [] for h in header}
    for row in lines[1:]:
        if row == header:  # appended by a rerun in the same directory: restart
            cols = {h: [] for h in header}
            continue
        if len(row) != len(header):
            raise CheckError(f"{path}: a row has {len(row)} values, the header {len(header)}")
        for h, v in zip(header, row):
            cols[h].append(float(v))
    return cols


def read_temporals(path):
    """A PeleLMeX temporals CSV file. The file is appended to, so a rerun or
    restart in the same directory adds another header: keep the last run."""
    with open(path) as f:
        lines = f.read().splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith("iter,")]
    if not starts:
        raise CheckError(f"{path}: no header line")
    rows = list(csv.reader(lines[starts[-1]:]))
    header, data = rows[0], [r for r in rows[1:] if r]
    if not data:
        raise CheckError(f"{path}: no data")
    return {h: [float(r[i]) for r in data] for i, h in enumerate(header)}


# -------------------------------------------------------------- conservation
# What each source calls its totals and budget terms.
TEMPORALS = {  # quantity -> (file, total, rate, net boundary flux, balance)
    "mass": ("tempMass", "massNew", "dmdt", "netMassFlux", "balance"),
    "rhoh": ("tempEnergy", "rhoHNew", "drhoHdt", "netRhoHFlux", "balance"),
}


def check_constant(name, values, rtol):
    """A total that must not change: every value within rtol of the first."""
    v0 = values[0]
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
        if b > rtol * scale + atol:
            ok = False
    print(f"  {name}: largest |rate - flux - source| relative to max(terms, |total|/dt) "
          f"{worst:.3g} (rtol {rtol:g}, atol {atol:g}) {'ok' if ok else 'FAILED'}")
    return ok


def cmd_conservation(opts):
    ok = True
    if opts.datlog:
        if opts.domain == "open":
            raise CheckError("an open domain needs boundary fluxes, which datlog does not record")
        cols = read_whitespace_table(opts.datlog)
        print(f"conservation ({opts.datlog}, closed domain):")
        for q in opts.quantities:
            if q not in cols:
                raise CheckError(f"{opts.datlog}: no column {q} (columns: {', '.join(cols)})")
            ok &= check_constant(q, cols[q], opts.rtol)
    else:
        print(f"conservation ({opts.temporals}, {opts.domain} domain):")
        for q in opts.quantities:
            if q == "species":  # each species: its reactions are a source
                cols = read_temporals(os.path.join(opts.temporals, "tempSpecies"))
                names = [k[len("rhoYnew_"):] for k in cols if k.startswith("rhoYnew_")]
                if opts.domain == "closed":
                    raise CheckError("species are not conserved (reactions); check them with --domain open")
                for n in names:
                    ok &= check_balance(n, cols["time"], cols["rhoYnew_" + n], cols["drhoYdt_" + n], cols["netFlux_" + n],
                                        cols["balance_" + n], opts.rtol, opts.atol,
                                        cols["rxnCons_" + n])
                continue
            if q not in TEMPORALS:
                raise CheckError(f"unknown quantity {q} for temporals (known: {', '.join(TEMPORALS)})")
            fname, total, rate, flux, balance = TEMPORALS[q]
            cols = read_temporals(os.path.join(opts.temporals, fname))
            if len(cols[total]) < 2:
                raise CheckError(f"{fname}: fewer than two steps")
            if opts.domain == "closed":
                ok &= check_constant(q, cols[total], opts.rtol)
            else:
                ok &= check_balance(q, cols["time"], cols[total], cols[rate], cols[flux],
                                    cols[balance], opts.rtol, opts.atol)
    return ok


# --------------------------------------------------------------------- order
def errors_from_mmslog(root):
    """PeleC's convergence tests: <root>/<n>/mmslog, n the cells per
    direction; the error columns (*_mms_err) at the last time."""
    dirs = sorted((int(d), os.path.join(root, d)) for d in os.listdir(root)
                  if re.fullmatch(r"[0-9]+", d) and os.path.isdir(os.path.join(root, d)))
    if len(dirs) < 2:
        raise CheckError(f"{root}: fewer than two resolution directories")
    errors = {}
    for n, d in dirs:
        cols = read_whitespace_table(os.path.join(d, "mmslog"))
        errors[n] = {k[:-len("_mms_err")]: v[-1] for k, v in cols.items() if k.endswith("_mms_err")}
    return errors


def fcompare_table(fcompare, a, b, *args):
    """fcompare's differences between plot files a and b: {variable:
    (absolute, relative)}, the largest over the levels."""
    out = subprocess.run([fcompare, *args, a, b], capture_output=True, text=True)
    text = out.stdout + out.stderr
    if "ERROR" in text:
        raise CheckError(f"{fcompare} {a} {b}: " + next(l.strip() for l in text.splitlines() if "ERROR" in l))
    table = {}
    for line in out.stdout.splitlines():
        w = line.split()
        if len(w) != 3 or line.lstrip().startswith("level"):
            continue
        try:
            e = (float(w[1]), float(w[2]))
        except ValueError:
            continue
        old = table.get(w[0], (0.0, 0.0))
        table[w[0]] = (max(old[0], e[0]), max(old[1], e[1]))
    if not table:
        raise CheckError(f"no differences in the output of {fcompare} {a} {b}")
    return table


def errors_from_fcompare(fcompare, pattern, resolutions, norm):
    """A problem that returns to its initial state (e.g. a vortex convected
    through a periodic domain): the error is fcompare's difference between
    the first and last plot files whose name starts with pattern, {n}
    replaced by the resolution."""
    errors = {}
    for n in resolutions:
        plts = sorted(p for p in glob.glob(pattern.format(n=n) + "*") if os.path.isdir(p))
        if len(plts) < 2:
            raise CheckError(f"fewer than two plot files {pattern.format(n=n)}*")
        errors[n] = {k: v[0] for k, v in fcompare_table(fcompare, plts[0], plts[-1], "-n", str(norm)).items()}
    return errors


def errors_from_csv(path):
    """A CSV with a resolution column (cells per direction) and one column
    per variable."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {int(float(r["resolution"])): {k: float(v) for k, v in r.items() if k != "resolution"}
            for r in rows}


def cmd_order(opts):
    if opts.mmslog_root:
        errors = errors_from_mmslog(opts.mmslog_root)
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
    print(f"order of accuracy (expected {opts.expected:g}, pass at {need:g} or more, "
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
def cmd_compare(opts):
    """Two plot files of the same problem (a restart, another rank count)
    agree to rtol, variable by variable, except the ignored ones (e.g. a
    pressure whose constant depends on the solver's layout)."""
    table = fcompare_table(opts.fcompare, opts.a, opts.b, "-a")
    print(f"compare {opts.a} {opts.b} (rtol {opts.rtol:g}):")
    ok = True
    for var, (ab, rel) in table.items():
        if var in opts.ignore:
            print(f"  {var}: relative {rel:.3g} (ignored)")
            continue
        good = rel <= opts.rtol or ab <= opts.atol
        if not good or rel > 0:
            print(f"  {var}: absolute {ab:.3g}, relative {rel:.3g} {'ok' if good else 'FAILED'}")
        ok &= good
    missing = [v for v in opts.ignore if v not in table]
    if missing:
        raise CheckError(f"ignored variables not in the plot files: {', '.join(missing)}")
    if ok:
        print("  all agree")
    return ok


# -------------------------------------------------------------------- bounds
def extrema_from_temporals(path):
    """PeleLMeX's tempExtremas (peleLM.do_extremas): min_<var> and max_<var>
    columns per step: {var: (min, max)} over every step."""
    cols = read_temporals(os.path.join(path, "tempExtremas"))
    ext = {}
    for k, v in cols.items():
        m = re.fullmatch(r"(min|max)_(.+)", k)
        if m:
            lo, hi = ext.get(m.group(2), (math.inf, -math.inf))
            if m.group(1) == "min":
                lo = min(lo, min(v))
            else:
                hi = max(hi, max(v))
            ext[m.group(2)] = (lo, hi)
    return ext


def extrema_from_plotfile(fextrema, plotfile):
    """AMReX's fextrema: {var: (min, max)} of a plot file."""
    out = subprocess.run([fextrema, plotfile], capture_output=True, text=True)
    if out.returncode:
        raise CheckError(f"{fextrema} {plotfile} failed: {out.stderr.strip()}")
    ext = {}
    for line in out.stdout.splitlines():
        w = line.split()
        if len(w) == 3:
            try:
                ext[w[0]] = (float(w[1]), float(w[2]))
            except ValueError:
                pass
    if not ext:
        raise CheckError(f"no extrema in the output of {fextrema} {plotfile}")
    return ext


def cmd_bounds(opts):
    ext = extrema_from_temporals(opts.temporals) if opts.temporals \
        else extrema_from_plotfile(opts.fextrema, opts.plotfile)
    # (variable pattern, lower, upper); None: no bound. Temperature and
    # density positive; mass fractions in [0, 1], and the partial densities
    # of the state (rho.Y(...) or rho_Y(...)) in [0, max density], each
    # within a tolerance.
    rho_max = ext.get("density", (None, 1.0))[1]
    tol = opts.y_tol
    rules = [
        (r"temp|Temp|T", 0.0, None),
        (r"density|rho", 0.0, None),
        (r"rho[._]Y\(.+\)", -tol * rho_max, (1.0 + tol) * rho_max),
        (r"Y\(.+\)", -tol, 1.0 + tol),
    ]
    for spec in opts.bound or []:  # NAME=LO:HI, either side empty
        name, rng = spec.split("=", 1)
        lo, hi = rng.split(":", 1)
        rules.insert(0, (re.escape(name), float(lo) if lo else None, float(hi) if hi else None))
    ok = True
    print(f"bounds ({opts.temporals or opts.plotfile}):")
    for var, (lo, hi) in sorted(ext.items()):
        problems = []
        if not (math.isfinite(lo) and math.isfinite(hi)):
            problems.append("not finite")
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
    print(f"  {len(ext)} variables " + ("ok" if ok else "FAILED"))
    return ok


# ---------------------------------------------------------------------- main
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("conservation", help="totals conserved or budgets closed")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--datlog", help="PeleC: an amr.data_log file of totals (datlog)")
    src.add_argument("--temporals", help="PeleLMeX: the temporals directory")
    p.add_argument("--domain", choices=("closed", "open"), default="closed",
                   help="closed: totals constant; open: rate of change equals the net flux")
    p.add_argument("--quantities", nargs="+", default=["mass"],
                   help="datlog columns (e.g. mass rho_E), or temporals quantities "
                        "(mass, rhoh, species: each species' budget with its reaction source)")
    p.add_argument("--rtol", type=float, default=1e-13,
                   help="closed: relative change of a total; open: |rate - flux - source| "
                        "relative to the largest term (PeleLMeX's open budgets close to ~1e-9)")
    p.add_argument("--atol", type=float, default=0.0, help="open domains: absolute floor")
    p.set_defaults(func=cmd_conservation)

    p = sub.add_parser("order", help="observed order of accuracy")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--mmslog-root", help="PeleC: a directory of <n>/mmslog")
    src.add_argument("--fcompare", help="fcompare, for errors between first and last plot files")
    src.add_argument("--errors", help="a CSV: resolution and one column per variable")
    p.add_argument("--plotfiles", default="plt_{n}_", help="with --fcompare: plot file prefix")
    p.add_argument("--resolutions", type=int, nargs="+", help="with --fcompare")
    p.add_argument("--norm", type=int, default=2, help="with --fcompare: 0 (max), 1 or 2")
    p.add_argument("--vars", nargs="+", help="variables to check (default: all)")
    p.add_argument("--expected", type=float, default=2.0)
    p.add_argument("--tol", type=float, default=0.25)
    p.add_argument("--pairs", choices=("all", "finest"), default="all",
                   help="which consecutive resolution pairs must reach the order")
    p.set_defaults(func=cmd_order)

    p = sub.add_parser("bounds", help="finite and within bounds")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--temporals", help="PeleLMeX: the temporals directory (tempExtremas)")
    src.add_argument("--plotfile", help="a plot file (needs --fextrema)")
    p.add_argument("--fextrema", help="AMReX's fextrema, with --plotfile")
    p.add_argument("--y-tol", type=float, default=1e-8,
                   help="mass fractions in [-tol, 1+tol] (partial densities scaled by the maximum density)")
    p.add_argument("--bound", action="append", help="NAME=LO:HI, either side may be empty")
    p.set_defaults(func=cmd_bounds)

    p = sub.add_parser("compare", help="two plot files of the same problem agree")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--fcompare", required=True, help="AMReX's fcompare")
    p.add_argument("--rtol", type=float, default=0.0)
    p.add_argument("--atol", type=float, default=0.0)
    p.add_argument("--ignore", nargs="*", default=[], help="variables not compared")
    p.set_defaults(func=cmd_compare)

    opts = parser.parse_args(argv)
    if opts.command == "order" and opts.fcompare and not opts.resolutions:
        parser.error("--fcompare needs --resolutions")
    if getattr(opts, "plotfile", None) and not opts.fextrema:
        parser.error("--plotfile needs --fextrema")
    try:
        return 0 if opts.func(opts) else 1
    except (CheckError, OSError, KeyError, ValueError) as e:
        print(f"pele_checks {opts.command}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
