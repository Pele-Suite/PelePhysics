"""Tests of pele_checks.py on synthetic outputs: python3 -m pytest Support/testing"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pele_checks as pc  # noqa: E402


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return str(path)


def summary(path, header, rows):
    """A DiagSummary CSV: iter,time,<header>, one line per row."""
    lines = ["iter,time," + ",".join(header)]
    lines += [",".join(repr(float(v)) for v in (i, 1e-3 * i, *r)) for i, r in enumerate(rows)]
    return write(path, "\n".join(lines) + "\n")


# ------------------------------------------------------------------ readers
def test_csv_log_keeps_the_last_run(tmp_path):
    f = write(tmp_path / "s.csv", "iter,time,int_density\n0,0,1\n1,1,1\n"
                                  "iter,time,int_density\n5,5,2\n6,6,2\n")
    assert pc.read_csv_log(f) == {"iter": [5.0, 6.0], "time": [5.0, 6.0], "int_density": [2.0, 2.0]}


def test_csv_log_rejects_ragged_rows(tmp_path):
    f = write(tmp_path / "s.csv", "iter,time,int_density\n0,0\n")
    with pytest.raises(pc.CheckError):
        pc.read_csv_log(f)


# -------------------------------------------------------------- conservation
def test_closed_from_summary(tmp_path):
    f = summary(tmp_path / "s.csv", ["int_density", "int_rho_E"],
                [(1.0, 5.0), (1.0000000000000002, 5.0)])
    assert pc.main(["conservation", "--summary", f, "--quantities", "density", "rho_E"]) == 0
    f = summary(tmp_path / "bad.csv", ["int_density"], [(1.0,), (1.000001,)])
    assert pc.main(["conservation", "--summary", f]) == 1
    f = summary(tmp_path / "nan.csv", ["int_density"], [(1.0,), (float("nan"),)])
    assert pc.main(["conservation", "--summary", f]) == 1


def test_closed_needs_its_column_and_a_summary(tmp_path):
    f = summary(tmp_path / "s.csv", ["int_density"], [(1.0,), (1.0,)])
    assert pc.main(["conservation", "--summary", f, "--quantities", "rho_E"]) == 2
    assert pc.main(["conservation", "--temporals", str(tmp_path)]) == 2


def temporals(tmp_path, rows, header="iter,time,massNew,dmdt,netMassFlux,balance"):
    d = tmp_path / "temporals"
    write(d / "tempMass", header + "\n" + "\n".join(",".join(map(repr, r)) for r in rows) + "\n")
    return str(d)


def test_open_balance_is_relative_to_total_over_dt(tmp_path):
    # mass 1e-4, dt 1e-8: round-off of (new - old) / dt is about 1e-12,
    # far above 1e-16 of the 1e-4 rate.
    rows = [(0, 0.0, 1e-4, 0.0, -1e-4, 1e-4),
            (1, 1e-8, 1e-4, -1e-4, -1e-4, 2e-12),
            (2, 2e-8, 1e-4, -1e-4, -1e-4, 1e-13)]
    assert pc.main(["conservation", "--temporals", temporals(tmp_path, rows),
                    "--domain", "open", "--quantities", "mass"]) == 0
    rows[2] = (2, 2e-8, 1e-4, -1e-4, -1e-4, 1e-9)  # 1e-13 of total/dt is 1e-9
    assert pc.main(["conservation", "--temporals", temporals(tmp_path, rows),
                    "--domain", "open", "--quantities", "mass", "--rtol", "1e-14"]) == 1


def test_open_species_and_open_needs_temporals(tmp_path):
    d = tmp_path / "temporals"
    write(d / "tempSpecies", "iter,time,rhoYnew_A,drhoYdt_A,netFlux_A,rxnCons_A,balance_A\n"
                             "0,0,1,0,0,0,0\n1,1,1,1,0.5,0.5,0\n")
    assert pc.main(["conservation", "--temporals", str(d), "--domain", "open",
                    "--quantities", "species"]) == 0
    f = summary(tmp_path / "s.csv", ["int_density"], [(1.0,), (1.0,)])
    assert pc.main(["conservation", "--summary", f, "--domain", "open"]) == 2


def test_open_species_needs_columns_and_steps(tmp_path):
    d = tmp_path / "temporals"
    args = ["conservation", "--temporals", str(d), "--domain", "open", "--quantities", "species"]
    write(d / "tempSpecies", "iter,time,rhoYnew_A,drhoYdt_A,netFlux_A,rxnCons_A,balance_A\n"
                             "0,0,1,0,0,0,0\n")
    assert pc.main(args) == 2  # one step: nothing to check
    write(d / "tempSpecies", "iter,time,other\n0,0,1\n1,1,1\n")
    assert pc.main(args) == 2  # no species columns


# -------------------------------------------------------------------- bounds
def test_bounds_from_summary(tmp_path):
    header = ["min_density", "max_density", "min_temp", "max_temp", "min_Y(O2)", "max_Y(O2)"]
    f = summary(tmp_path / "s.csv", header, [(1, 1.2, 300, 2000, 0, 0.233)] * 2)
    assert pc.main(["bounds", "--summary", f]) == 0
    f = summary(tmp_path / "neg.csv", header, [(1, 1.2, 300, 2000, 0, 0.233), (1, 1.2, -1, 2000, 0, 0.233)])
    assert pc.main(["bounds", "--summary", f]) == 1  # any step, not only the last
    f = summary(tmp_path / "y.csv", header, [(1, 1.2, 300, 2000, -1e-3, 0.233)])
    assert pc.main(["bounds", "--summary", f]) == 1
    f = summary(tmp_path / "nan.csv", header, [(1, 1.2, 300, 2000, 0, 0.233), (1, float("nan"), 300, 2000, 0, 0.2)])
    assert pc.main(["bounds", "--summary", f]) == 1
    f = summary(tmp_path / "Temp.csv", ["min_Temp", "max_Temp"], [(300, 2000)])  # PeleC's name
    assert pc.main(["bounds", "--summary", f, "--bound", "Temp=:1500"]) == 1


def test_bounds_needs_extrema(tmp_path):
    f = summary(tmp_path / "s.csv", ["int_density"], [(1.0,)])
    assert pc.main(["bounds", "--summary", f]) == 2


# --------------------------------------------------------------------- value
def test_value(tmp_path):
    f = summary(tmp_path / "s.csv", ["int_density", "L2_rhommserror"], [(1.0, 1e-3), (1.0, 1e-6)])
    v = write(tmp_path / "case.values", "# column  min  max\n"
                                        "L2_rhommserror  -  1e-5\n"
                                        "int_density  0.99  1.01  all\n")
    assert pc.main(["value", "--summary", f, "--values", v]) == 0
    v = write(tmp_path / "all.values", "L2_rhommserror - 1e-5 all\n")  # the first step's 1e-3
    assert pc.main(["value", "--summary", f, "--values", v]) == 1
    assert pc.main(["value", "--summary", f, "--bound", "int_density=1.5:"]) == 1
    assert pc.main(["value", "--summary", f, "--bound", "int_nope=0:"]) == 2
    v = write(tmp_path / "bad.values", "int_density 0\n")
    assert pc.main(["value", "--summary", f, "--values", v]) == 2


# --------------------------------------------------------------------- order
def errors_csv(tmp_path, p):
    rows = ["resolution,u,zero"] + [f"{n},{n ** -p!r},0" for n in (16, 32, 64)]
    return write(tmp_path / "e.csv", "\n".join(rows) + "\n")


def test_order(tmp_path):
    assert pc.main(["order", "--errors", errors_csv(tmp_path, 2.0)]) == 0
    assert pc.main(["order", "--errors", errors_csv(tmp_path, 1.0)]) == 1
    assert pc.main(["order", "--errors", errors_csv(tmp_path, 1.0), "--expected", "1"]) == 0


def test_order_from_summaries(tmp_path):
    for n in (8, 16, 32):
        e = n ** -2.0
        summary(tmp_path / str(n) / pc.SUMMARY_FILE,
                ["L1_rhommserror", "L2_rhommserror", "Linf_rhommserror"],
                [(1.0, 1.0, 1.0), (e, e, n ** -1.0)])  # the last step counts
    args = ["order", "--summary-root", str(tmp_path), "--vars", "rhommserror",
            "--resolutions", "8", "16", "32"]
    assert pc.main(args) == 0
    assert pc.main(args + ["--norm", "Linf"]) == 1
    assert pc.main(args[:3] + args[5:]) == 2  # needs --vars
    with pytest.raises(SystemExit):  # needs --resolutions: a usage error
        pc.main(args[:5])
    # A directory left by an earlier set of resolutions is not read.
    summary(tmp_path / "4" / pc.SUMMARY_FILE, ["L2_rhommserror"], [(1.0,), (0.02,)])  # 4->8: order 0.36
    assert pc.main(args) == 0


# ------------------------------------------------------------------- compare
def make_fcompare(tmp_path, lines):
    """A stand-in for fcompare that prints its table header, level 0 and lines."""
    out = ("            variable name            absolute error            relative error\n"
           "                                        (||A - B||)         (||A - B||/||A||)\n"
           " level = 0\n" + "".join(l + "\n" for l in lines))
    f = tmp_path / "fcompare"
    f.write_text("#!/bin/sh\ncat <<'EOF'\n" + out + "EOF\n")
    f.chmod(0o755)
    return str(f)


@pytest.fixture
def fake_fcompare(tmp_path):
    return make_fcompare(tmp_path, [" density                               1e-15                    1e-15",
                                    " avg_pressure                          6.0                      1e-3"])


def test_compare_fails_on_nan_or_missing(tmp_path):
    ok = " density                               1e-15                    1e-15"
    for bad in (" x_velocity  < NaN present in B > ",
                " x_velocity  < variable not present in both files > "):
        f = make_fcompare(tmp_path, [ok, bad])
        assert pc.main(["compare", "a", "b", "--fcompare", f, "--rtol", "1e-10"]) == 1


def test_compare(fake_fcompare):
    args = ["compare", "a", "b", "--fcompare", fake_fcompare, "--rtol", "1e-10"]
    assert pc.main(args) == 1
    assert pc.main(args + ["--ignore", "avg_pressure"]) == 0
    assert pc.main(args + ["--ignore", "nope"]) == 2  # a misspelt variable is an error


def test_compare_ignores_every_species(tmp_path):
    f = make_fcompare(tmp_path, [" I_R(H2)  1e-8  1e-8", " I_R(CH2*)  1e-8  1.4",
                                 " density  1e-15  1e-15"])
    args = ["compare", "a", "b", "--fcompare", f, "--rtol", "1e-10"]
    assert pc.main(args) == 1
    assert pc.main(args + ["--ignore", "I_R(*)"]) == 0
    assert pc.main(args + ["--ignore", "Y(*)"]) == 2  # matches nothing


def test_compare_summary(tmp_path):
    header = ["int_density", "max_temp"]
    a = summary(tmp_path / "a.csv", header, [(1.0, 300.0), (1.0, 301.0), (1.0, 302.0)])
    # A restarted run: its file has the restart's rows after a new header.
    b = write(tmp_path / "b.csv", "iter,time,int_density,max_temp\n0,0,1,300\n1,1,1,301\n"
                                  "iter,time,int_density,max_temp\n1,1,1,301\n2,2,1.0,302.0\n")
    assert pc.main(["compare-summary", a, b]) == 0
    c = summary(tmp_path / "c.csv", header, [(1.0, 300.0), (1.0, 301.0), (1.0, 302.0000001)])
    assert pc.main(["compare-summary", a, c]) == 1
    assert pc.main(["compare-summary", a, c, "--rtol", "1e-8"]) == 0
    d = summary(tmp_path / "d.csv", header, [(1.0, 300.0)])
    assert pc.main(["compare-summary", a, d]) == 2  # no step 2


def test_compare_summary_extrema_relative_to_the_field(tmp_path):
    # A minimum near zero differs by round-off: relative to the field's
    # largest magnitude (its max), as fcompare would see it, not to itself.
    header = ["min_Y(HO2)", "max_Y(HO2)", "int_avg_pressure"]
    a = summary(tmp_path / "a.csv", header, [(1e-22, 1e-4, 1.0)])
    b = summary(tmp_path / "b.csv", header, [(1.00001e-22, 1e-4, 2.0)])
    args = ["compare-summary", a, b, "--rtol", "1e-10"]
    assert pc.main(args) == 1  # int_avg_pressure
    assert pc.main(args + ["--ignore", "avg_pressure"]) == 0  # a field: all its columns
