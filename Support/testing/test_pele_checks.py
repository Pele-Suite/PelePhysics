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


# ------------------------------------------------------------------ readers
def test_whitespace_table_restarts_on_repeated_header(tmp_path):
    f = write(tmp_path / "datlog",
              "time mass\n0 1\n1 1\ntime mass\n0 2\n1 2\n")
    assert pc.read_whitespace_table(f) == {"time": [0.0, 1.0], "mass": [2.0, 2.0]}


# -------------------------------------------------------------- conservation
def temporals(tmp_path, rows, header="iter,time,massNew,dmdt,netMassFlux,balance"):
    d = tmp_path / "temporals"
    write(d / "tempMass", header + "\n" + "\n".join(",".join(map(repr, r)) for r in rows) + "\n")
    return str(d)


def test_closed_datlog(tmp_path):
    f = write(tmp_path / "datlog", "time mass rho_E\n0 1.0 5.0\n1 1.0000000000000002 5.0\n")
    assert pc.main(["conservation", "--datlog", f, "--quantities", "mass", "rho_E"]) == 0
    f = write(tmp_path / "bad", "time mass\n0 1.0\n1 1.000001\n")
    assert pc.main(["conservation", "--datlog", f, "--quantities", "mass"]) == 1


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


def test_species_need_open_domain(tmp_path):
    d = tmp_path / "temporals"
    write(d / "tempSpecies", "iter,time,rhoYnew_A,drhoYdt_A,netFlux_A,rxnCons_A,balance_A\n"
                             "0,0,1,0,0,0,0\n1,1,1,1,0.5,0.5,0\n")
    assert pc.main(["conservation", "--temporals", str(d), "--quantities", "species"]) == 2
    assert pc.main(["conservation", "--temporals", str(d), "--domain", "open",
                    "--quantities", "species"]) == 0


# --------------------------------------------------------------------- order
def errors_csv(tmp_path, p):
    rows = ["resolution,u,zero"] + [f"{n},{n ** -p!r},0" for n in (16, 32, 64)]
    return write(tmp_path / "e.csv", "\n".join(rows) + "\n")


def test_order(tmp_path):
    assert pc.main(["order", "--errors", errors_csv(tmp_path, 2.0)]) == 0
    assert pc.main(["order", "--errors", errors_csv(tmp_path, 1.0)]) == 1
    assert pc.main(["order", "--errors", errors_csv(tmp_path, 1.0), "--expected", "1"]) == 0


def test_order_from_mmslog(tmp_path):
    for n in (8, 16):
        write(tmp_path / str(n) / "mmslog",
              f"time rho_mms_err u_mms_err\n0 0 0\n1 {n ** -2!r} {n ** -2!r}\n")
    assert pc.main(["order", "--mmslog-root", str(tmp_path)]) == 0


# ------------------------------------------------------------------- compare
@pytest.fixture
def fake_fcompare(tmp_path):
    out = ("            variable name            absolute error            relative error\n"
           "                                        (||A - B||)         (||A - B||/||A||)\n"
           " level = 0\n"
           " density                               1e-15                    1e-15\n"
           " avg_pressure                          6.0                      1e-3\n")
    f = tmp_path / "fcompare"
    f.write_text("#!/bin/sh\ncat <<'EOF'\n" + out + "EOF\n")
    f.chmod(0o755)
    return str(f)


def test_compare(fake_fcompare):
    args = ["compare", "a", "b", "--fcompare", fake_fcompare, "--rtol", "1e-10"]
    assert pc.main(args) == 1
    assert pc.main(args + ["--ignore", "avg_pressure"]) == 0
    assert pc.main(args + ["--ignore", "nope"]) == 2  # a misspelt variable is an error


# -------------------------------------------------------------------- bounds
def test_bounds_from_temporals(tmp_path):
    d = tmp_path / "temporals"
    write(d / "tempExtremas", "iter,time,min_density,max_density,min_temp,max_temp,"
                              "min_rho.Y(O2),max_rho.Y(O2)\n0,0,1,1.2,300,2000,0,0.28\n")
    assert pc.main(["bounds", "--temporals", str(d)]) == 0
    write(d / "tempExtremas", "iter,time,min_density,max_density,min_temp,max_temp\n"
                              "0,0,1,1.2,-1,2000\n")
    assert pc.main(["bounds", "--temporals", str(d)]) == 1
    write(d / "tempExtremas", "iter,time,min_density,max_density\n0,0,1,nan\n")
    assert pc.main(["bounds", "--temporals", str(d)]) == 1
