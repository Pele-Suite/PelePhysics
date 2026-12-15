"""Tests for the committed-mechanism check."""

import io
import subprocess

from ceptr.check_mechanisms import FIT_START, compare, last_digit_units, main
from ceptr.transport import write_fits
from ceptr.writer import FIT_TABLE


def test_identical():
    """Identical files have no differences."""
    assert compare("m.H", "a = 1.0;\n", "a = 1.0;\n") == []


def fit(*rows, name=FIT_TABLE):
    """Return a table as transport.py writes it: fitted (fit) or not (table).

    One value: on one line. Several rows: one per line, the last closing it.
    """
    if len(rows) == 1 and "," not in rows[0]:
        return f"  static constexpr amrex::Real {name}[1] = {{{rows[0]}}};\n"
    body = "".join(f"    {row}\n" for row in rows)
    return f"  static constexpr amrex::Real {name}[8] = {{\n{body}"


def test_last_digit_tolerated():
    """Up to two units in the last digit of a fitted transport coefficient pass."""
    old = fit("1.93525132E-06")
    assert compare("m.H", old, old.replace("132E", "133E")) == []
    assert compare("m.H", old, old.replace("132E", "134E")) == []
    assert compare("m.H", old, old.replace("132E", "135E")) != []
    assert compare("m.H", old, old.replace("132E", "134E"), max_units=1) != []


def test_last_digit_across_power_of_ten():
    """Literals on either side of a power of ten compare by value, not mantissa."""
    assert last_digit_units("9.99999999E-03", "1.00000000E-02") < 1
    old = fit("1.00000000E-02")
    assert compare("m.H", old, old.replace("1.00000000E-02", "9.99999999E-03")) == []
    assert compare("m.H", old, old.replace("1.00000000E-02", "9.99999970E-03")) != []


ROW = "-1.40437297E+01, 1.09843353E+00, -6.48262134E-02, 3.08089003E-03,"


def test_fit_tables_tolerated():
    """Each value of a several-line fit table within tolerance, in place."""
    old = fit(ROW, ROW[:-1] + "};")
    noisy = ROW.replace("297E+01", "298E+01").replace("003E-03", "002E-03")
    assert compare("m.H", old, fit(ROW, noisy[:-1] + "};")) == []
    # beyond tolerance, two values swapped, or the values laid out differently
    far = ROW.replace("297E+01", "300E+01")
    assert compare("m.H", old, fit(ROW, far[:-1] + "};")) != []
    swapped = "1.09843353E+00, -1.40437297E+01, -6.48262134E-02, 3.08089003E-03};"
    assert compare("m.H", old, fit(ROW, swapped)) != []
    assert compare("m.H", old, fit(ROW + " " + ROW[:-1] + "};", "x;")) != []


def test_only_fit_tables_tolerated():
    """Other %.8E values (EPS, SIG, ... tables, any literal) must match exactly.

    transport.py also writes EPS, SIG, DIP, POL and ZROT with %.8E, but these
    copy input values, so a last-digit change there is a real change.
    """
    old = fit(ROW, ROW[:-1] + "};", name="table")
    noisy = ROW.replace("297E+01", "298E+01")
    assert compare("m.H", old, fit(noisy, ROW[:-1] + "};", name="table")) != []
    assert compare("m.H", "x = 1.00000000E+00;\n", "x = 1.00000001E+00;\n") != []
    # the tolerance ends with the table, on its own line or not
    after = "x = 1.00000000E+00;\n"
    for table in (fit(ROW, ROW[:-1] + "};"), fit("1.00000000E+00")):
        assert compare("m.H", table + after, table + after.replace("00E", "01E")) != []


def test_zero_only_matches_zero():
    """An exact zero of a fitted coefficient (e.g. in COFTD) must stay zero."""
    old = fit("0.00000000E+00")
    assert compare("m.H", old, fit("1.50000000E-08")) != []
    assert compare("m.H", old, fit("-0.00000000E+00")) == []


def test_gas_constant_change_detected():
    """A ~3e-7 change of the gas constant is caught (lines from LiDryer).

    Only %.8E literals get the last-digit tolerance; full-precision literals,
    like those that carry R, must match exactly.
    """
    pairs = [
        ("  ruc = 1.98720425864083161116;\n", "  ruc = 1.98720358508604189041;\n"),
        ("  ru = 8.31446261815324e+07;\n", "  ru = 8.31445980000000e+07;\n"),
        (
            "  cpbl = result * 8.31446261815324e+07;\n",
            "  cpbl = result * 8.31445980000000e+07;\n",
        ),
    ]
    for old, new in pairs:
        assert compare("m.H", old, new) != []
    # and a 2e-7 relative change of a %.8E literal (20 units in the last digit)
    assert compare("m.H", fit("1.00000000E+00"), fit("1.00000020E+00")) != []


def test_value_change_detected():
    """A real change of a value is reported."""
    assert compare("m.H", "k = 3.17e-13;\n", "k = 3.18e-13;\n") != []


def test_reordering_detected():
    """Reordered operations are reported even if the numbers match."""
    old = "wdot[12] -= qdot;\nwdot[12] += 0.7 * qdot;\n"
    new = "wdot[12] += 0.7 * qdot;\nwdot[12] -= qdot;\n"
    assert compare("m.H", old, new) != []


def test_integer_change_detected():
    """Integer literals (array indices, species ids) must match exactly."""
    assert compare("m.H", "sc[12] * x;\n", "sc[13] * x;\n") != []
    assert (
        compare("m.H", "J[1000000] = x;\n", "J[1000001] = x;\n", max_units=1000) != []
    )


def test_line_count_change_reports_location():
    """Added or removed lines are reported with the first differing line."""
    old = "a;\nb;\nc;\n"
    new = "a;\nb;\nx;\nc;\n"
    (problem,) = compare("m.H", old, new)
    assert "3 lines committed, 4 regenerated" in problem
    assert "first difference at line 3" in problem
    assert "+ x;" in problem


def test_line_count_change_skips_tolerated_lines():
    """The reported location is the real change, not an earlier tolerated flip."""
    old = fit("1.00000000E+00") + "b;\n"
    new = fit("1.00000001E+00") + "b;\nc;\n"
    (problem,) = compare("m.H", old, new)
    assert "first difference at line 3" in problem
    assert "+ c;" in problem


def test_line_endings_and_final_newline_detected():
    """CRLF line endings and a missing final newline are reported."""
    assert compare("m.H", "a;\nb;\n", "a;\r\nb;\r\n") != []
    assert compare("m.H", "a;\nb;\n", "a;\nb;") != []


def test_report_shows_terminators():
    """A missing final newline or CRLF is visible in the report."""
    (problem,) = compare("m.H", "a;\nb;\n", "a;\nb;")
    assert "- b;" in problem and "+ 'b;'" in problem
    (problem,) = compare("m.H", "a;\n", "a;\r\n")
    assert "+ 'a;\\r\\n'" in problem


def test_qssa_yaml_header_ignored():
    """Cantera's volatile qssa.yaml header lines are ignored."""
    old = "cantera-version: 3.1.0\ngit-commit: '6e00275'\ndate: Fri Jul 18\nx: 1\n"
    new = "cantera-version: 3.2.0\ngit-commit: 4a8358e\ndate: Wed Nov 11\nx: 1\n"
    assert compare("qssa.yaml", old, new) == []
    assert compare("qssa.yaml", old, new.replace("x: 1", "x: 2")) != []


def test_qssa_yaml_line_numbers():
    """Reported line numbers count the ignored header lines."""
    old = "cantera-version: 3.1.0\ngit-commit: x\ndate: d\nx: 1\ny: 2\n"
    new = "cantera-version: 3.2.0\ngit-commit: y\ndate: e\nx: 1\ny: 3\n"
    (problem,) = compare("qssa.yaml", old, new)
    assert problem.startswith("qssa.yaml:5:")


def git(repo, *args):
    """Run git in a test repository, independent of the user's git configuration."""
    config = [
        "-c", "user.name=t", "-c", "user.email=t@t",
        "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
    ]  # fmt: skip
    subprocess.run(["git", *config, *args], cwd=repo, check=True, capture_output=True)


def make_repo(tmp_path):
    """Create a repository with two committed mechanism files."""
    repo = tmp_path / "repo"
    (repo / "Mechanisms" / "m").mkdir(parents=True)
    (repo / "Mechanisms" / "m" / "mechanism.H").write_text(fit("1.93525132E-06"))
    (repo / "Mechanisms" / "m" / "mechanism.cpp").write_text("int x = 1;\n")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "init")
    return repo


def test_main_results(tmp_path, monkeypatch, capsys):
    """main() passes on tolerated changes and fails on every other kind of change."""
    repo = make_repo(tmp_path)
    monkeypatch.chdir(repo)
    mech = repo / "Mechanisms" / "m"
    assert main([]) == 0

    # tolerated: a last-digit flip, and --restore-tolerated puts the committed file back
    (mech / "mechanism.H").write_text(fit("1.93525133E-06"))
    assert main([]) == 0
    assert main(["--restore-tolerated"]) == 0
    assert (mech / "mechanism.H").read_text() == fit("1.93525132E-06")

    # deleted file
    (mech / "mechanism.cpp").unlink()
    assert main([]) == 1
    assert "mechanism.cpp: deleted" in capsys.readouterr().out
    git(repo, "checkout", "--", ".")

    # untracked file, with a space in its name, and the same file after `git add -N`
    (mech / "new file.H").write_text("x\n")
    assert main([]) == 1
    assert "Mechanisms/m/new file.H: new file" in capsys.readouterr().out
    git(repo, "add", "-N", "Mechanisms/m/new file.H")
    assert main([]) == 1
    assert "Mechanisms/m/new file.H: new file" in capsys.readouterr().out
    git(repo, "rm", "-q", "--cached", "Mechanisms/m/new file.H")
    (mech / "new file.H").unlink()

    # untracked file that a .gitignore pattern matches
    (repo / ".gitignore").write_text("out*\n")
    (mech / "outputs.H").write_text("x\n")
    assert main([]) == 1
    assert "Mechanisms/m/outputs.H: new file" in capsys.readouterr().out
    (mech / "outputs.H").unlink()
    (repo / ".gitignore").unlink()

    # mode-only change
    (mech / "mechanism.cpp").chmod(0o755)
    assert main([]) == 1
    assert "mode changed from 100644 to 100755" in capsys.readouterr().out


def test_main_error(tmp_path, monkeypatch, capsys):
    """An error in the check exits with 2, not with the status of a difference."""
    repo = make_repo(tmp_path)
    monkeypatch.chdir(repo)
    (repo / "Mechanisms" / "m" / "mechanism.cpp").write_bytes(b"\xff\n")
    assert main([]) == 2
    assert "nothing was compared" in capsys.readouterr().out


def test_write_fits_marks_the_tolerated_tables():
    """write_fits writes the marker the tolerance keys on, and -0 as 0."""
    out = io.StringIO()
    write_fits(out, "egtransetCOFTD", "COFTD", [[-0.0, 1.5e-08]])
    text = out.getvalue()
    assert FIT_START in text
    assert "-0.00000000E+00" not in text
    assert "1.50000000E-08, 0.00000000E+00" in text
