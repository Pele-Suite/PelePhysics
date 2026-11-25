"""Tests for the committed-mechanism check."""

import subprocess

from ceptr.check_mechanisms import compare, last_digit_units, main


def test_identical():
    """Identical files have no differences."""
    assert compare("m.H", "a = 1.0;\n", "a = 1.0;\n") == []


def test_last_digit_tolerated():
    """A change of up to two units in the last digit of a %.8E literal is tolerated."""
    old = "  COFD[6263] = 1.93525132E-06;\n"
    assert compare("m.H", old, old.replace("132E", "133E")) == []
    assert compare("m.H", old, old.replace("132E", "134E")) == []
    assert compare("m.H", old, old.replace("132E", "135E")) != []
    assert compare("m.H", old, old.replace("132E", "134E"), max_units=1) != []


def test_last_digit_across_power_of_ten():
    """Literals on either side of a power of ten compare by value, not mantissa."""
    assert last_digit_units("9.99999999E-03", "1.00000000E-02") < 1
    assert compare("m.H", "x = 9.99999999E-03;\n", "x = 1.00000000E-02;\n") == []
    assert compare("m.H", "x = 9.99999970E-03;\n", "x = 1.00000000E-02;\n") != []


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
    assert (
        compare("m.H", "  COFD[0] = 1.00000000E+00;\n", "  COFD[0] = 1.00000020E+00;\n")
        != []
    )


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


def test_line_endings_and_final_newline_detected():
    """CRLF line endings and a missing final newline are reported."""
    assert compare("m.H", "a;\nb;\n", "a;\r\nb;\r\n") != []
    assert compare("m.H", "a;\nb;\n", "a;\nb;") != []


def test_qssa_yaml_header_ignored():
    """Cantera's volatile qssa.yaml header lines are ignored."""
    old = "cantera-version: 3.1.0\ngit-commit: '6e00275'\ndate: Fri Jul 18\nx: 1\n"
    new = "cantera-version: 3.2.0\ngit-commit: 4a8358e\ndate: Wed Nov 11\nx: 1\n"
    assert compare("qssa.yaml", old, new) == []
    assert compare("qssa.yaml", old, new.replace("x: 1", "x: 2")) != []


def git(repo, *args):
    """Run git in a test repository."""
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def make_repo(tmp_path):
    """Create a repository with two committed mechanism files."""
    repo = tmp_path / "repo"
    (repo / "Mechanisms" / "m").mkdir(parents=True)
    (repo / "Mechanisms" / "m" / "mechanism.H").write_text(
        "  COFD[0] = 1.93525132E-06;\n"
    )
    (repo / "Mechanisms" / "m" / "mechanism.cpp").write_text("int x = 1;\n")
    git(repo, "init", "-q")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    return repo


def test_main_results(tmp_path, monkeypatch, capsys):
    """main() passes on tolerated changes and fails on every other kind of change."""
    repo = make_repo(tmp_path)
    monkeypatch.chdir(repo)
    mech = repo / "Mechanisms" / "m"
    assert main([]) == 0

    # tolerated: a last-digit flip, and --restore-tolerated puts the committed file back
    (mech / "mechanism.H").write_text("  COFD[0] = 1.93525133E-06;\n")
    assert main([]) == 0
    assert main(["--restore-tolerated"]) == 0
    assert (mech / "mechanism.H").read_text() == "  COFD[0] = 1.93525132E-06;\n"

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

    # mode-only change
    (mech / "mechanism.cpp").chmod(0o755)
    assert main([]) == 1
    assert "mode changed from 100644 to 100755" in capsys.readouterr().out
