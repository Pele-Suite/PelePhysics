"""Tests of ci_summary.py on synthetic ctest outputs: python3 -m pytest Support/testing"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ci_summary as cs  # noqa: E402

JUNIT = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="(empty)" tests="4" failures="1" disabled="0" skipped="1" time="3">
  <testcase name="EosEval.Fuego" classname="EosEval.Fuego" time="0.5" status="run">
    <properties><property name="cmake_labels" value="unit"/>
      <property name="cmake_labels" value="eos"/></properties>
    <system-out>ok</system-out>
  </testcase>
  <testcase name="TranEval.Manifold" classname="TranEval.Manifold" time="1.0" status="fail">
    <properties><property name="cmake_labels" value="unit"/>
      <property name="cmake_labels" value="transport"/>
      <property name="cmake_labels" value="manifold"/></properties>
    <failure message="Failed"/>
    <system-out>line 1
100% wrong</system-out>
  </testcase>
  <testcase name="IgnitionDelay.dodecane" classname="IgnitionDelay.dodecane" time="0" status="notrun">
    <properties><property name="cmake_labels" value="unit"/>
      <property name="cmake_labels" value="reactions"/></properties>
    <skipped message="SKIP_RETURN_CODE=77"/>
  </testcase>
  <testcase name="Bare" classname="Bare" time="1.5" status="run">
    <system-out></system-out>
  </testcase>
</testsuite>
"""


def junit(tmp_path):
    path = tmp_path / "results.xml"
    path.write_text(JUNIT)
    return str(path)


def test_read_junit_statuses_and_labels(tmp_path):
    tests = {t[0]: t for t in cs.read_junit(junit(tmp_path))}
    assert tests["EosEval.Fuego"][1:3] == (["unit", "eos"], "passed")
    assert tests["TranEval.Manifold"][1:3] == (["unit", "transport", "manifold"], "failed")
    assert tests["IgnitionDelay.dodecane"][2] == "skipped"
    assert tests["Bare"][1:3] == ([], "passed")


def test_areas_leave_out_the_kinds():
    assert cs.areas(["unit", "transport", "manifold"]) == ["manifold", "transport"]
    assert cs.areas(["regression", "no-ci"]) == ["other"]


def test_summary_by_area_with_the_failure(tmp_path):
    md, notes = cs.tests_summary(cs.read_junit(junit(tmp_path)), "Tests (gcc, 2D)")
    assert md.startswith("### :x: Tests (gcc, 2D)")
    assert "4 tests: 2 passed, 1 failed, 1 skipped" in md
    assert "| transport | 1 | 0 | **TranEval.Manifold** | 0 | 1.0 |" in md
    assert "| manifold | 1 | 0 | **TranEval.Manifold** | 0 | 1.0 |" in md
    assert "| eos | 1 | 1 | 0 | 0 | 0.5 |" in md
    assert "| other | 1 | 1 | 0 | 0 | 1.5 |" in md
    assert "Skipped: IgnitionDelay.dodecane" in md
    # One annotation, its message escaped onto one line
    # The title escaped (, and : end a property), ctest's reason first
    assert notes == ["::error title=Test TranEval.Manifold failed (manifold%2C transport)::"
                     "Failed%0Aline 1%0A100%25 wrong"]
    assert "<b>TranEval.Manifold</b> (manifold, transport) (Failed)" in md


def test_summary_all_passed(tmp_path):
    tests = [t for t in cs.read_junit(junit(tmp_path)) if t[2] == "passed"]
    md, notes = cs.tests_summary(tests, "T")
    assert md.startswith("### :white_check_mark: T")
    assert notes == []


def test_built_summary(tmp_path):
    path = tmp_path / "set.txt"
    path.write_text("EosEval-SRK eos\nTranEval-Manifold transport manifold\nOdd\n")
    md = cs.built_summary(str(path), "Built")
    assert "3 executables" in md
    assert "| manifold | TranEval-Manifold |" in md
    assert "| transport | TranEval-Manifold |" in md
    assert "| other | Odd |" in md


def test_main_without_results_warns(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert cs.main(["tests", str(tmp_path / "missing.xml")]) == 0
    assert "::warning::No test results" in capsys.readouterr().out


def test_main_appends_to_the_job_summary(tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    summary.write_text("before\n")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert cs.main(["tests", junit(tmp_path), "--title", "X"]) == 0
    text = summary.read_text()
    assert text.startswith("before\n### :x: X")


def test_coverage_summary_by_directory(tmp_path):
    path = tmp_path / "coverage.json"
    path.write_text("""{"files": [
      {"filename": "Source/Eos/Fuego.H", "line_covered": 8, "line_total": 10,
       "function_covered": 1, "function_total": 2},
      {"filename": "Source/Eos/SRK.H", "line_covered": 2, "line_total": 10,
       "function_covered": 1, "function_total": 2},
      {"filename": "Source/PelePhysics.H", "line_covered": 0, "line_total": 0,
       "function_covered": 0, "function_total": 0},
      {"filename": "Testing/Exec/x.cpp", "line_covered": 5, "line_total": 5,
       "function_covered": 1, "function_total": 1}]}""")
    md = cs.coverage_summary(str(path), "Coverage")
    assert "Lines 50.0% (10/20), functions 50.0%" in md
    assert "| Eos | 50.0% | 10/20 | 50.0% |" in md
    assert "| Source (top) | - | 0/0 | - |" in md
    assert "Testing" not in md


def test_main_without_coverage_warns(tmp_path, capsys):
    assert cs.main(["coverage", str(tmp_path / "missing.json")]) == 0
    assert "::warning::No coverage summary" in capsys.readouterr().out


NOTRUN = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite tests="4">
  <testcase name="skip" status="notrun"><skipped message="SKIP_RETURN_CODE=77"/></testcase>
  <testcase name="missing" status="notrun"><skipped message="Unable to find executable"/></testcase>
  <testcase name="timeout" status="fail"><failure message="Timeout"/></testcase>
  <testcase name="disabled" status="disabled"></testcase>
</testsuite>
"""


def test_notrun_is_skipped_only_when_the_test_asked(tmp_path):
    # As ctest 3.28 writes them: it counts "missing" and "timeout" as failed
    path = tmp_path / "r.xml"
    path.write_text(NOTRUN)
    status = {t[0]: (t[2], t[5]) for t in cs.read_junit(str(path))}
    assert status == {"skip": ("skipped", "SKIP_RETURN_CODE=77"),
                      "missing": ("failed", "Unable to find executable"),
                      "timeout": ("failed", "Timeout"),
                      "disabled": ("skipped", "disabled")}
    md, notes = cs.tests_summary(cs.read_junit(str(path)), "T")
    assert md.startswith("### :x: T")
    assert len(notes) == 2


def test_failure_output_is_escaped(tmp_path):
    tests = [("A<b>", ["unit"], "failed", 1.0, "```\n<script>", "")]
    md, notes = cs.tests_summary(tests, "T")
    assert "<pre>```\n&lt;script&gt;</pre>" in md
    assert "<b>A&lt;b&gt;</b>" in md


def test_main_without_built_list_warns(tmp_path, capsys):
    assert cs.main(["built", str(tmp_path / "missing.txt")]) == 0
    assert "::warning::No list of what was built" in capsys.readouterr().out
