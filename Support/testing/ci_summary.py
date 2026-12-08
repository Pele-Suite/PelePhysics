#!/usr/bin/env python3
"""Summaries of a CI build, by area, for GitHub Actions' job summary.

  ci_summary.py tests <junit.xml> [--title T]
      ctest's results (ctest --output-junit <junit.xml>), as a table by area,
      with each failed test's last lines, and an annotation per failed test.
  ci_summary.py built <list> [--title T]
      What a build compiled, by area: <list> holds one "<executable> <area>"
      per line (PelePhysics writes pele-covering-set.txt for its GPU builds).
  ci_summary.py coverage <summary.json> [--title T] [--root Source]
      Line and function coverage by directory under <root> (gcovr
      --json-summary, run with -r at the checkout), for a coverage build's
      job.

A test's area is its label that is not a kind of test (unit, regression,
verification, no-ci): the PelePhysics directory it checks (eos, transport,
reactions, ...), given by the test's registration. The markdown goes to
$GITHUB_STEP_SUMMARY when set, else to stdout. Standard-library Python.
"""

import argparse
import html
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

KINDS = {"unit", "regression", "verification", "no-ci"}
TAIL = 20  # lines of a failed test's output in the summary


def areas(labels):
    """The areas among a test's labels, or ["other"]."""
    return sorted(set(labels) - KINDS) or ["other"]


def read_junit(path):
    """[(name, labels, status, time, output, message)], status passed, failed
    or skipped, message ctest's reason for a failure or skip (e.g. Timeout).

    ctest writes status="notrun" both for a test that asked to be skipped
    (SKIP_RETURN_CODE) and for one it could not run (e.g. "Unable to find
    executable"), which it counts as failed: only the first is skipped here,
    as are disabled tests.
    """
    tests = []
    for case in ET.parse(path).getroot().iter("testcase"):
        labels = []
        for prop in case.iter("property"):
            if prop.get("name") == "cmake_labels":
                labels += prop.get("value", "").split(";")
        failure, skipped = case.find("failure"), case.find("skipped")
        message = ""
        if failure is not None or case.get("status") == "fail":
            status = "failed"
            message = failure.get("message", "") if failure is not None else ""
        elif case.get("status") == "disabled":
            status = "skipped"
            message = "disabled"
        elif skipped is not None or case.get("status") == "notrun":
            message = skipped.get("message", "") if skipped is not None else ""
            status = "skipped" if message.startswith("SKIP_") else "failed"
        else:
            status = "passed"
        tests.append((case.get("name"), [l for l in labels if l], status,
                      float(case.get("time") or 0), case.findtext("system-out") or "", message))
    return tests


def escape(text):
    """A workflow command's message: %, CR and LF escaped."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def escape_property(text):
    """A workflow command's property (e.g. title): also , and :, which end it."""
    return escape(text).replace(":", "%3A").replace(",", "%2C")


def tests_summary(tests, title):
    """The markdown of the results, and the annotations of the failures."""
    by_area = defaultdict(list)
    for t in tests:
        for a in areas(t[1]):
            by_area[a].append(t)
    count = {s: sum(t[2] == s for t in tests) for s in ("passed", "failed", "skipped")}
    icon = ":x:" if count["failed"] else ":white_check_mark:"
    md = [f"### {icon} {title}", "",
          f"{len(tests)} tests: {count['passed']} passed, {count['failed']} failed, "
          f"{count['skipped']} skipped. A test is counted in each of its areas.", "",
          "| Area | Tests | Passed | Failed | Skipped | Time (s) |",
          "| --- | ---: | ---: | --- | ---: | ---: |"]
    for a in sorted(by_area):
        ts = by_area[a]
        failed = [t[0] for t in ts if t[2] == "failed"]
        md.append(f"| {a} | {len(ts)} | {sum(t[2] == 'passed' for t in ts)} | "
                  + (", ".join(f"**{n}**" for n in failed) or "0")
                  + f" | {sum(t[2] == 'skipped' for t in ts)} | {sum(t[3] for t in ts):.1f} |")
    notes = []
    for name, labels, status, _, out, message in tests:
        if status != "failed":
            continue
        tail = "\n".join(out.rstrip().splitlines()[-TAIL:])
        why = f" ({message})" if message else ""
        where = ", ".join(areas(labels))
        # <pre>, escaped: the output may hold anything, ``` included
        md += ["", f"<details><summary><b>{html.escape(name)}</b> ({where}){html.escape(why)}: "
                   f"last {TAIL} lines of its output</summary>", "",
               f"<pre>{html.escape(tail) or '(no output)'}</pre>", "</details>"]
        notes.append(f"::error title={escape_property(f'Test {name} failed ({where})')}::"
                     + escape((message + "\n" if message else "") + (tail or "no output")))
    skipped = [t[0] for t in tests if t[2] == "skipped"]
    if skipped:
        md += ["", "Skipped: " + ", ".join(skipped)]
    return "\n".join(md) + "\n", notes


def built_summary(path, title):
    """The markdown of what a build compiled, by area."""
    by_area = defaultdict(list)
    with open(path) as f:
        for line in f:
            if line.strip():
                exe, *area = line.split()
                for a in area or ["other"]:
                    by_area[a].append(exe)
    total = len({e for v in by_area.values() for e in v})
    md = [f"### {title}", "", f"{total} executables, compiled only; one with several areas is in each.", "",
          "| Area | Executables |", "| --- | --- |"]
    md += [f"| {a} | {', '.join(sorted(by_area[a]))} |" for a in sorted(by_area)]
    return "\n".join(md) + "\n"


def coverage_summary(path, title, root="Source"):
    """The markdown of gcovr's JSON summary, by directory under root (a
    path relative to gcovr's root, e.g. Source or Submodules/PelePhysics/Source)."""
    root_parts = root.strip("/").split("/")
    n = len(root_parts)
    with open(path) as f:
        files = json.load(f)["files"]
    keys = ("line_covered", "line_total", "function_covered", "function_total")
    by_dir = defaultdict(lambda: dict.fromkeys(keys, 0))
    for entry in files:
        parts = entry["filename"].replace(os.sep, "/").split("/")
        if parts[:n] != root_parts:
            continue
        d = parts[n] if len(parts) > n + 1 else f"{root} (top)"
        for k in keys:
            by_dir[d][k] += entry.get(k, 0)

    def pct(c, t):
        return f"{100 * c / t:.1f}%" if t else "-"

    total = {k: sum(v[k] for v in by_dir.values()) for k in keys}
    md = [f"### {title}", "",
          f"Lines {pct(total['line_covered'], total['line_total'])} "
          f"({total['line_covered']}/{total['line_total']}), functions "
          f"{pct(total['function_covered'], total['function_total'])}, of {root}/ in this "
          "build's configuration (code under other options or dimensions counts as not run "
          "only where it is compiled).", "",
          "| Directory | Lines | Covered | Functions |", "| --- | ---: | ---: | ---: |"]
    for d in sorted(by_dir):
        v = by_dir[d]
        md.append(f"| {d} | {pct(v['line_covered'], v['line_total'])} | "
                  f"{v['line_covered']}/{v['line_total']} | "
                  f"{pct(v['function_covered'], v['function_total'])} |")
    return "\n".join(md) + "\n"


def write(md):
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a") as f:
            f.write(md)
    else:
        sys.stdout.write(md)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tests", help="ctest's results, by area")
    t.add_argument("junit")
    t.add_argument("--title", default="Tests")
    b = sub.add_parser("built", help="a build's executables, by area")
    b.add_argument("list")
    b.add_argument("--title", default="Built")
    c = sub.add_parser("coverage", help="gcovr's coverage, by directory")
    c.add_argument("summary")
    c.add_argument("--title", default="Coverage")
    c.add_argument("--root", default="Source")
    args = p.parse_args(argv)
    if args.cmd == "tests":
        if not os.path.exists(args.junit):
            print(f"::warning::No test results ({args.junit}): did ctest run?")
            return 0
        md, notes = tests_summary(read_junit(args.junit), args.title)
        for n in notes:
            print(n)
    elif args.cmd == "built":
        if not os.path.exists(args.list):
            print(f"::warning::No list of what was built ({args.list}): did configure run?")
            return 0
        md = built_summary(args.list, args.title)
    else:
        if not os.path.exists(args.summary):
            print(f"::warning::No coverage summary ({args.summary}): did gcovr run?")
            return 0
        md = coverage_summary(args.summary, args.title, args.root)
    write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
