#!/usr/bin/env python3
"""Merge CodeQL SARIF files of one analysis split over several jobs into one
run, for one code scanning upload: merge_sarif.py OUT IN [IN...]

Each input is one CodeQL run over part of the same code, with the same CodeQL
and queries (the same tool section) and the same category. Code scanning
takes one run per tool and category in an upload, so the runs become one:
their results, without the copies of a result that more than one part found
(e.g. in a header both include), and without the per-run artifact table,
which results point into by index (their URIs stay).
"""

import json
import sys


def drop_artifact_indices(node):
    """Remove artifactLocation.index everywhere under node: indices into the
    run's artifacts table, which differs between the runs."""
    if isinstance(node, dict):
        loc = node.get("artifactLocation")
        if isinstance(loc, dict):
            loc.pop("index", None)
        for v in node.values():
            drop_artifact_indices(v)
    elif isinstance(node, list):
        for v in node:
            drop_artifact_indices(v)


def result_key(r):
    loc = (r.get("locations") or [{}])[0].get("physicalLocation", {})
    region = loc.get("region", {})
    return json.dumps(
        [
            r.get("ruleId"),
            loc.get("artifactLocation", {}).get("uri"),
            region.get("startLine"),
            region.get("startColumn"),
            region.get("endLine"),
            region.get("endColumn"),
            r.get("message", {}).get("text"),
        ]
    )


def main(out, inputs):
    runs = []
    for path in inputs:
        with open(path) as f:
            sarif = json.load(f)
        if len(sarif["runs"]) != 1:
            sys.exit(f"merge_sarif: {path} has {len(sarif['runs'])} runs, not 1")
        runs.append(sarif["runs"][0])
    merged = runs[0]
    for path, run in zip(inputs[1:], runs[1:]):
        # ruleIndex and rule.toolComponent.index point into the tool section
        if run["tool"] != merged["tool"]:
            sys.exit(f"merge_sarif: {path} was made by other CodeQL queries than {inputs[0]}")
        if run.get("automationDetails") != merged.get("automationDetails"):
            sys.exit(f"merge_sarif: {path} has another category than {inputs[0]}")
    seen = set()
    results = []
    for run in runs:
        drop_artifact_indices(run.get("results", []))
        for r in run.get("results", []):
            k = result_key(r)
            if k not in seen:
                seen.add(k)
                results.append(r)
    merged["results"] = results
    merged.pop("artifacts", None)
    merged["invocations"] = [i for run in runs for i in run.get("invocations", [])]
    sarif["runs"] = [merged]
    with open(out, "w") as f:
        json.dump(sarif, f)
    print(f"merge_sarif: {len(results)} results from {len(inputs)} runs into {out}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
