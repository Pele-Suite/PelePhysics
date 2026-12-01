#!/usr/bin/env python3
"""Print the CMake targets whose executables a build tree's CTest tests run.

Usage: ctest_targets.py BUILD_DIR [CTEST_ARGS...]

The executable targets are read from the CMake File API reply (codemodel-v2),
which the build tree's configure must have written: create the empty file
BUILD_DIR/.cmake/api/v1/query/codemodel-v2 before running cmake. Every word
of every test command from `ctest --show-only=json-v1 CTEST_ARGS` is matched
by file name against those executables, so absolute paths, relative paths and
bare names (e.g. `--pele_exec <executable>`, from a test script) all count.
The target names are printed on one line, separated by spaces, ready for
`cmake --build BUILD_DIR --target ...`.

Two targets whose executables share a file name (in different directories)
are both printed when a test names that file: building one too many is
harmless, building the wrong one is not.

Nothing is printed, so that callers fall back to building everything, when
there is no File API reply, when ctest fails, or when any test command names
none of the executables: such a test runs something this script cannot trace to a
target (an interpreter running a script, say), which may still need a
target built.

Not used by PelePhysics itself: PeleC and PeleLMeX call it through their
PelePhysics submodule to build only what their reference comparison runs.
"""

import json
import pathlib
import shlex
import subprocess
import sys


def executable_targets(build):
    """Map each executable's file name to the names of the targets making it."""
    reply = build / ".cmake" / "api" / "v1" / "reply"
    indexes = sorted(reply.glob("index-*.json"))
    if not indexes:
        return {}
    index = json.loads(indexes[-1].read_text())
    codemodel = json.loads(
        (reply / index["reply"]["codemodel-v2"]["jsonFile"]).read_text()
    )
    executables = {}
    for config in codemodel["configurations"]:
        for target in config["targets"]:
            info = json.loads((reply / target["jsonFile"]).read_text())
            if info["type"] != "EXECUTABLE":
                continue
            for artifact in info.get("artifacts", []):
                name = pathlib.PurePath(artifact["path"]).name
                executables.setdefault(name, set()).add(info["name"])
    return executables


def test_commands(build, ctest_args):
    """Yield the words of each test command, one list per test (shell
    strings and --key=value options are split)."""
    tests = json.loads(
        subprocess.run(
            ["ctest", "--show-only=json-v1", *ctest_args],
            cwd=build,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    for test in tests.get("tests", []):
        words = []
        for arg in test.get("command", []):
            try:
                split = shlex.split(arg)
            except ValueError:
                split = arg.split()
            for word in split:
                words.extend(word.split("="))
        yield words


def main():
    build = pathlib.Path(sys.argv[1]).resolve()
    try:
        executables = executable_targets(build)
        if not executables:
            return
        commands = list(test_commands(build, sys.argv[2:]))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as err:
        # Build everything rather than fail the caller's step.
        print(f"ctest_targets.py: {err}", file=sys.stderr)
        return
    targets = set()
    for words in commands:
        found = set().union(
            *(
                executables[name]
                for name in (pathlib.PurePath(w).name for w in words)
                if name in executables
            )
        )
        if not found:
            return
        targets |= found
    print(" ".join(sorted(targets)))


if __name__ == "__main__":
    main()
