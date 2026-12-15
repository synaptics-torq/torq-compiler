#!/usr/bin/env python3
# Copyright 2026 SYNAPTICS Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Update the slow groups of the CI jobs from step timings (see torq.testing.ci_groups).

The lists are tests/slow-compile.txt and tests/slow-simulate.txt, and their copies in extras/tests
for the extras tests. For each test of the step timings, its compile (torq_compiled_model_dir) or
its run (torq_results_dir) is slow if, in any step timings where the test computed it (not reused
or fetched from the test cache), it took at least --compile-seconds or --simulate-seconds, or its
peak memory was at least --memory-mb. The test is then added to the list of the step; it is
removed when all its computed steps were fast, and left as it is when none was computed. Entries
written by hand with a wildcard are kept.

The step timings come from files (--step-timings, e.g. of a local run with --torq-step-timings
and --recompute-cache), or from the compile and C model jobs of CI runs (--run, downloaded with
gh). Files
written before the step timings listed the computed fixtures count only with --assume-computed.

Example: scripts/update_slow_tests.py --run 49302187004
"""

import argparse
import importlib.util
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# torq.testing.ci_groups from its file: importing the torq.testing package loads IREE and TensorFlow
_spec = importlib.util.spec_from_file_location("ci_groups", ROOT / "python/torq/testing/ci_groups.py")
ci_groups = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci_groups)
LISTS, list_name = ci_groups.LISTS, ci_groups.list_name

# the fixture of each step
STEP_FIXTURES = {"compile": "torq_compiled_model_dir", "simulate": "torq_results_dir"}

# the runtime in a test id, before the chip: written as * in the lists
RUNTIME = re.compile(r"-(sim|host_sim|aws_fpga|host_aws_fpga|astra_machina|astra_machina_sr)-((?:sl|sr)\d+-v\d+)")


def entry(nodeid):
    """The list entry of a test: its file name and id, with the runtime written as *."""
    return RUNTIME.sub(r"-*-\2", list_name(nodeid))


def _gh_api(path, attempts=3):
    """The bytes of a GitHub API call (gh api), retried: large artifacts sometimes fail to download."""
    for attempt in range(attempts):
        result = subprocess.run(["gh", "api", path], capture_output=True)
        if result.returncode == 0:
            return result.stdout
        print(f"gh api {path} failed: {result.stderr.decode(errors='replace').strip()}", file=sys.stderr)
    raise SystemExit(f"gh api {path} failed {attempts} times")


def run_step_timings(repo, run):
    """The step timings of the compile and C model jobs of a CI run (cmodel_compile_profiling_logs_*)."""
    artifacts = json.loads(_gh_api(f"repos/{repo}/actions/runs/{run}/artifacts?per_page=100"))["artifacts"]
    for artifact in artifacts:
        if artifact["name"].startswith("cmodel_compile_profiling_logs_") and not artifact["expired"]:
            data = _gh_api(f"repos/{repo}/actions/artifacts/{artifact['id']}/zip")
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                name = next(n for n in archive.namelist() if n.endswith("step_timings.json"))
                print(f"run {run}: {artifact['name']}", file=sys.stderr)
                yield json.loads(archive.read(name))


def step_samples(timings, assume_computed):
    """(step, nodeid) -> [(seconds, peak MB or None)] of the computed steps of one step timings."""
    samples = {}
    for nodeid, test in timings.items():
        computed = test.get("computed")
        if computed is None and not assume_computed:
            continue
        peaks = dict(test.get("step_peak_rss_mb", []))
        for step, fixture in STEP_FIXTURES.items():
            if computed is not None and fixture not in computed:
                continue
            seconds = sum(s for name, s in test["steps"] if name == f"fixture {fixture}")
            if seconds:
                samples.setdefault((step, nodeid), []).append((seconds, peaks.get(f"fixture {fixture}")))
    return samples


def decide(samples, thresholds, memory_mb):
    """(step, nodeid) -> (slow, comment) from all the samples of the tests."""
    decisions = {}
    for (step, nodeid), values in samples.items():
        seconds = max(s for s, _ in values)
        peaks = [p for _, p in values if p is not None]
        peak = max(peaks) if peaks else None
        slow = seconds >= thresholds[step] or (peak is not None and peak >= memory_mb)
        comment = f"{step} {seconds:.0f} s" + (f", {peak} MB" if peak is not None else "")
        decisions[(step, nodeid)] = (slow, comment)
    return decisions


def update_list(path, decisions):
    """Rewrites a list with the decisions of its tests ({entry: (slow, comment)}): the changes."""
    lines = path.read_text().splitlines() if path.exists() else []
    header = []
    for line in lines:
        if line.strip() and not line.startswith("#"):
            break
        header.append(line)
    entries = {}
    for line in lines[len(header):]:
        pattern = line.split("#", 1)[0].strip()
        if pattern:
            entries[pattern] = line.strip()
    added, removed = [], []
    for name, (slow, comment) in decisions.items():
        if slow:
            added += [] if name in entries else [name]
            entries[name] = f"{name}  # {comment}"
        elif name in entries:
            removed.append(name)
            del entries[name]
    if path.exists() or entries:
        path.write_text("\n".join(header + [entries[name] for name in sorted(entries)]) + "\n")
    return added, removed


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", action="append", default=[], help="A CI run whose C model jobs' step timings to use")
    parser.add_argument("--step-timings", action="append", default=[], type=Path, help="A step timings file")
    parser.add_argument("--repo", default="synaptics-torq/torq-compiler-dev")
    parser.add_argument("--root", type=Path, default=ROOT, help="The checkout whose lists to update")
    parser.add_argument("--compile-seconds", type=float, default=60)
    parser.add_argument("--simulate-seconds", type=float, default=60)
    # the peak includes what the worker holds (1 to 2.5 GB in the C model jobs)
    parser.add_argument("--memory-mb", type=float, default=3500)
    parser.add_argument("--assume-computed", action="store_true",
                        help="Count the steps of the step timings that don't list their computed fixtures")
    args = parser.parse_args()

    all_timings = [json.loads(path.read_text()) for path in args.step_timings]
    for run in args.run:
        all_timings += list(run_step_timings(args.repo, run))
    samples = {}
    for timings in all_timings:
        for key, values in step_samples(timings, args.assume_computed).items():
            samples.setdefault(key, []).extend(values)
    thresholds = {"compile": args.compile_seconds, "simulate": args.simulate_seconds}
    decisions = decide(samples, thresholds, args.memory_mb)

    for step, list_file in LISTS.items():
        for extras in (False, True):
            folder = args.root / "extras" / "tests" if extras else args.root / "tests"
            mine = {entry(nodeid): d for (s, nodeid), d in decisions.items()
                    if s == step and nodeid.startswith("extras/") == extras}
            if not mine or not folder.is_dir():
                continue
            added, removed = update_list(folder / list_file, mine)
            if not (folder / list_file).exists():
                continue
            print(f"{folder / list_file}: {len(added)} added, {len(removed)} removed")
            for name in added:
                print(f"  + {name}")
            for name in removed:
                print(f"  - {name}")


if __name__ == "__main__":
    main()
