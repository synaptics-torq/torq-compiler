#!/usr/bin/env python3

"""Run a pytest test and summarize its compiler-estimated engine cycles."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent.parent
HEADER = ["taskId", "elapsed_time(cycles)", "timestamp(cycles)", "event", "location", "bytes"]


def summarize(path):
    cycles = defaultdict(int)
    counts = defaultdict(int)
    sizes = defaultdict(int)
    total = 0
    with path.open() as profile:
        if [column.strip() for column in profile.readline().strip().split(",")] != HEADER:
            raise ValueError(f"{path}: unexpected profile header")
        for line_number, line in enumerate(profile, 2):
            try:
                # Locations are emitted unquoted and can themselves contain commas.
                task, duration, start, event, location_and_bytes = line.rstrip("\n").split(",", 4)
                location, size = location_and_bytes.rsplit(",", 1)
                task, duration, start = int(task), int(duration), int(start)
                size = int(size) if size else 0
                if min(task, duration, start, size) < 0 or not event.strip() or not location:
                    raise ValueError("negative value or missing field")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid profile row: {exc}") from exc
            event = event.strip()
            cycles[event] += duration
            counts[event] += 1
            sizes[event] += size
            total = max(total, start + duration)

    if not counts:
        raise ValueError(f"{path}: profile contains no events")

    print(f"\n{path.name}")
    print("  Compiler-estimated cycles (not measured hardware time):")
    for label, prefix in (("Slice", "Slice "), ("DMA", "DMA "), ("CDMA", "CDMA ")):
        names = sorted(name for name in counts if name.startswith(prefix))
        if names:
            print(f"  {label} work: {sum(cycles[name] for name in names):,} cycles")
            for name in names:
                print(f"    {name}: {cycles[name]:,} cycles, {counts[name]:,} events, "
                      f"{sizes[name]:,} bytes")
    for name in sorted(name for name in counts
                       if not name.startswith(("Slice ", "DMA ", "CDMA "))):
        print(f"  {name}: {cycles[name]:,} cycles, {counts[name]:,} events")
    # Engine work overlaps; elapsed time is the last event's end, not the sum of durations.
    print(f"  Total elapsed: {total:,} cycles")
    print("  Engine work is summed per event and can overlap; host work is not modeled.")
    print("  For multiple dispatches, the CSV may not represent the whole test.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Summarize an existing compiler profile CSV")
    parser.add_argument("test", nargs="?", help="pytest test node ID, relative to the repository root")
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER, help="Additional pytest options")
    args = parser.parse_args()
    if bool(args.csv) == bool(args.test):
        parser.error("provide either a test node ID or --csv")

    try:
        if args.csv:
            summarize(args.csv)
            return 0

        env = os.environ.copy()
        # Match the repository's test environment, including tools invoked by subprocesses.
        tools = [
            ROOT / "../venv/bin",
            ROOT / "../build/runtime/tools",
            ROOT / "../build/third_party/iree/tools",
            ROOT / "../build/third_party/iree/llvm-project/bin",
            ROOT / "scripts",
        ]
        env["PATH"] = os.pathsep.join([*(str(path) for path in tools), env.get("PATH", "")])
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "third_party/iree-turbine"),
                                             env.get("PYTHONPATH", "")])
        with tempfile.TemporaryDirectory(prefix="torq-compile-profile-") as directory:
            pytest_args = args.pytest_args
            if pytest_args and pytest_args[0] == "--":
                pytest_args = pytest_args[1:]
            command = [
                sys.executable, "-m", "pytest", args.test, "--recompute-cache",
                "--torq-runtime-hw-type", "host_sim",
                f"--torq-compile-time-profiling-output-dir={directory}",
                *pytest_args,
            ]
            result = subprocess.run(command, cwd=ROOT, env=env, check=False)
            if result.returncode:
                return result.returncode
            profiles = sorted(Path(directory).glob("*_compile.csv"))
            if not profiles:
                raise ValueError("pytest produced no compiler profile CSV")
            for profile in profiles:
                summarize(profile)
        return 0
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
