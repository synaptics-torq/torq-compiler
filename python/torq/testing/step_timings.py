"""
Records where the time and the memory of each test go: the setup time of each fixture
(compilation, reference outputs, inputs, cache loads) and named steps inside fixtures (board runs,
profile annotation), with the peak resident memory of each step and of each test.

With --torq-step-timings=FILE, the times and peaks are sent to the controller with the test
reports (so this works with xdist), written to FILE as JSON and summarized at the end of the
session (the totals, the slowest tests, and the tests with the highest memory). FILE also lists,
per test, the versioned fixtures it computed (not reused or fetched): scripts/update_slow_tests.py
uses only their times.

The memory is the resident memory (RSS) of the pytest worker and of the processes it starts (the
compilers, the reference runs, torq-run-module on host_sim), sampled every 0.2 s in a thread: the
peak of a step includes what the worker already holds, and a step shorter than that may have no
sample of its own. It needs psutil (installed with ultralytics); without
it, only the times are recorded. The runs on the emulated boards (sim) happen in QEMU, outside the
worker, so their memory isn't in it.
"""

import json
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import pytest

try:
    import psutil
except ImportError:
    psutil = None

# steps shorter than this are not recorded, to keep the report readable
_MIN_SECONDS = 0.05

# the summary lists only the slowest tests, and those with the highest memory; FILE has them all
_SUMMARY_TESTS = 30

# how often the memory is sampled: a sample of the worker and its processes takes a few ms
_SAMPLE_SECONDS = 0.2

_steps_key = pytest.StashKey[list]()
_test_peak_key = pytest.StashKey[list]()

# per test: phase durations, steps and peak memory, collected on the controller
_session_results = {}

# the memory sampler of this process, started by the first step it measures
_sampler = None


def pytest_addoption(parser):
    parser.addoption("--torq-step-timings", default=None,
                     help="Write the time spent in each fixture and step of each test, and its peak "
                          "memory, to this JSON file, and print a summary")


def _enabled(config):
    return config.getoption("--torq-step-timings", default=None) is not None


def _item(request):
    # fixtures with a wider scope than the test are attributed to the test that set them up first
    return getattr(request, "_pyfuncitem", None) or getattr(request, "node", None)


class _MemorySampler:
    """Samples the resident memory of this process and of its descendants in a thread, and keeps
    the peak of each open window."""

    def __init__(self):
        self._process = psutil.Process()
        self._lock = threading.Lock()
        self._windows = []
        self._last = self._rss()
        threading.Thread(target=self._run, daemon=True, name="torq-memory-sampler").start()

    def _rss(self):
        total = 0
        for process in [self._process, *self._process.children(recursive=True)]:
            try:
                total += process.memory_info().rss
            except psutil.Error:  # it ended meanwhile
                pass
        return total

    def _sample(self):
        try:
            rss = self._rss()
        except psutil.Error:
            return
        with self._lock:
            self._last = rss
            for window in self._windows:
                window[0] = max(window[0], rss)

    def _run(self):
        while True:
            time.sleep(_SAMPLE_SECONDS)
            self._sample()

    @contextmanager
    def window(self):
        """window[0]: the peak resident memory (bytes) while the block runs, starting from the last
        sample: the block doesn't sample, so that it costs nothing."""
        with self._lock:
            window = [self._last]
            self._windows.append(window)
        try:
            yield window
        finally:
            with self._lock:
                # by identity: two open windows can have the same peak
                self._windows = [w for w in self._windows if w is not window]


@contextmanager
def _peak_memory(config):
    """peak[0]: the peak resident memory of the block (bytes), None when it isn't measured."""
    global _sampler
    if not _enabled(config) or psutil is None:
        yield [None]
        return
    if _sampler is None:
        _sampler = _MemorySampler()
    with _sampler.window() as peak:
        yield peak


def record_step(request, name, seconds, peak_bytes=None):
    """Records that the current test spent `seconds` in step `name`, with a peak memory of
    `peak_bytes` (None if not measured)."""
    if not _enabled(request.config) or seconds < _MIN_SECONDS:
        return
    item = _item(request)
    if item is not None:
        item.stash.setdefault(_steps_key, []).append((name, seconds, peak_bytes))


@contextmanager
def step(request, name):
    """Times the enclosed block, and measures its peak memory, as step `name` of the current test."""
    start = time.perf_counter()
    peak = [None]
    try:
        with _peak_memory(request.config) as peak:
            yield
    finally:
        record_step(request, name, time.perf_counter() - start, peak[0])


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    # pytest sets up the fixture's dependencies before this hook, so this is the fixture's own time
    start = time.perf_counter()
    with _peak_memory(request.config) as peak:
        yield
    record_step(request, f"fixture {fixturedef.argname}", time.perf_counter() - start, peak[0])


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    with _peak_memory(item.config) as peak:
        item.stash[_test_peak_key] = peak
        yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if _enabled(item.config) and report.when == "teardown":
        steps = item.stash.get(_steps_key, [])
        report.user_properties.append(("torq_step_timings", steps))
        report.user_properties.append(("torq_peak_memory", item.stash.get(_test_peak_key, [None])[0]))


def _mb(peak_bytes):
    return round(peak_bytes / 2**20)


def pytest_runtest_logreport(report):
    # runs on the controller (and without xdist), with the reports of every worker
    results = _session_results.setdefault(report.nodeid, {"steps": []})
    results[report.when] = report.duration
    for name, value in report.user_properties:
        if name == "torq_step_timings":
            results["steps"] = [[step_name, seconds] for step_name, seconds, _ in value]
            results["step_peak_rss_mb"] = [[step_name, _mb(peak)] for step_name, _, peak in value
                                           if peak is not None]
        elif name == "torq_peak_memory" and value is not None:
            results["peak_rss_mb"] = _mb(value)
    if report.when == "teardown":
        # the versioned fixtures the test computed, not reused or fetched from a store (see
        # versioned_fixtures._record_cache_use): only their times are the times of the work
        results["computed"] = sorted({value[0] for name, value in report.user_properties
                                      if name == "test_cache_use" and value[1] == "computed"})


def _write_memory_summary(tr, path):
    measured = [(nodeid, results) for nodeid, results in _session_results.items() if "peak_rss_mb" in results]
    if not measured:
        return
    tr.write_line("")
    tr.write_line(f"The {_SUMMARY_TESTS} tests with the highest peak memory (resident MB of the worker and its "
                  f"processes; the 3 steps with the highest peaks; all tests in {path}):")
    for nodeid, results in sorted(measured, key=lambda kv: -kv[1]["peak_rss_mb"])[:_SUMMARY_TESTS]:
        tr.write_line(f"  {nodeid}: {results['peak_rss_mb']} MB")
        for name, peak_mb in sorted(results.get("step_peak_rss_mb", []), key=lambda s: -s[1])[:3]:
            tr.write_line(f"      {peak_mb:9d}  {name}")


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if not _enabled(config) or hasattr(config, "workerinput") or not _session_results:
        return

    path = Path(config.getoption("--torq-step-timings"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fp:
        json.dump(_session_results, fp, indent=2)

    tr = terminalreporter
    tr.section("step timings")

    totals = defaultdict(float)
    for results in _session_results.values():
        for name, seconds in results["steps"]:
            totals[name] += seconds
    phase_totals = {when: sum(r.get(when, 0) for r in _session_results.values())
                    for when in ("setup", "call", "teardown")}
    tr.write_line("Total over all tests (s; summed over the xdist workers, steps nested in fixtures are counted twice):")
    for when, seconds in phase_totals.items():
        tr.write_line(f"  {seconds:9.1f}  test {when}")
    for name, seconds in sorted(totals.items(), key=lambda kv: -kv[1]):
        tr.write_line(f"  {seconds:9.1f}  {name}")

    tr.write_line("")
    tr.write_line(f"The {_SUMMARY_TESTS} slowest tests (s; the 5 longest steps; all tests in {path}):")
    slowest = sorted(_session_results.items(),
                     key=lambda kv: -sum(kv[1].get(w, 0) for w in ("setup", "call", "teardown")))
    for nodeid, results in slowest[:_SUMMARY_TESTS]:
        phases = " ".join(f"{w} {results.get(w, 0):.1f}" for w in ("setup", "call", "teardown"))
        tr.write_line(f"  {nodeid}: {phases}")
        for name, seconds in sorted(results["steps"], key=lambda s: -s[1])[:5]:
            tr.write_line(f"      {seconds:9.1f}  {name}")
    _write_memory_summary(tr, path)
    tr.write_line(f"Step timings written to {path}")
