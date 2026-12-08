"""
Bit-exact comparison of the outputs of runs on hardware with the outputs of the C model.

A run on the FPGA (``aws_fpga``) or on an Astra Machina board (``astra_machina`` or
``astra_machina_sr``) should give the same bits as the C model for the same compiled model and
inputs: the tolerance of the comparison with the framework reference can hide a difference between
them. The C model job
(``--torq-runtime-hw-type sim``) stores the outputs of each of its runs in the test cache
(``torq_cmodel_outputs`` in ``iree.py``), and the jobs on hardware fetch them for their own runs.
They never compute them: a test whose C model outputs aren't in the cache is not compared, or
fails when the session requires them (``--test-cache-require``, as in CI).

The result is only reported, per test (the ``cmodel_comparison`` property) and for the session
(``--cmodel-comparison-summary``): it doesn't change the outcome of the tests.
"""

from collections import Counter

import numpy as np

# the hardware types whose runs are compared with the C model
COMPARED_HW_TYPES = ("aws_fpga", "astra_machina", "astra_machina_sr")

EXACT = "bit-exact"
DIFFERENT = "different"
NOT_COMPARED = "not compared"

# how many differing elements a difference lists: index, value on hardware vs C model value
_FIRST_ELEMENTS = 3

# per test of the session: (status, detail)
_comparisons = {}

# per test of the session: its outcome (passed, failed, xfailed, ...)
_outcomes = {}


def pytest_addoption(parser):
    parser.addoption("--cmodel-comparison-summary", default=None,
                     help="Markdown file to append the bit-exact comparison of the runs on hardware with the "
                          "C model outputs to (e.g. $GITHUB_STEP_SUMMARY)")


def compare_exact(observed, expected):
    """None if the outputs observed and expected are the same bits, else what differs."""
    if len(observed) != len(expected):
        return f"{len(observed)} outputs, the C model {len(expected)}"
    differences = []
    for index, (got, want) in enumerate(zip(observed, expected)):
        got, want = np.ascontiguousarray(got), np.ascontiguousarray(want)
        if got.dtype != want.dtype or got.shape != want.shape:
            differences.append(f"output {index}: {got.dtype}{list(got.shape)}, the C model "
                               f"{want.dtype}{list(want.shape)}")
            continue
        if got.tobytes() == want.tobytes():
            continue
        bits = np.dtype(f"u{got.dtype.itemsize}") if got.dtype.itemsize in (1, 2, 4, 8) else None
        if bits is None:
            differences.append(f"output {index}: different bytes")
            continue
        differ = got.view(bits) != want.view(bits)
        with np.errstate(invalid="ignore"):
            max_diff = np.max(np.abs(got[differ].astype(np.float64) - want[differ].astype(np.float64)))
        first = ", ".join(f"{list(map(int, at))} {float(got[tuple(at)]):g} vs {float(want[tuple(at)]):g}"
                          for at in np.argwhere(differ)[:_FIRST_ELEMENTS])
        differences.append(f"output {index}: {np.count_nonzero(differ)} of {got.size} elements differ, "
                           f"max abs diff {max_diff:g}, first {first}")
    return "; ".join(differences) or None


def record(request, status, detail=""):
    request.node.user_properties.append(("cmodel_comparison", (status, detail)))


def pytest_runtest_logreport(report):
    # under xdist, the controller gets the reports and properties of all the workers
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        _outcomes[report.nodeid] = "xfailed" if hasattr(report, "wasxfail") else report.outcome
    if report.when == "teardown":
        for name, value in report.user_properties:
            if name == "cmodel_comparison":
                _comparisons[report.nodeid] = tuple(value)


def _summary_lines():
    counts = Counter(status for status, _ in _comparisons.values())
    lines = ["| C model comparison | Tests |", "|---|---|"]
    lines += [f"| {status} | {counts[status]} |" for status in (EXACT, DIFFERENT, NOT_COMPARED)]
    different = sorted((nodeid, detail) for nodeid, (status, detail) in _comparisons.items()
                       if status == DIFFERENT)
    if different:
        lines += ["", "| Test | Outcome | Difference |", "|---|---|---|"]
        lines += [f"| `{nodeid}` | {_outcomes.get(nodeid, '')} | {detail} |" for nodeid, detail in different]
    not_compared = sorted(nodeid for nodeid, (status, _) in _comparisons.items() if status == NOT_COMPARED)
    if not_compared:
        lines += ["", "| Not compared | Outcome |", "|---|---|"]
        lines += [f"| `{nodeid}` | {_outcomes.get(nodeid, '')} |" for nodeid in not_compared]
    return lines


def pytest_sessionfinish(session):
    summary_file = session.config.getoption("--cmodel-comparison-summary")
    if summary_file and _comparisons and not hasattr(session.config, "workerinput"):
        with open(summary_file, "a") as f:
            f.write("\n".join(["", "### Bit-exact comparison with the C model", ""] + _summary_lines()) + "\n")


def pytest_terminal_summary(terminalreporter, config):
    if _comparisons and not hasattr(config, "workerinput"):
        terminalreporter.write_sep("=", "bit-exact comparison with the C model")
        terminalreporter.write_line("\n".join(_summary_lines()))
