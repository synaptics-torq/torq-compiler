"""
The tools the tests run: where the IREE and torq binaries are, and how they are run (the process
group is killed on a timeout or an interrupt).

It is separate from iree.py so that the compile fixtures (torq_compile.py) don't import the code
that runs the models: the code a fixture imports is part of the version of its results (see
versioned_fixtures._get_code_salt).
"""

import os
import shutil
import signal
import subprocess
from pathlib import Path

TOPDIR = Path(__file__).parent.parent.parent.parent

BUILD_DIR = Path(os.environ.get('IREE_BUILD_DIR', str(TOPDIR.parent / 'iree-build')))


class CommandFailedError(subprocess.CalledProcessError):
    """CalledProcessError whose str() appends the captured output tail, so the
    failure's own message is visible in the pytest traceback under any
    --show-capture setting (plain prints can be hidden by --show-capture=no)."""

    def __str__(self):
        msg = super().__str__()
        if self.output:
            text = self.output if isinstance(self.output, str) else self.output.decode("utf-8", errors="replace")
            msg += "\n----- last lines of command output -----\n" + text
        return msg


class CommandTimeoutError(subprocess.TimeoutExpired):
    """TimeoutExpired whose str() appends the captured output tail and the
    stuck process's state dump."""

    def __str__(self):
        msg = super().__str__()
        if self.output:
            text = self.output if isinstance(self.output, str) else self.output.decode("utf-8", errors="replace")
            msg += "\n----- last lines of command output -----\n" + text
        if self.stderr:
            text = self.stderr if isinstance(self.stderr, str) else self.stderr.decode("utf-8", errors="replace")
            msg += "\n----- stuck process state -----\n" + text
        return msg


def _collect_stuck_process_diagnostics(proc):
    """Best-effort state dump of a timed-out process and its children, returned
    as text (pure /proc reads: ptrace/gdb is blocked by yama scope for
    non-ancestors)."""

    import glob

    lines = []

    def dump_status(pid):
        try:
            with open(f"/proc/{pid}/cmdline") as f:
                lines.append(f"pid {pid}: {f.read().replace(chr(0), ' ').strip()}")
            with open(f"/proc/{pid}/status") as f:
                lines.extend("  " + l.strip() for l in f if l.startswith(("State:", "Threads:", "VmRSS:")))
            for task in glob.glob(f"/proc/{pid}/task/*"):
                tid = task.rsplit("/", 1)[1]
                state, wchan = "?", "?"
                try:
                    with open(f"{task}/stat") as f:
                        state = f.read().rsplit(")", 1)[1].split()[0]
                except Exception:
                    pass
                try:
                    with open(f"{task}/wchan") as f:
                        wchan = f.read().strip()
                except Exception:
                    pass
                lines.append(f"  tid {tid}: state={state} wchan={wchan}")
        except Exception:
            pass

    pids = {proc.pid}
    try:
        for stat_path in glob.glob("/proc/[0-9]*/stat"):
            with open(stat_path) as f:
                fields = f.read().rsplit(")", 1)[1].split()
            if int(fields[1]) == proc.pid:  # ppid -> direct children
                pids.add(int(stat_path.split("/")[2]))
    except Exception:
        pass
    for pid in sorted(pids):
        dump_status(pid)
    return "\n".join(lines)


def _kill_group(proc, reap_timeout=10):
    """SIGKILL proc's process group and reap proc. A process stuck in the kernel
    (e.g. in the NPU driver) dies only when it leaves it: don't block on it,
    subprocess reaps it later."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=reap_timeout)
    except subprocess.TimeoutExpired:
        pass


def _run_with_group_kill(*popenargs, timeout=None, error_tail_lines=None, **kwargs):
    """Like subprocess.check_call, but kills the process group on timeout or interrupt so
    helpers spawned by the tool (e.g. the qemu CSS simulator) do not outlive it.

    With error_tail_lines, the command's stdout/stderr is captured to a temp
    file; on timeout or non-zero exit the raised exception's message includes
    the last lines (and, on timeout, the stuck process's state), so a CI
    failure shows its own cause in the traceback under any capture setting."""

    import tempfile

    output_file = None
    if error_tail_lines is not None:
        output_file = tempfile.NamedTemporaryFile(mode="w+b", prefix="torq-cmd-", delete=False)
        kwargs["stdout"] = output_file
        kwargs["stderr"] = subprocess.STDOUT

    proc = None
    # Set once the process group is gone; any other exit (Ctrl+C, SIGTERM,
    # pytest-timeout, ...) kills the group in the finally block.
    done = False
    try:
        proc = subprocess.Popen(*popenargs, start_new_session=True, **kwargs)
        # The tool runs in its own session, so it never gets the SIGINT:
        # don't let Popen.wait() wait 0.25 s for it to exit on Ctrl+C.
        proc._sigint_wait_secs = 0
        failure = None
        try:
            retcode = proc.wait(timeout=timeout)
            done = True
            if retcode:
                failure = CommandFailedError(retcode, popenargs[0])
        except subprocess.TimeoutExpired:
            diagnostics = _collect_stuck_process_diagnostics(proc)
            _kill_group(proc)
            done = True
            failure = CommandTimeoutError(popenargs[0], timeout, stderr=diagnostics)

        if failure is not None and output_file is not None:
            try:
                output_file.flush()
                with open(output_file.name, "rb") as f:
                    lines = f.read().decode("utf-8", errors="replace").splitlines()
                failure.output = "\n".join(lines[-error_tail_lines:])
            except Exception:
                pass
        if failure is not None:
            raise failure
    finally:
        if proc is not None and not done:
            _kill_group(proc)
        if output_file is not None:
            output_file.close()
            try:
                os.unlink(output_file.name)
            except OSError:
                pass


def _find_iree_tool(env_var, tool_name):
    """Find IREE tool binary, checking environment variable first, then BUILD_DIR fallback."""

    # Check environment variable first
    env_path = os.getenv(env_var)
    if env_path:
        return env_path
    
    # Fall back to BUILD_DIR based path
    fallback_paths = [BUILD_DIR / 'third_party/iree/tools' / tool_name,
                      BUILD_DIR / 'runtime/tools' / tool_name,
                      BUILD_DIR / 'compiler/tools' / tool_name]
    for path in fallback_paths:
        if path.exists():
            return str(path)

    # Check if tool is in the path
    tool_path = shutil.which(tool_name)
    if tool_path:
        return tool_path

    raise FileNotFoundError(f"Could not find {tool_name}.")
