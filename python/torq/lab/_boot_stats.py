# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""
Sample how the emulated boards boot, to find out why a boot is sometimes slow.

While `torq-lab emulator start` waits for the boards, boot-stats.log in the log directory gets one
line per board every second:

- host_s: host time since the start, guest_s: time of the last kernel message in the board's serial
  log (they stop once systemd runs). With --fast-sleep (icount sleep=off), guest time jumps to the
  next timer whenever the guest waits for the host, so a guest_s that jumps ahead means the guest
  waited, e.g. for its disk.
- qemu_cpu_s: CPU time of QEMU; qemu_read_mib: what QEMU read from storage (page cache misses);
  qemu_rchar_mib: everything it read, page cache included (Linux only).
- io_*_pct, cpu_some_pct: host pressure (share of the last 10 s that tasks stalled on I/O or CPU);
  mem_available_mib, cached_mib: host memory and page cache; cpu_throttled_s: time the container
  was throttled by its CPU quota (Linux only).

Comment lines give how much of the guest disk image was in the page cache at the start (before
`start` reads it, with --fast-sleep) and at the end, how long that read and the hash of the
emulator files took, and the guest uptime of each board when it was ready.
"""

import ctypes
import mmap
import os
import re
import sys
import threading
import time
from pathlib import Path

COLUMNS = (
    "host_s", "board", "pid", "guest_s", "qemu_cpu_s", "qemu_read_mib", "qemu_rchar_mib",
    "io_some_pct", "io_full_pct", "cpu_some_pct", "mem_available_mib", "cached_mib", "cpu_throttled_s",
)
_KERNEL_TIME = re.compile(rb"^\[ *([0-9]+\.[0-9]+)\]", re.MULTILINE)
_MIB = 1 << 20
# mincore() byte -> 1 if the page is resident (bit 0; macOS also sets other bits)
_RESIDENT = bytes(byte & 1 for byte in range(256))


def _read(path):
    try:
        return Path(path).read_text()
    except OSError:
        return None


def guest_time(log):
    """The time of the last kernel message in a serial log, in seconds of guest time."""
    try:
        stamps = _KERNEL_TIME.findall(Path(log).read_bytes())
    except OSError:
        return None
    return float(stamps[-1]) if stamps else None


def _process(pid):
    """CPU time (s), storage reads and all reads (MiB) of a process, from /proc."""
    stat, io = _read(f"/proc/{pid}/stat"), _read(f"/proc/{pid}/io")
    if stat is None or io is None:
        return None, None, None
    # the fields after the command name start at field 3; utime and stime are fields 14 and 15
    fields = stat.rpartition(")")[2].split()
    counters = dict(line.split(": ") for line in io.splitlines())
    return ((int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK"),
            int(counters["read_bytes"]) / _MIB, int(counters["rchar"]) / _MIB)


def _pressure(resource):
    """The avg10 of the "some" and "full" lines of /proc/pressure/<resource>."""
    text = _read(f"/proc/pressure/{resource}") or ""
    return {line.split()[0]: float(line.split()[1].partition("=")[2]) for line in text.splitlines()}


def _host():
    """The host columns of a sample."""
    io, cpu = _pressure("io"), _pressure("cpu")
    memory = dict(line.split(":", 1) for line in (_read("/proc/meminfo") or "").splitlines())
    available, page_cache = (int(memory[name].split()[0]) / 1024 if name in memory else None
                             for name in ("MemAvailable", "Cached"))
    cgroup = dict(line.split() for line in (_read("/sys/fs/cgroup/cpu.stat") or "").splitlines())
    throttled = int(cgroup["throttled_usec"]) / 1e6 if "throttled_usec" in cgroup else None
    return io.get("some"), io.get("full"), cpu.get("some"), available, page_cache, throttled


def _resident(path, size):
    """The bytes of a file in the page cache: mincore() on a read-only mapping of the whole file."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                          ctypes.c_int64)
    libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    libc.munmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    with open(path, "rb") as stream:
        address = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, stream.fileno(), 0)
    if address in (None, ctypes.c_void_p(-1).value):
        raise OSError(ctypes.get_errno(), "mmap failed")
    try:
        pages = (ctypes.c_ubyte * -(-size // mmap.PAGESIZE))()
        if libc.mincore(ctypes.c_void_p(address), size, pages):
            raise OSError(ctypes.get_errno(), "mincore failed")
        return bytes(pages).translate(_RESIDENT).count(1) * mmap.PAGESIZE
    finally:
        libc.munmap(ctypes.c_void_p(address), size)


def cached(path):
    """How much of a file is in the page cache, as "<cached> of <size> MiB"."""
    try:
        status = os.stat(path)
        # Linux reports every page of a file the caller doesn't own and can't write as resident
        if os.geteuid() not in (0, status.st_uid) and not os.access(path, os.W_OK):
            return "unknown (the file isn't ours and isn't writable)"
        resident = _resident(path, status.st_size) if status.st_size else 0
    except OSError as error:
        return f"unknown ({error})"
    return f"{resident / _MIB:.0f} of {status.st_size / _MIB:.0f} MiB"


def _format(value):
    if value is None:
        return "-"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


class Sampler:
    """
    Writes boot-stats.log from start() to stop(). It reads the boards each second: objects with
    the index, process and log of a board, so a board started again is sampled with its new QEMU.
    """

    def __init__(self, path, boards, disk, interval=1.0):
        self._path, self._boards, self._disk, self._interval = path, boards, disk, interval
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self._start = time.monotonic()

    def start(self):
        try:
            self._out = self._path.open("w")
            runner = os.environ.get("RUNNER_NAME", os.uname().nodename)
            self._out.write(f"# runner {runner}, {os.cpu_count()} CPUs, load {os.getloadavg()[0]:.2f}\n"
                            f"# {self._disk.name} in the page cache at the start: {cached(self._disk)}\n"
                            + "\t".join(COLUMNS) + "\n")
            self._out.flush()
        except OSError as error:
            print(f"warning: no boot statistics: {error}", file=sys.stderr)
            return
        self._start = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="boot-stats", daemon=True)
        self._thread.start()

    def stop(self):
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join()
        self.note(f"{self._disk.name} in the page cache at the end: {cached(self._disk)}")
        self._thread = None
        self._out.close()

    def note(self, text):
        """Adds a comment line with the host time, e.g. when a board is ready."""
        if self._thread is None:
            return
        try:
            with self._lock:
                self._out.write(f"# at {time.monotonic() - self._start:.2f} s: {text}\n")
                self._out.flush()
        except OSError as error:
            print(f"warning: boot statistics incomplete: {error}", file=sys.stderr)

    def sample(self):
        """One line per board, from /proc and the serial logs."""
        host_s = time.monotonic() - self._start
        host = _host()
        rows = []
        for board in list(self._boards):
            pid = board.process.pid if board.process else None
            row = (host_s, board.index, pid, guest_time(board.log), *_process(pid), *host)
            rows.append("\t".join(map(_format, row)) + "\n")
        with self._lock:
            self._out.writelines(rows)
            self._out.flush()

    def _run(self):
        try:
            while not self._stop.wait(self._interval):
                self.sample()
        except (OSError, ValueError, KeyError, IndexError) as error:
            print(f"warning: boot statistics stopped: {error!r}", file=sys.stderr)
