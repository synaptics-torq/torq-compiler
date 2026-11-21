# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Attach a terminal directly to QEMU's Unix serial socket."""

import fcntl
import os
import select
import socket
import stat
import sys
import tempfile
import termios
import tty
from pathlib import Path


_CHUNK = 4096
_DETACH = b"\x1d"  # Ctrl+]


def socket_path(log_dir, instance, *, create=False):
    directory = log_dir / ".serial"
    if create:
        directory.mkdir(mode=0o700, exist_ok=True)
    state = directory.lstat()
    if not stat.S_ISDIR(state.st_mode) or state.st_uid != os.getuid() or state.st_mode & 0o077:
        raise RuntimeError(f"Serial socket directory must be private and owned by the current user: {directory}")
    return directory / f"{instance}.sock"


def _connect(connection, address):
    if len(os.fsencode(address)) < 104:
        connection.connect(str(address))
        return
    # Unix sockets limit the supplied pathname, not the symlink's target.
    with tempfile.TemporaryDirectory(prefix="torq-serial-", dir="/tmp") as directory:
        alias = Path(directory) / "d"
        alias.symlink_to(address.parent.resolve(), target_is_directory=True)
        connection.connect(str(alias / address.name))


def unavailable(instance):
    return RuntimeError(f"No serial console for emulator {instance}; use an image with a serial-capable run.sh and restart")


def attach(address, instance):
    if not address.is_socket():
        raise unavailable(instance)
    if not sys.stdin.isatty():
        raise RuntimeError("The serial console requires an interactive terminal")
    with address.with_suffix(".lock").open("a") as lock, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        # QEMU queues later connections instead of rejecting them while a client is attached.
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A serial console is already attached to emulator {instance}") from exc
        try:
            _connect(connection, address)
        except (FileNotFoundError, ConnectionRefusedError) as exc:
            raise unavailable(instance) from exc

        stdin = sys.stdin.fileno()
        attrs = termios.tcgetattr(stdin)
        try:
            tty.setraw(stdin)
            print(f"Connected to emulator {instance} serial console. Press Enter for a prompt; Ctrl+] to detach.",
                  end="\r\n", file=sys.stderr, flush=True)
            while True:
                readable, _, _ = select.select([stdin, connection], [], [])
                if connection in readable:
                    data = connection.recv(_CHUNK)
                    if not data:
                        break
                    sys.stdout.buffer.write(data)
                    sys.stdout.buffer.flush()
                if stdin in readable:
                    data = os.read(stdin, _CHUNK)
                    if not data:
                        break
                    data, detach, _ = data.partition(_DETACH)
                    if data:
                        connection.sendall(data)
                    if detach:
                        break
        finally:
            termios.tcsetattr(stdin, termios.TCSADRAIN, attrs)
            print("\nSerial console disconnected.", file=sys.stderr, flush=True)
