"""The operating system's own network block, for commands that load native libraries.

SocketGuard sees what Python opens. A native library opens its own connections, and only the system can refuse those.
"""

import ctypes
import errno
import os
import socket
import sys

from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

SANDBOX = ("/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)(deny network*)")
ENTERED = "LCM_BENCH_NETWORK_DENIED"


def connect(port=9):
    """The error number of one native connection to this machine, 0 for none. Python's own socket is not used."""
    libc = ctypes.CDLL(None, use_errno=True)
    address = port.to_bytes(2, "big") + socket.inet_aton("127.0.0.1") + bytes(8)
    family = bytes((16, socket.AF_INET)) if sys.platform == "darwin" else int(socket.AF_INET).to_bytes(2, sys.byteorder)
    handle = libc.socket(int(socket.AF_INET), int(socket.SOCK_STREAM), 0)
    if handle < 0:
        return ctypes.get_errno()
    try:
        return ctypes.get_errno() if libc.connect(handle, family + address, 16) else 0
    finally:
        libc.close(handle)


def denied():
    return connect() == errno.EPERM


def enter():
    """On macOS, start this command again where the system denies every connection. Workers inherit that."""
    if sys.platform != "darwin" or denied():
        return
    if os.environ.get(ENTERED):
        raise RehearsalError("the system did not deny the network")
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(SANDBOX[0], [*SANDBOX, sys.executable, *sys.orig_argv[1:]], {**os.environ, ENTERED: "1"})
