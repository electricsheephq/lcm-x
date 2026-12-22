"""The system's network block, proven with native connections: they succeed without it and fail with it."""

import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest

from bench.instruments.memory_experiment import os_network

ROOT = Path(__file__).parents[4]
mac = pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is macOS only")
LISTEN = ("import socket, sys\ns = socket.socket()\ns.bind(('127.0.0.1', 0))\ns.listen()\n"
          "print(s.getsockname()[1], flush=True)\nsys.stdin.read()")
CONNECT = "import sys\nfrom bench.instruments.memory_experiment import os_network as n\nprint(n.connect(int(sys.argv[1])))"
ENTER = ("import sys\nfrom bench.instruments.memory_experiment import os_network as n\nn.enter()\n"
         "print(n.connect(int(sys.argv[1])), sys.argv[2], sys.flags.dont_write_bytecode)")


def python(*args, before=(), **env):
    env = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], "PYTHONPATH": str(ROOT), **env}
    return subprocess.run([*before, sys.executable, "-B", *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)


@pytest.fixture
def port():
    # In a process of its own: a SocketGuard that another test installed here stays for good.
    with subprocess.Popen([sys.executable, "-c", LISTEN], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        yield p.stdout.readline().strip()
        p.stdin.close()


def test_a_native_connection_succeeds_without_the_block(port):
    assert python("-c", CONNECT, port).stdout == "0\n"


@mac
def test_the_same_connection_fails_with_the_block(port):
    assert python("-c", CONNECT, port, before=os_network.SANDBOX).stdout == f"{errno.EPERM}\n"


@mac
def test_a_command_starts_again_behind_the_block_with_its_arguments(port):
    p = python("-c", ENTER, port, "two words")
    assert (p.stdout, p.returncode) == (f"{errno.EPERM} two words 1\n", 0), p.stderr


@mac
def test_no_second_start_when_the_block_does_not_hold(port):
    p = python("-c", ENTER, port, "x", **{os_network.ENTERED: "1"})
    assert p.returncode and not p.stdout and "the system did not deny the network" in p.stderr


@mac
def test_a_narrower_block_is_not_taken_for_this_one(port):
    narrow = ("/usr/bin/sandbox-exec", "-p", '(version 1)(allow default)(deny network-outbound (remote ip "localhost:9"))')
    probe = CONNECT + "\nprint(n.connect(), n.denied())"
    assert python("-c", probe, port, before=narrow).stdout == f"0\n{errno.EPERM} False\n"
    p = python("-c", ENTER, port, "x", before=narrow)
    assert p.returncode and not p.stdout  # the system allows no second sandbox: it stops, and nothing was loaded
