"""R2: the gate as a tool server. The command line of a session route starts it over standard input and output;
it serves one arm's tools on one moment through the same ``Gate`` the scripted loop uses (``Gate.turn``), with every
clock at T for each call, and writes each call's sizes, times and the hash of its answer to a private log that the
route reads after the session. It is the harness's own process: it clears its environment at its start (R9.4),
blocks sockets in itself, and answers ``initialize`` and ``tools/list`` from the definitions it was handed before it
opens the store, then checks them against its own gate at the first call.

    python -I -B gate_server.py SPEC

``SPEC`` is a private JSON file: ``root`` (the checkout), ``home`` (HOME and HERMES_HOME of the harness), ``folder``
(the moment), ``arm``, ``export`` and ``export_sha256`` (arm G), ``cap``, ``budget``, ``counter``, ``definitions``,
``log`` and ``queue``. The queue is where the route puts the calls the command line refused itself (a name not in
the list): the gate takes each one as the gate in the harness's process would (R10.6), counted, refused and charged
to the room, and logs that it took it. The log holds no text (R10.9): a listed tool's name, sizes, flags and hashes;
of a refused name only that it was not in the list."""

import json
import os
import sys
import threading
import time
from hashlib import sha256

KEEP = ("PATH", "LANG", "LC_ALL", "TMPDIR")  # with HOME and HERMES_HOME from the spec; nothing else (R9.4)
LIMIT_META = {"anthropic/maxResultSizeChars": 500_000}  # R9.5: the command line's preview never replaces an answer
PROTOCOL = "2025-06-18"


def clear_environment(home):
    for key in list(os.environ):
        if key not in KEEP:
            del os.environ[key]
    os.environ.update(HOME=home, HERMES_HOME=home)


def listed(definitions):
    """The tools as the server lists them: the gate's definitions, each with the larger answer limit."""
    return [{**definition, "_meta": {**definition.get("_meta", {}), **LIMIT_META}} for definition in definitions]


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


class Server:
    def __init__(self, spec):
        self.spec, self.gate, self.log_path = spec, None, spec["log"]
        self.lock, self.read = threading.RLock(), 0

    def log(self, entry):
        with open(os.open(self.log_path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600), "a", encoding="utf-8") as out:
            out.write(json.dumps(entry, sort_keys=True) + "\n")

    def open_gate(self):
        """The arm's gate on the moment, as the chain builds it; refused when its definitions are not the ones the
        session was given or when arm G's export is not the one the chain checked."""
        from hermes_lcm.mcp_reader import StoreReader

        from bench.instruments.memory_experiment import prompt, reader

        spec = self.spec
        moment = prompt.Moment.from_folder(spec["folder"])
        records = []
        if spec.get("export"):
            data = open(spec["export"], "rb").read()
            if sha256(data).hexdigest() != spec["export_sha256"]:
                raise RuntimeError("the export is not the one the chain checked")
            records = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
        store = StoreReader(moment.db, moment.home, config=moment.config(), environ={})
        gate = reader.Gate(spec["arm"], moment, store, records, cap=spec["cap"], budget=spec["budget"])
        if json.dumps(gate.definitions, sort_keys=True) != json.dumps(spec["definitions"], sort_keys=True):
            raise RuntimeError("the gate's tools are not the ones the session was given")
        return gate

    def call(self, name, arguments, queued=None):
        """One call through ``Gate.turn``; ``queued``: a call the command line refused itself, taken in its order."""
        from bench.instruments.memory_experiment import reader

        with self.lock:
            if queued is None:
                self.take()  # a call the command line refused before this one is taken first, as it came
            if self.gate is None:
                self.gate = self.open_gate()
            gate, started = self.gate, time.monotonic()
            listed = queued is None and name in gate.names()
            mark = {"queued": queued} if queued is not None else {}
            entry, stop = gate.turn(name, arguments if isinstance(arguments, dict) else {}, refuse=queued is not None)
            if stop:
                text = reader.NO_CALL if stop == "call limit" else reader.ROOM_UP
                self.log({"stop": stop, "listed": listed, "sha256": digest(text), **mark, **gate.counters()})
                return text, False
            # A refused call's answer reaches no one, nor its notice: the next answer served is the 20th call's,
            # which carries the newer notice (no call left) itself.
            notice = entry.get("notice")
            text = entry["result"] + (f"\n\n{notice}" if notice else "")
            self.log({**gate.log[-1], "listed": listed,
                      "elided": entry["name"] == reader.OMITTED, "notice": notice,
                      "sha256": digest(text), "full": gate.full, "used": gate.used, **mark,
                      "wall": round(time.monotonic() - started, 3), **gate.counters()})
            return text, bool(entry["refused"])

    def take(self):
        """The calls the command line refused itself, as the route queued them, each taken once and in order."""
        if not self.spec.get("queue"):
            return
        with self.lock:
            try:
                with open(self.spec["queue"], "rb") as stream:
                    stream.seek(self.read)
                    data = stream.read()
            except OSError:
                return
            for line in data.split(b"\n")[:-1]:  # only whole lines
                self.read += len(line) + 1
                if not line.strip():
                    continue
                item = json.loads(line)
                try:
                    self.call(item.get("name"), item.get("arguments") or {}, queued=item.get("n"))
                except Exception as error:  # noqa: BLE001
                    self.log({"stop": "gate error", "cause": type(error).__name__, "queued": item.get("n")})

    def watch(self):
        while True:
            self.take()
            time.sleep(0.02)

    def answer(self, message):
        method, ident = message.get("method"), message.get("id")
        if ident is None:  # a notification
            return None
        if method == "initialize":
            asked = (message.get("params") or {}).get("protocolVersion") or PROTOCOL
            result = {"protocolVersion": asked, "capabilities": {"tools": {}},
                      "serverInfo": {"name": "store", "version": "1"}}
        elif method == "tools/list":
            result = {"tools": listed(self.spec["definitions"])}
        elif method == "tools/call":
            params = message.get("params") or {}
            try:
                text, refused = self.call(params.get("name"), params.get("arguments") or {})
            except Exception as error:  # noqa: BLE001 - the session fails; the cause is a type name only
                self.log({"stop": "gate error", "cause": type(error).__name__})
                return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32603, "message": "the gate failed"}}
            result = {"content": [{"type": "text", "text": text}], "isError": refused}
        elif method == "ping":
            result = {}
        else:
            return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": "method not found"}}
        return {"jsonrpc": "2.0", "id": ident, "result": result}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    spec = json.loads(open(argv[0], encoding="utf-8").read())
    clear_environment(spec["home"])
    out = sys.stdout  # the protocol's channel; nothing else may write to it, and nothing goes to the error stream
    sys.stdout = sys.stderr = open(os.devnull, "w")
    os.umask(0o077)
    sys.path.insert(0, spec["root"])
    import logging

    logging.disable(logging.CRITICAL)
    from bench.instruments.exact_rerun_rehearsal.safety import SocketGuard
    from bench.instruments.history_card.run import load_cells

    SocketGuard().install()
    load_cells()
    from bench.instruments.memory_experiment.chain import fixed_counter

    server = Server(spec)
    server.log({"started": True, "environment": sorted(os.environ)})
    with fixed_counter(spec["counter"]):
        if spec.get("queue"):
            threading.Thread(target=server.watch, daemon=True).start()
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                message = json.loads(line)
            except ValueError:
                continue
            reply = server.answer(message)
            if reply is not None:
                out.write(json.dumps(reply) + "\n")
                out.flush()
        server.take()  # the command line has closed the channel: what the route queued is taken before the end
    return 0


if __name__ == "__main__":
    sys.exit(main())
