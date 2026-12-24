"""R2: the gate as a tool server. The command line of a session route starts it over standard input and output;
it serves one arm's tools on one moment through the same ``Gate`` the scripted loop uses (``Gate.turn``), with every
clock at T for each call, and writes each call's sizes, times and the hash of its answer to a private log that the
route reads after the session. It is the harness's own process: it clears its environment at its start (R9.4),
blocks sockets in itself, and answers ``initialize`` and ``tools/list`` from the definitions it was handed before it
opens the store, then checks them against its own gate at the first call.

    python -I -B gate_server.py SPEC

``SPEC`` is a private JSON file: ``root`` (the checkout), ``home`` (HOME and HERMES_HOME of the harness), ``folder``
(the moment), ``arm``, ``export`` and ``export_sha256`` (arm G), ``vectors`` (set-up V: the local model's folder and
the checksums of its files; ``meaning``), ``cap``, ``budget``, ``counter``, ``definitions``, and ``log``. The log holds no text (R10.9): a listed tool's name, the call's id as the command line gives it, sizes,
flags and hashes; of a refused name only that it was not in the list. It is created new with mode 600 (a log that is
already there stops the server) and only appended to."""

import json
import os
import re
import socket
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


def records_of(text):
    """One line of the export, up to its newline byte, as records: the one document the writer wrote there, kept whole
    whatever its strings hold (U+0085, U+2028 and U+2029, written raw, end no record); a line that is not one
    document is read as before, at every line end ``str.splitlines`` knows (the writer never makes one)."""
    try:
        return [json.loads(text)]
    except ValueError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def export_records(path, expected):
    """Arm G's export, read one line of bytes at a time (never the whole file at once), records split at the newline
    byte only: the hash covers the very bytes parsed and is checked before any record is used or a parse error is
    raised."""
    digest, records, failed = sha256(), [], None
    with open(path, "rb") as stream:
        for raw in stream:
            digest.update(raw)
            try:
                if not failed and (text := raw.decode("utf-8")).strip():
                    records += records_of(text)
            except Exception as error:  # noqa: BLE001 - raised after the hash check, as before
                failed = error
    if digest.hexdigest() != expected:
        raise RuntimeError("the export is not the one the chain checked")
    if failed:
        raise failed
    return records


def listed(definitions):
    """The tools as the server lists them: the gate's definitions, each with the larger answer limit."""
    return [{**definition, "_meta": {**definition.get("_meta", {}), **LIMIT_META}} for definition in definitions]


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


TOOL_USE_ID = "claudecode/toolUseId"  # where the command line puts the model's id of the call


def plain_id(value):
    """The call's id as the log may hold it: a plain id (letters, digits, underscore, up to 64), "invalid id" for
    anything else the command line sent, None when it sent none. No text of a call reaches the log (R10.9)."""
    if value is None:
        return None
    return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_]{1,64}", value) else "invalid id"


class Server:
    def __init__(self, spec):
        self.spec, self.gate, self.log_path = spec, None, spec["log"]
        self.loading, self.writing = None, threading.Lock()  # set-up V: the model, loaded beside the first answers
        descriptor = os.open(self.log_path, os.O_CREAT | os.O_EXCL | os.O_APPEND | os.O_WRONLY, 0o600)
        os.fchmod(descriptor, 0o600)
        self.out = open(descriptor, "a", encoding="utf-8")  # new, never one that was there (R11.6)

    def log(self, entry):
        with self.writing:
            self.out.write(json.dumps(entry, sort_keys=True) + "\n")
            self.out.flush()

    def open_gate(self):
        """The arm's gate on the moment, as the chain builds it; refused when its definitions are not the ones the
        session was given or when arm G's export is not the one the chain checked."""
        from hermes_lcm.mcp_reader import StoreReader

        from bench.instruments.memory_experiment import prompt, reader

        spec = self.spec
        moment = prompt.Moment.from_folder(spec["folder"])
        records = export_records(spec["export"], spec["export_sha256"]) if spec.get("export") else []
        store = self.loading.wait() if self.loading else \
            StoreReader(moment.db, moment.home, config=moment.config(), environ={})
        gate = reader.Gate(spec["arm"], moment, store, records, cap=spec["cap"], budget=spec["budget"])
        if json.dumps(gate.definitions, sort_keys=True) != json.dumps(spec["definitions"], sort_keys=True):
            raise RuntimeError("the gate's tools are not the ones the session was given")
        return gate

    def call(self, name, arguments, call_id=None):
        """One call through ``Gate.turn``; ``call_id`` is the model's id for the call, as the command line sends it,
        logged with every entry the call makes (a stop at the limit or the room included) so that the route can match
        each entry to its call (R11.2)."""
        from bench.instruments.memory_experiment import reader

        if self.gate is None:
            self.gate = self.open_gate()
        gate, started = self.gate, time.monotonic()
        listed = name in gate.names()
        entry, stop = gate.turn(name, arguments if isinstance(arguments, dict) else {})
        if gate.without:
            from bench.instruments.memory_experiment.meaning import NoVectors

            raise NoVectors
        if stop:
            text = reader.NO_CALL if stop == "call limit" else reader.ROOM_UP
            self.log({"stop": stop, "listed": listed, "tool": name if listed else None, "call": call_id,
                      "sha256": digest(text), **gate.counters()})
            return text, False
        text = entry["result"] + (f"\n\n{entry['notice']}" if "notice" in entry else "")
        self.log({**gate.log[-1], "listed": listed, "call": call_id, "elided": entry["name"] == reader.OMITTED,
                  "notice": entry.get("notice"), "sha256": digest(text), "full": gate.full, "used": gate.used,
                  "wall": round(time.monotonic() - started, 3), **gate.counters()})
        return text, bool(entry["refused"])

    def answer(self, message):
        if not isinstance(message, dict):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}}
        method, ident = message.get("method"), message.get("id")
        if ident is None:  # a notification, including malformed method parameters
            return None
        if "params" in message and not isinstance(message["params"], dict):
            return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32602, "message": "invalid params"}}
        if method == "initialize":
            asked = (message.get("params") or {}).get("protocolVersion") or PROTOCOL
            result = {"protocolVersion": asked, "capabilities": {"tools": {}},
                      "serverInfo": {"name": "store", "version": "1"}}
        elif method == "tools/list":
            result = {"tools": listed(self.spec["definitions"])}
        elif method == "tools/call":
            params = message.get("params") or {}
            meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
            call_id, name = plain_id(meta.get(TOOL_USE_ID)), params.get("name")
            try:
                text, refused = self.call(name, params.get("arguments") or {}, call_id)
            except Exception as error:  # noqa: BLE001 - the session fails; the cause is a type name only
                given = name in [d["name"] for d in self.spec["definitions"]]
                self.log({"stop": "gate error", "cause": type(error).__name__, "call": call_id,
                          "tool": name if given else None,
                          **({"without_vectors": 1} if type(error).__name__ == "NoVectors" else {})})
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
    kept, vectors = {}, spec.get("vectors")
    if vectors:  # set-up V: before anything else, for this starts the process again
        sys.path.insert(0, spec["root"])
        from bench.instruments.memory_experiment import meaning

        if not spec.get("only_load"):
            meaning.outlast()
        kept = {**meaning.block_network(), **meaning.environment(vectors["folder"])}
        socket.has_ipv6 = False  # the model's library opens a socket at import only to look for it
    clear_environment(spec["home"])
    os.environ.update(kept)
    out = sys.stdout  # the protocol's channel; nothing else may write to it, and nothing goes to the error stream
    sys.stdout = sys.stderr = open(os.devnull, "w")
    os.umask(0o077)
    if not vectors:
        sys.path.insert(0, spec["root"])
    import logging

    logging.disable(logging.CRITICAL)
    from bench.instruments.exact_rerun_rehearsal.safety import SocketGuard
    from bench.instruments.history_card.run import load_cells
    from bench.instruments.memory_experiment.asof import temp_in_memory

    SocketGuard().install()
    temp_in_memory()  # before the product is loaded and before the store is opened: no temp folder is used
    load_cells()
    from bench.instruments.memory_experiment.chain import fixed_counter

    server = Server(spec)
    server.log({"started": True, "environment": sorted(os.environ)})
    with fixed_counter(spec["counter"]):
        if vectors:
            server.loading = meaning.Loading(spec, server.log)
            server.loading.thread.start()
            if spec.get("only_load"):  # the run's one start before its first session
                server.loading.thread.join()
                return int(server.loading.store is None)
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
    if vectors:
        server.loading.end()
        os._exit(0)  # a load that did not end in its time is not waited for
    return 0


if __name__ == "__main__":
    sys.exit(main())
