"""Set-up S: arm A's evidence with no tool and no mention of one that the product wrote; a tried call is no failure."""

import ast
import json
import re
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.instruments.memory_experiment import asof, bare, chain, claude_route, clock, fixture, marks, prompt, reader
from bench.instruments.memory_experiment.tests import test_route as fixtures
from bench.instruments.memory_experiment.tests.test_route import records_of, session_of

built = fixtures.built
places = fixtures.places
PRODUCT = Path(__file__).resolve().parents[4]
TOPICS = "costs of the pier; times of the late boats"


def product_texts(ref):
    """Each hint as the product itself writes it into a prompt, beside what S may still show of it."""
    from hermes_lcm import escalation, externalize, survival_codec, survival_fit

    payload = {"kind": "tool_result", "tool_name": "web_fetch", "tool_call_id": "c1", "content_chars": 9,
               "content_bytes": 9, "ref": ref, "role": "user"}
    stub = externalize._build_externalized_placeholder(payload)
    raw = externalize._build_externalized_placeholder({**payload, "kind": "raw_payload"}, content="Blue pier. " * 60)
    assert "lcm_expand(" in stub and "lcm_expand(" in raw
    projected = survival_codec.projected_fields({"role": "user", "store_id": 5, "content": "word " * 900}, 900, 1200, 600)
    ranges = survival_fit._NOTICE_RANGES.format(n=9, first=1, last=9, calls=(
        "lcm_load_session(session_id='s', after_store_id=0); and 2 earlier ranges (store ids 1..4); lcm_grep reaches them"))
    return {"stub": stub, "raw": raw, "projected": projected["content"],
            "notice": survival_fit._NOTICE.format(n=9, first=1, last=9), "ranges": ranges,
            "warning": survival_fit._WARNING_FITTED.format(n=9), "emergency": survival_fit._WARNING.format(n=9),
            "truncated": escalation._L3_TRUNCATION_MARKER}


@pytest.fixture(scope="module")
def shown(tmp_path_factory):
    """One conversation whose summaries and newest messages hold every hint, as A and as S show it."""
    from hermes_lcm.externalize import maybe_externalize_payload

    base = tmp_path_factory.mktemp("bare")
    quote = "I typed lcm_grep myself and wrote [Expand] on the wall."
    hit = json.dumps({"hits": [{"store_id": 4, "excerpt": "The pier costs 40.", "expand_hint": "lcm_expand(store_id=4)"},
                               {"expand_hint": 'lcm_expand(node_id=1, session_id="s")', "excerpt": "Boats at nine."}],
                      "shortened_sections_note": "Open shortened sections with lcm_expand(node_id=..., session_id=...)."})
    with fixture.Clock() as clock_, ExitStack() as stack:
        w = fixture.Writer(base / "store.sqlite3", base / "home", clock_, stack)
        saved = maybe_externalize_payload("Blue pier report. " * 30, kind="raw_payload", role="user", session_id="s",
                                          config=w.cfg, hermes_home=w.home, force=True)["path"].name
        texts = product_texts(saved)
        rows = [w.say("s", "c", "user" if i % 2 == 0 else "assistant", f"Pier note {i}.") for i in range(6)]
        w.summarize("s", rows[:2], f"The pier costs 40.\nExpand for details about: {TOPICS}")
        w.summarize("s", rows[2:4], "Boats leave at nine." + texts["truncated"] + "Boats return at ten.")
        w.summarize("s", rows[4:6], "Filtered replies.\n[Expand for details: ignored-dependent reply]")
        for name in ("projected", "notice", "ranges", "warning", "emergency", "raw"):
            w.say("s", "c", "user", f"{name}: {texts[name]}")
        w.say("s", "c", "assistant", "Let me look.", tool_calls=[
            {"id": call, "type": "function", "function": {"name": name, "arguments": '{"query": "pier"}'}}
            for call, name in (("call-1", "lcm_recall"), ("call-2", "web_fetch"))])
        w.say("s", "c", "tool", hit, tool_call_id="call-1", tool_name="lcm_recall")
        w.say("s", "c", "tool", texts["stub"], tool_call_id="call-2", tool_name="web_fetch")
        w.say("s", "c", "user", quote)
        turn = w.say("s", "c", "user", "What does the pier cost?")
    asof.build(base / "store.sqlite3", base / "home" / asof.PAYLOADS, turn, base / "m")
    moment = prompt.Moment.from_folder(base / "m")
    with clock.at(moment.t_time), moment:
        found = prompt.evidence(moment, {"question": "What does the pier cost?"},
                                {arm: reader.Gate(arm, moment).definitions for arm in prompt.ARMS})
        got = {arm: prompt.render(moment, found, arm, {}, reader.Gate(arm, moment).definitions) for arm in ("A", "S")}
        control = prompt.control(moment.t_time, "S", [])
    return SimpleNamespace(a=got["A"], s=got["S"], control=control, quote=quote, ref=saved, found=found, moment=moment)


def test_no_tool_name_and_no_hint_of_the_product_is_left(shown):
    from hermes_lcm.tool_registry import TOOL_REGISTRY

    whole = (shown.s.system + "\n" + shown.s.user).replace(shown.quote, "")
    names = [spec.name for spec in TOOL_REGISTRY]
    assert "lcm_expand" in names and all(name not in whole for name in names) and "lcm_" not in whole
    assert not re.search(r"(?i)expand|use a tool|which tools|tools:|tool\(|reach the|read it with|returns it", whole)
    in_a = shown.a.system + shown.a.user  # the precondition: A holds each of them
    assert all(word in in_a for word in ("lcm_expand(", "lcm_grep", "lcm_load_session", "lcm_recall", "Use a tool",
                                         "[Expand for details: ", "Expand for details about:", "expand_hint"))
    assert shown.s.tools == [] and shown.a.tools and shown.control.tools == []
    assert not re.search(r"(?i)lcm_|a tool|which tools|tools:", shown.control.system + shown.control.user)
    assert bare.left(shown.s.system + shown.s.user) == 1  # the person's own word, counted
    assert shown.quote in shown.s.user


@pytest.mark.parametrize("name", ["lcm_memory", "lcm_query_state", "lcm_retrieve"])
def test_an_old_chat_can_hold_calls_of_removed_tools(name):
    for form in (name, f"mcp_memory_{name}", f"mcp__lcm-x__{name}"):
        assert bare.names().fullmatch(form)
        assert bare.tool_name(form) == "tool"


def test_the_rest_of_the_prompt_is_As_word_for_word(shown):
    """S only cuts: every word of its summaries and newest messages stands in A's in the same order, and what is cut
    is a hint, never a date, a topic or a word of a message."""
    from difflib import SequenceMatcher

    for part in ("summaries", "tail"):
        a, s = (shown_.sections[part].replace("[", "[ ").split() for shown_ in (shown.a, shown.s))
        cut = [" ".join(a[i:j]) + " -> " + " ".join(s[k:m]) for tag, i, j, k, m in
               SequenceMatcher(None, a, s, autojunk=False).get_opcodes() if tag != "equal"]
        assert cut and all(re.search(r"(?i)lcm_|expand", text) for text in cut), cut
    a, s = shown.a.sections, shown.s.sections
    assert re.findall(r"^Covers: .*$", s["summaries"], re.M) == re.findall(r"^Covers: .*$", a["summaries"], re.M) != []
    assert s["summaries"].count(TOPICS) == a["summaries"].count(TOPICS) > 0
    for text in ("The pier costs 40.", "Boats return at ten.", "Boats at nine.", f"ref={shown.ref}]", '{"query": "pier"}',
                 "call call-1", "tool result (web_fetch, call call-2)", "ignored-dependent reply"):
        assert text in s["summaries"] + s["tail"], text
    assert s["question"] == a["question"] and s["extra"] == a["extra"] == ""
    assert s["system"] == prompt.system_text(shown.moment.t_time, prompt.SETUPS["S"])
    assert prompt.TODAY.format(date=prompt.day_of(shown.moment.t_time)) in s["system"]
    assert shown.s.tokens() < shown.a.tokens()


# Pieces of survival_fit's notice, looked at as one text in ``product_texts``.
PIECES = ("; read with lcm_load_session, ", "; and {count} earlier ranges", "next_cursor, and ")


def cut_all(text):
    """Every rule at once; a piece of a stub or a notice stands behind the opening that binds a message's rules."""
    for opening in ("[Externalized ", "[LCM survival fit: "):
        text = bare._cut(opening + text, bare.SUMMARY_CUTS + bare.SYSTEM_CUTS + bare.MESSAGE_CUTS)
    return text


def test_a_new_hint_in_a_module_that_writes_prompts_is_seen():
    """Each text constant of those modules that names a tool of the product is one S cuts, or a known other use."""
    seen = 0
    for name in ("summary_prefix", "externalize", "survival_codec", "survival_fit", "escalation", "compaction"):
        tree = ast.parse((PRODUCT / f"{name}.py").read_text(encoding="utf-8"))
        docs = {id(node.body[0].value) for node in ast.walk(tree)
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and node.body
                and isinstance(node.body[0], ast.Expr)}
        docs |= {id(part) for node in ast.walk(tree) if isinstance(node, ast.JoinedStr) for part in ast.walk(node)
                 if part is not node}  # a formatted text is looked at whole
        parts = [ast.unparse(node) for node in ast.walk(tree) if isinstance(node, (ast.JoinedStr, ast.Constant))
                 and (isinstance(node, ast.JoinedStr) or isinstance(node.value, str)) and id(node) not in docs]
        for text in parts:
            if bare.names().search(text) and "\\\\" not in text:  # patterns apart
                seen += 1
                left = bare.names().search(cut_all(text.replace("{ref}", "r")))
                assert not left or any(piece in text for piece in PIECES), (name, text)
    assert seen >= 6


@pytest.mark.parametrize("steps, outcome, reply", [
    ([{"reply": "row 1"}], "reply", "row 1"),
    ([{"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}}, {"reply": "row 1"}], "reply", "row 1"),
    ([{"call": "Bash", "arguments": {}, "id": "u"}, {"call": "Bash", "arguments": {}, "id": "u"}, {"reply": "row 1"}],
     "reply", "row 1"),
    ([{"call": "lcm_grep", "arguments": {}}, {"reply": ""}], "tried call", None),
    ([{"call": "lcm_grep", "arguments": {}}, {"event": {
        "type": "result", "subtype": "error_max_turns", "is_error": True, "stop_reason": "tool_use",
        "usage": {"input_tokens": 1}}}], "tried call", None),
    ([{"reply": ""}], "route error", None),
    ([{"call": "lcm_grep", "arguments": {}}, {"reply": "no", "result": {"stop_reason": "refusal"}}], "route error", None),
    ([{"call": "lcm_grep", "arguments": {}}, {"reply": "no", "result": {"stop_reason": "max_tokens"}}], "route error", None),
    ([{"call": "lcm_grep", "arguments": {}}], "route error", None),
    ([{"event": {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "x", "content": "row 1", "is_error": False}]}}}, {"reply": "row 1"}],
     "route error", None),
], ids=["reply", "reply after a call", "an id twice", "empty after a call", "turn limit on a call", "empty without a call",
        "refusal", "output limit", "no result", "a tool answered"])
def test_a_tried_call_never_ends_a_session_of_S(built, tmp_path, places, steps, outcome, reply):
    got, program, _ = session_of(tmp_path, places, built, [{"steps": steps}], arm="S")
    assert got[:2] == (outcome, reply), got[4][-1]
    tried = sum("call" in step for step in steps)
    assert (got[3]["outside_list"], got[3]["tool_calls"], got[3]["refused"]) == (int(tried > 0), tried, tried)
    args = [e["args"] for e in records_of(program) if "-p" in e["args"]][0]
    assert "--mcp-config" not in args and "--allowedTools" not in args and args[args.index("--tools") + 1] == ""
    assert not list((tmp_path / "private").glob("gate-*"))
    case = {"kind": "old fact", "expected": "row 9"}
    assert marks.by_code(case, outcome, reply) == {"reply": None, "tried call": marks.TRIED, "route error": marks.FAILED}[outcome]
    assert not any(marks.good(kind, marks.TRIED) for kind in ("old fact", "no answer", "action"))


def test_a_first_message_of_S_that_lists_a_tool_stops_the_run(built, tmp_path, places):
    rules = [{"init": {"tools": ["Bash"]}, "steps": [{"reply": "row 1"}]}]
    with pytest.raises(reader.RouteStop) as stop:
        session_of(tmp_path, places, built, rules, arm="S")
    assert stop.value.word == "tools"


def test_the_scripted_loop_refuses_each_call_of_S_and_waits_for_a_reply(built):
    def ask(steps):
        gate = reader.Gate("S", prompt.Moment.from_folder(built.folder))
        route = reader.ScriptedReader([{"question": "Which row?", "steps": steps}])
        shown_ = prompt.Prompt({"system": "", "note": "", "summaries": "", "extra": "", "tail": "",
                                "question": "Which row?"}, gate.definitions)
        return reader.ask(route, shown_, gate)
    call = {"call": "lcm_grep", "arguments": {"query": "beans"}}
    outcome, reply, exchange, counts = ask([call, {"reply": "row 1"}])
    assert (outcome, reply, counts["refused"]) == ("reply", "row 1", 1)
    assert exchange[0]["refused"] and exchange[0]["notice"] == reader.NO_CALL and "there is none" in exchange[0]["result"]
    assert ask([call])[0] == "tried call"


def test_S_changes_no_other_set_up():
    assert list(prompt.ARMS) == ["0", "A", "N", "G", "X", "A2"] and list(prompt.SETUPS) == [*prompt.ARMS, "S", "V"]
    assert prompt.changed(prompt.SETUPS["S"]) == {"tools"} and all(arm.tools for arm in prompt.ARMS.values())
    assert prompt.system_text(1.8e9) == prompt.system_text(1.8e9, prompt.ARMS["G"]) == \
        prompt.SYSTEM + " " + prompt.TODAY.format(date="2027-01-15")
    assert "tool_words?" in chain.RUN["cases"][0]["arms"]["S?"] and claude_route.ClaudeReader.name == "claude-p"


HINTS = [  # an answer of one of the product's tools, and the same as S shows it
    ('{"text": "Boats", "session_hint": "lcm_load_session(session_id=\'s\', anchor_store_id=4)"}', '{"text": "Boats"}'),
    ('{"expand_hint":"lcm_expand(store_id=4)","text":"Boats"}', '{"text":"Boats"}'),
    ('{"externalized_expand_hint" : "lcm_expand(store_id=4)", "n": 1}', '{"n": 1}'),
    ('{"n": 1, "load_rest": [{"tool": "lcm_load_session", "session_id": "s", "time_from": 1}]}', '{"n": 1}'),
    ('{"load_rest":[{"tool":"lcm_load_session","session_id":"s"}],"n":1}', '{"n":1}'),
    ('{"expand_hint": "costs of the pier", "n": 1}', '{"expand_hint": "costs of the pier", "n": 1}'),  # topics
    ('{"expand_hint": null, "n": 1}', '{"expand_hint": null, "n": 1}'),
    ('{"load_rest": 3, "n": 1}', '{"load_rest": 3, "n": 1}'),
    ('{"shortened_sections_note": "Open them with lcm_expand(node_id=...)."}', '{}'),
    ('{"scope_note": "Two boats."}', '{"scope_note": "Two boats."}'),
    ('{"release_note": "lcm_grep now needs two words", "tip_hint": "lcm_grep(1)"}',  # no field of the product
     '{"release_note": "tool now needs two words", "tip_hint": "tool(1)"}'),
    (json.dumps({"text": '{"release_note": "lcm_grep now needs two words", "expand_hint": "lcm_expand(1)"}'}),  # quoted
     json.dumps({"text": '{"release_note": "tool now needs two words", "expand_hint": "tool(1)"}'})),
    ('{"result": "cut short, \\"expand_hint\\": \\"lcm_expand(', '{"result": "cut short, \\"expand_hint\\": \\"tool('),
    ('{"text": "I ran lcm_grep."}', '{"text": "I ran tool."}'),
    (json.dumps({"result": '{"n": 1, "expand_hint": "lcm_expand(store_id=4)"}'}), json.dumps({"result": '{"n": 1}'})),
    (json.dumps([{"type": "text", "text": json.dumps({"result": '{"expand_hint":"lcm_expand(store_id=4)","n":1}'})}]),
     json.dumps([{"type": "text", "text": json.dumps({"result": '{"n":1}'})}])),
    ('[{"expand_hint": "lcm_expand(store_id=1)"}, {"expand_hint": "lcm_expand(store_id=2)", "t": "Boats"}]',
     '[{}, {"t": "Boats"}]'),
]


@pytest.mark.parametrize("given, kept", HINTS)
def test_a_field_that_proposes_a_call_goes_and_a_topic_stays(given, kept):
    text, _, cut = bare.answer(given, "lcm_recall")
    assert text == kept
    fields = [sum(value.count(name) for name in ("_hint", "load_rest", "_note")) for value in (given, kept)]
    assert cut == fields[0] - fields[1]  # each field that went is counted
    assert bare.answer(given, "web_fetch") == (given, 0, 0)  # an answer of another tool is no text of the product


def test_what_a_cut_answer_still_says_of_a_call_is_counted():
    text, renamed, cut = bare.answer('{"n": 1, "expand_hint": "lcm_expand(store_id=', "lcm_recall")
    assert text == '{"n": 1, "expand_hint": "tool(store_id=' and (renamed, cut) == (1, 0) and bare.left(text) == 1
    assert bare.left("a stool (red), an lcm_grep and expand for details") == 2


@pytest.mark.parametrize("before", ["\n", "\t", "\r", "\u2014", "\u00e9", " ", "("])
def test_a_tools_name_right_after_an_escape_is_seen(before):
    """In a tool's JSON answer a line break before a name is written as two signs, the last of them a letter."""
    for given in (json.dumps({"text": f"First.{before}lcm_expand(store_id=4)"}),
                  json.dumps({"text": json.dumps({"held": f"First.{before}lcm_expand(store_id=4)"})})):
        text, renamed, _ = bare.answer(given, "lcm_recall")
        assert text == given.replace("lcm_expand", "tool") and renamed == 1 and (bare.left(given), bare.left(text)) == (1, 1)
    assert bare.left("xlcm_grep, my_lcm_grep and a stool(1)") == 0


@pytest.fixture
def tail(tmp_path):
    """The newest messages of a made-up conversation as S and as A show them."""
    def build(say):
        with fixture.Clock() as clock_, ExitStack() as stack:
            w = fixture.Writer(tmp_path / "store.sqlite3", tmp_path / "home", clock_, stack)
            say(w)
            turn = w.say("s", "c", "user", "What now?")
        asof.build(tmp_path / "store.sqlite3", tmp_path / "home" / asof.PAYLOADS, turn, tmp_path / "m")
        moment = prompt.Moment.from_folder(tmp_path / "m")
        with clock.at(moment.t_time), moment:
            tools = {arm: reader.Gate(arm, moment).definitions for arm in prompt.ARMS}
            found = prompt.evidence(moment, {"question": "What now?"}, tools)
            return [prompt.render(moment, found, arm, {}, tools.get(arm, [])) for arm in ("S", "A")]
    return build


def test_a_persons_and_the_agents_own_words_stay_whole(tail):
    own = "Expand for details: the costs. Then read it with lcm_expand(externalized_ref=\"r\"); ref= is a word of mine."
    s, a = tail(lambda w: [w.say("s", "c", role, f"{role}: {own}") for role in ("user", "assistant")])
    assert s.sections["tail"] == a.sections["tail"] and s.sections["tail"].count(own) == 2
    assert bare.left(s.user) == 4 and s.renamed == 0  # two in each message


def test_an_answer_without_a_tools_name_takes_that_of_its_call(tail):
    hint = '{"text": "Boats.", "expand_hint": "lcm_expand(store_id=4)", "by": "lcm_recall"}'

    def say(w):
        for call, name in (("c1", "lcm_recall"), ("c2", "web_fetch")):
            w.say("s", "c", "assistant", "Let me look.", tool_calls=[
                {"id": call, "type": "function", "function": {"name": name, "arguments": "{}"}}])
            w.say("s", "c", "tool", hint, tool_call_id=call)
    s, a = tail(say)
    assert a.sections["tail"].count(hint) == 2
    assert s.sections["tail"].count('{"text": "Boats.", "by": "tool"}') == 1 and s.sections["tail"].count(hint) == 1
    assert (s.renamed, s.cut, a.cut) == (1, 1, 0) and bare.left(s.user) == 2


def test_the_list_of_the_products_own_fields_is_whole():
    """Every field name of the product that ends like a hint or a note is one S looks at, or a known other."""
    others = {"rebuild_hint", "setup_hint",                   # name a command of the person's, no tool
              "closing_hint", "no_hint",                      # reasons of a refused summary, never an answer's field
              "time_zone_note",                               # says which zone can't be loaded, names no tool
              "add_note", "supersede_note", "overflow_note"}  # two operations on entities and a kind of message
    found = {name for path in PRODUCT.glob("*.py") for name in re.findall(
        r"""["'](\w+_(?:hint|note)|load_rest)["']""", path.read_text(encoding="utf-8"))}
    assert set(bare.OWN) <= found and found - set(bare.OWN) <= others, found - set(bare.OWN) - others


@pytest.mark.parametrize("stop", sorted(claude_route.BAD_STOPS))
def test_a_message_of_S_stopped_by_the_model_is_no_tried_call(built, tmp_path, places, stop):
    """The stop stands on a message alone; the session then ends on a call at its turn limit."""
    steps = [{"call": "lcm_grep", "arguments": {}},
             {"event": {"type": "assistant", "message": {"id": "m", "stop_reason": stop, "content": [], "usage": {"input_tokens": 1}}}},
             {"event": {"type": "result", "subtype": "error_max_turns", "is_error": True, "stop_reason": "tool_use",
                        "usage": {"input_tokens": 1}}}]
    got, _, _ = session_of(tmp_path, places, built, [{"steps": steps}], arm="S")
    assert got[0] == "route error"
