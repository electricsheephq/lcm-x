"""Transcript boundary validation and observations for Track S session rollover."""
from contextlib import closing


def validate_boundaries(value, rows):
    try:
        indexes = tuple(int(part) for part in value.split(","))
    except ValueError:
        raise ValueError("--new-at expects comma-separated transcript row indexes") from None

    pending, open_at, valid = set(), set(), []
    for i, row in enumerate(rows):
        if pending:
            open_at.add(i)
        elif row["role"] == "user":
            valid.append(i)
        if row["role"] == "assistant":
            pending.update(call["id"] for call in row.get("tool_calls") or ())
        elif row["role"] == "tool":
            pending.discard(row["tool_call_id"])

    previous = None
    for i in indexes:
        if previous is not None and i <= previous:
            reason = "indexes must be strictly increasing"
        elif not 0 <= i < len(rows):
            reason = "outside the replayed range"
        elif rows[i]["role"] != "user":
            reason = "row is not a user row"
        elif i in open_at:
            reason = "preceding tool call has no result yet"
        else:
            previous = i
            continue
        next_row = next((j for j in valid if j > i), "none in the replayed range")
        raise ValueError(f"--new-at row {i}: {reason}; nearest valid boundary after {i}: {next_row}")
    return frozenset(indexes)


def require_retain_depth(config, error):
    if getattr(config, "new_session_retain_depth", None) != 2:
        error("--new-at requires effective new_session_retain_depth=2")


def sid_slots(sids):
    return ", ".join("?" for _ in sids)


def node_counts(connect, sids):
    counts = {sid: {} for sid in sids}
    with closing(connect()) as db:
        for sid, depth, n in db.execute(
            f"SELECT session_id, depth, COUNT(*) FROM summary_nodes WHERE session_id IN ({sid_slots(sids)}) "
            "GROUP BY session_id, depth ORDER BY session_id, depth", sids
        ):
            counts[sid][depth] = n
    return counts


def rollover(engine, connect, sids, view, row_index, model, ctx):
    old_sid, new_sid = sids[-1], f"{sids[0]}-n{len(sids) + 1}"
    session_ids = [*sids, new_sid]
    before = node_counts(connect, session_ids)
    threshold_before = engine.threshold_tokens
    reset, resets = engine.on_session_reset, 0

    def counted_reset(*args, **kwargs):
        nonlocal resets
        resets += 1
        return reset(*args, **kwargs)

    engine.on_session_reset = counted_reset
    try:
        result = engine.rollover_session(old_sid, new_sid, previous_messages=view, platform="eval",
                                         model=model, provider="eval", context_length=ctx)
    finally:
        engine.on_session_reset = reset
    after = node_counts(connect, session_ids)
    return dict(row_index=row_index, old_sid=old_sid, new_sid=new_sid, on_session_reset_calls=resets,
                nodes_before=before, nodes_after=after, new_session_nodes=after[new_sid], rollover_result=result,
                threshold_tokens_before=threshold_before, threshold_tokens_after=engine.threshold_tokens)
