"""A feature is on for everybody, or it is not released: the list of the features that are still off (#1246).

The test reads every setting of ``LCMConfig()`` whose default is off or empty: False, None, 0, "", "off", an empty list.
Each of them stands in exactly one of the lists below. "Off" means that LCM-X could do something for a person and does
not do it until somebody changes the setting. A 0 or an empty value that means "the built-in value", "no limit" or
"nothing entered" is not a feature.

A new setting that is off turns the test red. The usual answer is to switch it on. When a feature is switched on or
removed, take its line out and lower the number: both numbers may only go down.

Not seen here: a feature behind a choice that has a name (``recall_guidance="v1"``, ``summary_prompt_version=1``,
``recall_delivery_unit="hits"``), and switches that are read outside ``LCMConfig`` (``LCM_HOST_MESSAGE_UID``,
``LCM_INGEST_LEDGER``).
"""
import dataclasses

from hermes_lcm.config import LCMConfig

# Features that are off. One line each: why it is off today, and the issue that decides about it.
OFF = {
    "adaptive_retrieval_enabled": "#1188: one bounded search in several steps; becomes part of the usual search or is removed",
    "assertion_extraction_enabled": "#1191: facts taken out of the chat by a model call; part of the memory of facts, not ready",
    "assertions_enabled": "#1191: the tables for that memory of facts, not ready",
    "background_leaf_prep_enabled": "#787: summaries prepared between turns; the work before it can go on for everybody is open",
    "background_merge_prep_enabled": "#3239: the same for merges of summaries; goes with background_leaf_prep_enabled",
    "cover_notes_enabled": "#3081: a note in place of a very large backlog; no decision to switch it on is on record",
    "critical_budget_pressure_ratio": "#1246: catch-up work close to the limit; no decision to switch it on is on record",
    "deferred_maintenance_enabled": "#1246: deprecated since v0.30.0, to be removed",
    "depth_target_ratio": "#2838: a compaction goes on down to a share of the window; no decision to switch it on is on record",
    "dynamic_leaf_chunk_enabled": "#1246: larger pieces when much is waiting; to be decided with #1123",
    "embedding_binary_prescreen": "#1246: faster search by meaning in large stores; to be deprecated",
    "embedding_request_fill": "#3029: fuller requests in a manual backfill with Voyage; no decision to switch it on is on record",
    "entities_enabled": "#1862: people and things across chats; reading only, not finished",
    "extraction_enabled": "#1191: decisions written to files before a compaction, by a model call; decided with that memory of facts",
    "host_row_recovery_enabled": "#2624, #2042: brings back rows of a killed turn, but known to store some twice or to lose some",
    "local_days": "#3280: a day of the person's own time zone; needs the zone, and it is UTC until somebody sets it",
    "preanswer_evidence_enabled": "#1111: evidence looked up before the answer; waits for its test without search by meaning",
    "proactive_recall_enabled": "#1246: memories put into the prompt unasked; it or preanswer_evidence_enabled goes on, not both",
    "query_views_enabled": "#1188: stored evidence for adaptive_retrieval_enabled; the same decision",
    "recall_adjacent_reply": "#1188: the reply that follows a hit; not measured together with the other three of its kind",
    "recall_exact_rerun_enabled": "#2951: a second try for an exact search that ran out of time; waits for a reading on a large store",
    "recall_extra_entries": "#1188: short extra hits below the cut; not measured together with the other three of its kind",
    "recall_grep_stemmed": "#2798: lcm_grep finds other forms of a word; no decision to switch it on is on record",
    "recall_hide_copies": "#3259: copies of a message grouped; needs /lcm doctor dedupe mark first",
    "recall_later_statements": "#1590: a later message about the same thing beside a hit; no decision to switch it on is on record",
    "recall_min_sessions": "#1188: hits from more chats; no decision to switch it on is on record",
    "recall_session_hints": "#1188: the call that opens the chat of a hit; checks before a switch-on are open",
    "recall_snippet_window_hits": "#1188: longer pieces around the best hits; not measured together with the other three of its kind",
    "recall_summary_event_time": "#3333: from when to when a summary's messages are; no decision to switch it on is on record",
    "rerank_enabled": "#1187: a second model sorts the hits; it needs a Voyage account today",
    "rollup_builds_per_turn": "#1060: day summaries built after a turn, not only after a compaction; no decision is on record",
    "rollup_from_first_level": "#3666: days from first-level summaries; on for new stores, off for older ones",
    "selective_compiler_enabled": "#1111: a model call that picks the evidence; runs only with preanswer_evidence_enabled",
    "summary_citation_dates": "#3523: the day beside a cited message; needs the two settings below and another prompt version",
    "summary_coverage_line": "#3663: a line that says from when to when a summary is; no decision to switch it on is on record",
    "summary_coverage_line_legacy": "#3663: the same line for summaries that exist already",
    "summary_input_stamps": "#3447: times and ids in what the summary model reads; no decision to switch it on is on record",
    "turn_start_defer_ceiling": "#3071: a compaction waits for the next turn; it moves the wait and does not remove it",
}

# Off on purpose for good: a permission, or something that deletes or changes what a person said.
STAYS_OFF = {
    "allow_shared_database": "permission: two profiles in one store",
    "doctor_clean_apply_enabled": "permission: a command that deletes, #1246",
    "embedding_privacy_enabled": "changes the text that goes to a provider of vectors, experimental, #2977",
    "sensitive_patterns_enabled": "removes text before it is stored, not maintained",
}

# Read and ignored: the feature behind it is gone (#1246). Only these may be a plain False outside the two lists above.
REMOVED = {"cache_friendly_condensation_enabled", "large_output_transcript_gc_enabled", "native_recovery"}

# No feature: what the off or empty value means.
PLAIN = {
    "the built-in value": {
        "absolute_threshold_tokens", "embedding_store_dim", "foreground_hard_seconds", "rerank_window_limit",
        "stub_first_exit_target_ratio", "summary_prefix_target_ratio", "summary_prefix_target_tokens",
    },
    "no limit of one's own": {
        "max_assembly_tokens", "recall_scan_budget_s", "recall_scan_max_rows", "reserve_tokens_floor",
    },
    "nothing entered: a model, path, address or text": {
        "assertion_extraction_model", "custom_instructions", "database_path", "embedding_base_url",
        "embedding_document_prefix", "embedding_model", "embedding_query_prefix", "expansion_model",
        "expansion_reasoning_effort", "extraction_model", "extraction_output_path", "large_output_externalization_path",
        "model_thresholds", "proactive_recall_provider", "selective_compiler_model", "summary_fallback_models",
        "summary_model", "summary_reasoning_effort",
    },
    "nothing entered: chats or messages to leave out": {
        "ignore_message_patterns", "ignore_session_patterns", "stateless_session_patterns",
    },
    "read only while its feature is on": {"preanswer_evidence_mode", "rerank_margin"},
    "a report, not a setting": {
        "config_source_warnings", "config_sources", "hermes_context_timeout_seconds", "ignored_config_yaml_lcm_keys",
    },
}

MOST_OFF, MOST_STAYS_OFF = 38, 4  # may only go down


def _off_or_empty(value) -> bool:
    return not value or value == "off"


def _defaults() -> dict:
    config = LCMConfig()
    return {f.name: getattr(config, f.name) for f in dataclasses.fields(config) if not f.name.startswith("_")}


def test_no_new_setting_is_off_by_default():
    listed = [*OFF, *STAYS_OFF, *REMOVED, *(name for names in PLAIN.values() for name in names)]
    assert len(listed) == len(set(listed)), "a setting stands in two lists"
    new = {name: value for name, value in _defaults().items() if _off_or_empty(value)}.keys() - set(listed)
    assert not new, f"off by default and in no list: {sorted(new)}. A feature is released switched on (see the top of this file)."


def test_a_feature_that_is_on_or_gone_leaves_the_list():
    defaults = _defaults()
    for name in [*OFF, *STAYS_OFF, *REMOVED, *(name for names in PLAIN.values() for name in names)]:
        assert name in defaults, f"{name} is no setting any more: take it out and lower the number"
        assert _off_or_empty(defaults[name]), f"{name} is on by default now ({defaults[name]!r}): take it out and lower the number"


def test_the_lists_only_get_shorter():
    assert (len(OFF), len(STAYS_OFF)) == (MOST_OFF, MOST_STAYS_OFF), "lower the number with every line you take out"
    assert all(reason.strip() for reason in [*OFF.values(), *STAYS_OFF.values()])


def test_a_plain_false_is_never_called_a_value():
    plain = {name for names in PLAIN.values() for name in names}
    switches = sorted(name for name, value in _defaults().items() if value is False and name in plain)
    assert not switches, f"these are switches, not values: {switches}"
