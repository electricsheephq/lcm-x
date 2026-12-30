"""Ordered tool metadata shared by the two Hermes exposure paths.

Handler names are resolved on the tools module at dispatch time.
"""

from typing import NamedTuple

from . import schemas


class ToolSpec(NamedTuple):
    name: str
    schema: dict
    handler_name: str
    emoji: str


TOOL_REGISTRY = (
    ToolSpec("lcm_grep", schemas.LCM_GREP, "lcm_grep", "🔍"),
    ToolSpec("lcm_recall", schemas.LCM_RECALL, "lcm_recall", "🧠"),
    ToolSpec("lcm_compute", schemas.LCM_COMPUTE, "lcm_compute", "🧮"),
    ToolSpec("lcm_compile_evidence", schemas.LCM_COMPILE_EVIDENCE, "lcm_compile_evidence", "🧷"),
    ToolSpec("lcm_evidence_pack", schemas.LCM_EVIDENCE_PACK, "lcm_evidence_pack", "📦"),
    ToolSpec("lcm_recent", schemas.LCM_RECENT, "lcm_recent", "🕒"),
    ToolSpec("lcm_load_session", schemas.LCM_LOAD_SESSION, "lcm_load_session", "📋"),
    ToolSpec("lcm_describe", schemas.LCM_DESCRIBE, "lcm_describe", "📊"),
    ToolSpec("lcm_expand", schemas.LCM_EXPAND, "lcm_expand", "🔎"),
    ToolSpec("lcm_expand_query", schemas.LCM_EXPAND_QUERY, "lcm_expand_query", "❓"),
    ToolSpec("lcm_status", schemas.LCM_STATUS, "lcm_status", "💚"),
    ToolSpec("lcm_inspect", schemas.LCM_INSPECT, "lcm_inspect", "🧭"),
    ToolSpec("lcm_doctor", schemas.LCM_DOCTOR, "lcm_doctor", "🏥"),
)
