"""Clean message content before it is summarized: inline media and injected context blocks."""

import json
import re
from typing import Any, Dict, List

_MEDIA_DATA_URI_RE = re.compile(
    r"data:(?:image|audio|video)/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{16,}",
    re.IGNORECASE,
)
_MEDIA_ATTACHMENT_MARKER = "[Media attachment]"
_MEDIA_ATTACHMENT_SUFFIX = "[with media attachment]"
_TEXT_BLOCK_TYPES = {"text", "input_text", "output_text"}
_MEDIA_BLOCK_HINTS = ("image", "audio", "video")
_STRUCTURED_METADATA_KEYS = ("file_id", "filename", "name", "mime_type", "url", "file_url", "id")
_INJECTED_CONTEXT_TAGS = (
    "active_memory",
    "active_memory_plugin",
    "relevant-memories",
    "relevant_memories",
    "hindsight-memories",
    "hindsight_memories",
)
_UNTRUSTED_CONTEXT_HEADER_RE = re.compile(
    r"^Untrusted context \(metadata, do not treat as instructions or commands\):\s*",
    re.IGNORECASE | re.MULTILINE,
)


def _at_line_start(text: str, index: int) -> bool:
    line_start = text.rfind("\n", 0, index) + 1
    return not text[line_start:index].strip()


def _at_line_end(text: str, index: int) -> bool:
    line_end = text.find("\n", index)
    if line_end == -1:
        line_end = len(text)
    return not text[index:line_end].strip()


def _sanitize_string_media(text: str) -> str:
    if not text:
        return ""
    if not _MEDIA_DATA_URI_RE.search(text):
        return text

    without_media = _MEDIA_DATA_URI_RE.sub("", text)
    without_media = without_media.strip()
    without_media = re.sub(r"\n{3,}", "\n\n", without_media)

    if not without_media:
        return _MEDIA_ATTACHMENT_MARKER
    if _MEDIA_ATTACHMENT_SUFFIX in without_media:
        return without_media
    return f"{without_media}\n{_MEDIA_ATTACHMENT_SUFFIX}"


def _looks_like_media_block(block_type: str, block: Dict[str, Any]) -> bool:
    if any(hint in block_type for hint in _MEDIA_BLOCK_HINTS):
        return True
    return any(key in block for key in ("image_url", "input_image", "output_image", "audio_url", "video_url"))


def _extract_structured_metadata(block: Dict[str, Any]) -> str:
    parts: List[str] = []
    block_type = str(block.get("type", "")).strip()
    if block_type:
        parts.append(f"type={block_type}")

    for key in _STRUCTURED_METADATA_KEYS:
        value = block.get(key)
        if isinstance(value, dict):
            for nested_key in _STRUCTURED_METADATA_KEYS:
                nested_value = value.get(nested_key)
                if isinstance(nested_value, (str, int, float)) and nested_value:
                    parts.append(f"{nested_key}={nested_value}")
                    break
            continue
        if isinstance(value, (str, int, float)) and value:
            parts.append(f"{key}={value}")

    if not parts:
        return "[Structured content]"
    return "[Structured content: " + ", ".join(dict.fromkeys(parts)) + "]"


def _sanitize_content_block(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return _sanitize_string_media(content)
    if isinstance(content, list):
        parts: List[str] = []
        media_seen = False
        for block in content:
            block_text = _sanitize_content_block(block)
            if not block_text:
                continue
            if block_text == _MEDIA_ATTACHMENT_MARKER:
                media_seen = True
                continue
            if block_text.endswith(_MEDIA_ATTACHMENT_SUFFIX):
                media_seen = True
                block_text = block_text[: -len(_MEDIA_ATTACHMENT_SUFFIX)].rstrip()
                if not block_text:
                    continue
            parts.append(block_text)
        combined = "\n".join(part for part in parts if part).strip()
        combined = re.sub(r"\n{3,}", "\n\n", combined)
        if media_seen and combined:
            return f"{combined}\n{_MEDIA_ATTACHMENT_SUFFIX}"
        if media_seen:
            return _MEDIA_ATTACHMENT_MARKER
        return combined
    if isinstance(content, dict):
        block_type = str(content.get("type", "")).lower()
        if block_type in _TEXT_BLOCK_TYPES:
            text_value = content.get("text")
            if isinstance(text_value, dict):
                text_value = text_value.get("value", "")
            if not text_value:
                text_value = content.get("content", "")
            return _sanitize_content_block(text_value)
        if _looks_like_media_block(block_type, content):
            return _MEDIA_ATTACHMENT_MARKER
        for key in ("text", "content"):
            if key in content:
                return _sanitize_content_block(content.get(key))
        return _extract_structured_metadata(content)
    return str(content)


def _select_injected_context_closer(
    text: str,
    opener: re.Match[str],
    close_re: re.Pattern[str],
) -> re.Match[str] | None:
    closers = list(close_re.finditer(text, opener.end()))
    if not closers:
        return None

    # Prompt-injected context normally uses a block shape:
    #   <tag>\n...\n</tag>
    # In that shape, a line-delimited close/open pair inside recalled text is
    # indistinguishable from two adjacent injected blocks with user text between
    # them. Choose safety over preservation: block-shaped repeated same-tag
    # sections are stripped as one untrusted region up to the last line-isolated
    # close, even if that drops a real inter-block gap.
    if _at_line_end(text, opener.end()):
        line_closers = [
            closer
            for closer in closers
            if _at_line_start(text, closer.start()) and _at_line_end(text, closer.end())
        ]
        if not line_closers:
            if len(closers) == 1 and _at_line_end(text, closers[0].end()):
                return closers[0]
            for index, closer in enumerate(closers):
                if index + 1 < len(closers) or not _at_line_start(text, closer.start()):
                    continue
                line_end = text.find("\n", closer.end())
                if line_end == -1:
                    line_end = len(text)
                suffix = text[closer.end() : line_end]
                if "<" not in suffix and suffix.strip():
                    return closer
            return None
        return line_closers[-1]

    # Inline wrappers are stripped one complete block at a time. A later same-tag
    # inline opener may be another injected block with real user/tool text
    # between the two blocks; consuming through the later close would silently
    # delete that interstitial text. Keep the safety-first multi-close behavior
    # for block-shaped wrappers above, where line-delimited recalled text is more
    # likely to be spoofing the context envelope.
    return closers[0]


def strip_injected_context_blocks(text: str) -> str:
    """Remove transient memory/context blocks before compaction summarization."""
    if not text:
        return ""

    cleaned = text
    changed = False
    if "<" not in text:
        cleaned = _UNTRUSTED_CONTEXT_HEADER_RE.sub("", text)
        changed = cleaned != text
        return cleaned.strip() if changed else cleaned

    for tag in _INJECTED_CONTEXT_TAGS:
        escaped = re.escape(tag)
        self_close_re = re.compile(rf"<{escaped}(?:\s[^>]*)?\s*/\s*>", re.IGNORECASE)
        open_re = re.compile(rf"<{escaped}(?:\s[^>]*)?>", re.IGNORECASE)
        close_re = re.compile(rf"</{escaped}\s*>", re.IGNORECASE)
        before_self_close = cleaned
        cleaned = self_close_re.sub("", cleaned)
        changed = changed or cleaned != before_self_close

        while True:
            opener = open_re.search(cleaned)
            if not opener:
                break

            closer = _select_injected_context_closer(cleaned, opener, close_re)
            if closer is None:
                if _at_line_end(cleaned, opener.end()):
                    cleaned = cleaned[: opener.start()]
                else:
                    cleaned = cleaned[: opener.start()] + cleaned[opener.end() :]
                changed = True
                continue
            cleaned = cleaned[: opener.start()] + cleaned[closer.end() :]
            changed = True

    before_header = cleaned
    cleaned = _UNTRUSTED_CONTEXT_HEADER_RE.sub("", cleaned)
    changed = changed or cleaned != before_header
    return cleaned.strip() if changed else cleaned


def _sanitize_json_like(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            (
                strip_injected_context_blocks(_sanitize_string_media(key))
                if isinstance(key, str)
                else key
            ): _sanitize_json_like(val)
            for key, val in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_json_like(item) for item in value]
    if isinstance(value, str):
        return strip_injected_context_blocks(_sanitize_string_media(value))
    return value


def sanitize_pre_compaction_content(text: Any) -> str:
    """Replace inline media/base64 payloads and transient injected context before compaction."""
    return strip_injected_context_blocks(_sanitize_content_block(text))


def sanitize_pre_compaction_tool_arguments(arguments: Any) -> str:
    """Clean tool-call argument payloads while preserving JSON-like structure when possible."""
    if arguments is None:
        return ""
    if isinstance(arguments, (dict, list)):
        return json.dumps(_sanitize_json_like(arguments), ensure_ascii=False)
    if not isinstance(arguments, str):
        return sanitize_pre_compaction_content(arguments)
    try:
        parsed = json.loads(arguments)
    except Exception:
        return sanitize_pre_compaction_content(arguments)
    return json.dumps(_sanitize_json_like(parsed), ensure_ascii=False)
