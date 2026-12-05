"""Add an exact lcm_expand call to each rendered summary part."""

import re


_EXPAND = re.compile(r"(\[Expand for details: [^\r\n]*)\](\r?\n)?\Z")
_CALL = 'call lcm_expand {"node_id"'


def rewrite(view):
    # The driver registers its pinned product checkout before calling this.
    from hermes_lcm import engine

    header_re = getattr(engine, "_LCM_SUMMARY_PART_HEADER_RE", None)
    if header_re is None:
        header_re = getattr(engine.LCMEngine, "_LCM_SUMMARY_PART_HEADER_RE", None)
    if header_re is None:
        raise ValueError("the pinned product has no summary part header pattern")

    nodes, rewritten, transformed = [], 0, []
    for message in view:
        content = message.get("content")
        blocks = content if isinstance(content, list) else [{"text": content}]
        new_blocks = []
        node = None
        expanded = False
        for block in blocks:
            text = block.get("text") if isinstance(block, dict) else None
            if not isinstance(text, str):
                new_blocks.append(block)
                continue
            if _CALL in text:
                raise ValueError("view already contains an exact expand call")
            lines = []
            for line in text.splitlines(keepends=True):
                if header := header_re.fullmatch(line.rstrip("\r\n") + "\n"):
                    if node is not None and not expanded:
                        raise ValueError(f"summary node {node} has no expand line")
                    node, expanded = int(header[2]), False
                    nodes.append(node)
                elif hint := _EXPAND.fullmatch(line):
                    if node is None:
                        raise ValueError("expand line without a summary header")
                    if expanded:
                        raise ValueError(f"summary node {node} has two expand lines")
                    line = f'{hint[1]} — call lcm_expand {{"node_id": {node}}}]{hint[2] or ""}'
                    expanded = True
                    rewritten += 1
                lines.append(line)
            new_text = "".join(lines)
            new_blocks.append(block if new_text == text else dict(block, text=new_text))
        if node is not None and not expanded:
            raise ValueError(f"summary node {node} has no expand line")
        if new_blocks == blocks:
            transformed.append(message)
        else:
            transformed.append(dict(message, content=new_blocks if isinstance(content, list) else new_blocks[0]["text"]))
    if not nodes or rewritten != len(nodes):
        raise ValueError(f"expected one expand line per summary part, rewrote {rewritten} of {len(nodes)}")
    return transformed, dict(parts=len(nodes), rewritten=rewritten, node_ids=nodes)
