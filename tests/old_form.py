"""The list a build before the marked summary (#3126) returns: summary and first kept question in one row, without Hermes' key.

A test that pins the length or the hash of a returned list sends the list through ``old_form`` first. The pinned value then stays
what it is when the summary gets its key and a row of its own, and any other change of the list still fails. Rows without the key
come back as they are, so on a build that never sets it this changes nothing.
"""


def old_form(rows):
    rows = [dict(row) if isinstance(row, dict) else row for row in rows]
    for index, row in enumerate(rows):
        if not (isinstance(row, dict) and row.pop("_compressed_summary", None)):
            continue
        row.pop("display_kind", None)
        after = rows[index + 1] if index + 1 < len(rows) else {}
        if (index == 0 and row["role"] == after.get("role") == "user" and isinstance(after.get("content"), str)
                and any(later.get("role") == "user" for later in rows[index + 2:])):
            joined = {"role": "user", "content": f"{row['content']}\n\n{after['content']}"}
            if row.get("message_uid"):
                joined["message_uid"] = row["message_uid"]
            if after.get("message_uid"):
                joined["_absorbed_message_uids"] = [after["message_uid"]]
            rows[:2] = [joined]
        break
    return rows
