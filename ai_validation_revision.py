from __future__ import annotations

from ai_validation_sampling import digest


def task_key(record):
    identity = record["pmid"] if record["task_type"] == "paper" else record["child_id"]
    return (record["task_type"], str(identity), digest(record["payload"]))


def assign_ids(records, previous):
    old = {task_key(r): r["item_id"] for r in previous}
    used = set()
    serial = max(
        [
            int(r["item_id"][1:])
            for r in previous
            if r["item_id"].startswith("T") and r["item_id"][1:].isdigit()
        ]
        + [0]
    )
    for r in records:
        rid = old.get(task_key(r))
        if rid is None or rid in used:
            serial += 1
            rid = f"T{serial:05}"
        r["item_id"] = rid
        r["input_hash"] = digest(r["payload"])
        used.add(rid)
