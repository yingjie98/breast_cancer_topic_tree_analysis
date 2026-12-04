from __future__ import annotations

import math
import re
from typing import Any, Iterable

import numpy as np
import pandas as pd
from project_config import TIME

SNAPSHOT_ENDS = TIME.snapshot_ends

SNAPSHOT_LABELS = TIME.snapshot_labels


def natural_key(value: Any) -> tuple[Any, ...]:
    return tuple(
        (int(part) if part.isdigit() else part.lower() for part in re.split("(\\d+)", str(value)))
    )


def structure_uid(snapshot_end: Any, community_id: Any) -> str:
    return f"H{int(float(snapshot_end))}_{str(community_id).strip()}"


def pmids_for_nodes(
    node_ids: Iterable[str],
    tree: dict[str, dict[str, Any]],
    paper_year: dict[str, int],
    end_year: int,
) -> set[str]:
    pmids: set[str] = set()
    for node_id in node_ids:
        node = tree.get(str(node_id), {})
        for pmid in node.get("all_paper_pmid", []) or []:
            key = str(pmid).strip()
            year = paper_year.get(key)
            if year is not None and TIME.snapshot_start(int(end_year)) <= year <= int(end_year):
                pmids.add(key)
    return pmids


HISTORICAL_ALIGNMENT_SLOTS = {end: f"{slot}结构编号" for (end, slot) in TIME.history_slots.items()}


def build_unified_history_identity_map(unified_alignment: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, values in unified_alignment.iterrows():
        unified_id = str(values["整合结构块编号"]).strip()
        if not unified_id:
            continue
        for end, slot in HISTORICAL_ALIGNMENT_SLOTS.items():
            community_id = str(values.get(slot, "")).strip()
            if community_id:
                rows.append(
                    {
                        "snapshot_end": int(end),
                        "community_id": community_id,
                        "structure_uid": structure_uid(end, community_id),
                        "unified_id": unified_id,
                        "alignment_slot": slot,
                    }
                )
    mapping = pd.DataFrame(rows)
    if mapping.empty:
        raise ValueError("统一对齐表没有任何历史快照结构，不能建立 U 身份。")
    if mapping.duplicated(["snapshot_end", "community_id"]).any():
        duplicate = mapping.loc[
            mapping.duplicated(["snapshot_end", "community_id"], keep=False)
        ].head(8)
        raise ValueError(
            "统一对齐表违反历史来源内一对一约束：\n" + duplicate.to_string(index=False)
        )
    if mapping.unified_id.eq("").any():
        raise ValueError("历史结构存在空 U 身份。")
    return mapping.sort_values(
        ["snapshot_end", "community_id"],
        key=lambda series: series.map(natural_key) if series.name == "community_id" else series,
        kind="stable",
    ).reset_index(drop=True)


def _node_jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return float(len(left & right) / len(union)) if union else 0.0


def build_u_lineages(
    blocks: pd.DataFrame, node_sets: dict[str, set[str]], unified_alignment: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    map_frame = build_unified_history_identity_map(unified_alignment)
    mapping = map_frame.set_index("structure_uid").unified_id.to_dict()
    work = blocks.copy()
    work["unified_id"] = work.structure_uid.astype(str).map(mapping)
    missing = work.loc[work.unified_id.isna(), ["structure_uid", "snapshot_end", "community_id"]]
    if not missing.empty:
        raise ValueError(
            "历史结构未映射到全局 U 身份：\n" + missing.head(10).to_string(index=False)
        )
    work["unified_id"] = work.unified_id.astype(str)
    if work.duplicated(["snapshot_end", "unified_id"]).any():
        duplicate = work.loc[
            work.duplicated(["snapshot_end", "unified_id"], keep=False),
            ["snapshot_end", "community_id", "unified_id"],
        ]
        raise ValueError(
            "同一历史快照中有多个结构映射到同一 U 身份：\n"
            + duplicate.head(12).to_string(index=False)
        )
    end_order = {end: index for (index, end) in enumerate(SNAPSHOT_ENDS)}
    positions: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for unified_id, group in work.groupby("unified_id", sort=False):
        group = group.sort_values("snapshot_end", kind="stable")
        (first, last) = (group.iloc[0], group.iloc[-1])
        ends = group.snapshot_end.astype(int).tolist()
        adjacent_flags = [False] + [
            end_order[right] - end_order[left] == 1 for (left, right) in zip(ends[:-1], ends[1:])
        ]
        has_gap = any((not flag for flag in adjacent_flags[1:]))
        jaccards: list[float] = []
        changes: list[float] = []
        cumulative = 0.0
        previous = None
        for position, row in enumerate(group.itertuples(index=False), start=1):
            adjacent = bool(adjacent_flags[position - 1])
            if previous is None:
                (jaccard, step_change) = (np.nan, 0.0)
            elif adjacent:
                jaccard = _node_jaccard(
                    node_sets[str(previous.structure_uid)], node_sets[str(row.structure_uid)]
                )
                step_node = abs(
                    math.log1p(float(row.node_count)) - math.log1p(float(previous.node_count))
                )
                step_horizontal = abs(
                    math.log1p(float(row.significant_horizontal_relations))
                    - math.log1p(float(previous.significant_horizontal_relations))
                )
                step_pmid = abs(
                    math.log1p(float(row.unique_pmid_count))
                    - math.log1p(float(previous.unique_pmid_count))
                )
                step_change = float(np.mean([step_node, step_horizontal, step_pmid, 1.0 - jaccard]))
                cumulative += step_change
                jaccards.append(jaccard)
                changes.append(step_change)
            else:
                (jaccard, step_change) = (np.nan, 0.0)
            positions.append(
                {
                    "structure_uid": str(row.structure_uid),
                    "unified_id": str(unified_id),
                    "lineage_id": str(unified_id),
                    "lineage_position": int(position),
                    "lineage_length": int(len(group)),
                    "first_snapshot_end": int(first.snapshot_end),
                    "last_snapshot_end": int(last.snapshot_end),
                    "adjacent_snapshot_continuation": adjacent,
                    "snapshot_gap_before": bool(previous is not None and (not adjacent)),
                    "adjacent_node_jaccard_from_previous": jaccard,
                    "step_structural_change_from_previous_snapshot": step_change,
                    "cumulative_structural_change_to_snapshot": cumulative,
                }
            )
            previous = row
        reaches_current = int(last.snapshot_end) == max(SNAPSHOT_ENDS)
        has_reconfiguration = any((value < 0.75 for value in jaccards))
        if reaches_current and has_gap:
            state = "间断持续结构"
        elif reaches_current and len(group) >= 2 and has_reconfiguration:
            state = "持续并重组"
        elif reaches_current and len(group) >= 2:
            state = "持续扩展"
        elif reaches_current:
            state = "后期新近可识别"
        elif has_reconfiguration:
            state = "重组后未延续"
        else:
            state = "未延续结构"
        summaries.append(
            {
                "lineage_id": str(unified_id),
                "unified_id": str(unified_id),
                "lineage_state": state,
                "lineage_length": int(len(group)),
                "first_snapshot_end": int(first.snapshot_end),
                "last_snapshot_end": int(last.snapshot_end),
                "first_snapshot_label": SNAPSHOT_LABELS[int(first.snapshot_end)],
                "last_snapshot_label": SNAPSHOT_LABELS[int(last.snapshot_end)],
                TIME.key("reaches_current_2025"): reaches_current,
                "has_snapshot_gap": has_gap,
                "has_split_or_merge_signal": has_reconfiguration,
                "mean_adjacent_node_jaccard": float(np.mean(jaccards)) if jaccards else np.nan,
                "structural_change_index": float(np.mean(changes)) if changes else 0.0,
                "max_unique_pmid_count": int(group.unique_pmid_count.max()),
                "latest_unique_pmid_count": int(last.unique_pmid_count),
                "max_node_count": int(group.node_count.max()),
                "latest_node_count": int(last.node_count),
                "max_horizontal_relation_count": int(group.significant_horizontal_relations.max()),
                "latest_horizontal_relation_count": int(last.significant_horizontal_relations),
                "representative_structure_uid": str(last.structure_uid),
                "top15_node_names_at_latest": str(last.top15_node_names),
                "all_structure_uids": " | ".join(group.structure_uid.astype(str)),
            }
        )
    positions_frame = pd.DataFrame(positions)
    summary_frame = pd.DataFrame(summaries)
    enriched = work.merge(
        positions_frame, on=["structure_uid", "unified_id"], how="left", validate="one_to_one"
    )
    enriched = enriched.merge(
        summary_frame[
            [
                "lineage_id",
                "lineage_state",
                TIME.key("reaches_current_2025"),
                "has_split_or_merge_signal",
            ]
        ],
        on="lineage_id",
        how="left",
        validate="many_to_one",
    )
    if enriched.lineage_id.isna().any():
        raise ValueError("有历史结构未获得 U 谱系身份。")
    return (enriched, summary_frame, map_frame)


def make_inventory(blocks: pd.DataFrame, pmid_sets: dict[str, set[str]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for end, group in blocks.groupby("snapshot_end", sort=True):
        ids = group.structure_uid.astype(str).tolist()
        union = set().union(*(pmid_sets.get(uid, set()) for uid in ids)) if ids else set()
        nonframework = group.loc[~group.is_framework_structure]
        rows.append(
            {
                "snapshot_end": int(end),
                "snapshot_label": SNAPSHOT_LABELS[int(end)],
                "formal_structure_count": int(len(group)),
                "nonframework_structure_count": int(len(nonframework)),
                "lineage_count_present": int(group.lineage_id.nunique()),
                "unique_union_pmid_count": int(len(union)),
                "total_node_memberships": int(group.node_count.sum()),
                "total_horizontal_relations": int(group.significant_horizontal_relations.sum()),
                "total_vertical_relations": int(
                    group.significant_direct_parent_child_relations.sum()
                ),
                "newly_detectable_structure_count": int(
                    (group.lineage_position.eq(1) & group.snapshot_end.ne(min(SNAPSHOT_ENDS))).sum()
                ),
                "continued_from_previous_count": int(group.lineage_position.gt(1).sum()),
                TIME.key("reaches_2025_count"): int(
                    getattr(group, TIME.key("reaches_current_2025")).sum()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("snapshot_end", kind="stable")
