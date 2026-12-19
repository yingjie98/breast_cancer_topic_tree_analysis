from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from project_config import PROFILE, TIME
from result_paths import artifact_directory
from topic_tree_analysis import (
    Output,
    TopicTreeDataset,
    build_pmid_hypergraph,
    levelwise_pmid_significance,
    quality_subset_mask,
    significant_vertical_evidence,
)


def _split_pipe(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return [item.strip() for item in str(value).split("|") if item.strip()]


def _node_pmids(data: TopicTreeDataset, nodes: set[str]) -> set[int]:
    return (
        set().union(
            *(
                set(map(int, data.node_papers.get(node, np.asarray([], dtype=int))))
                for node in nodes
            )
        )
        if nodes
        else set()
    )


def _direct_path_count(data: TopicTreeDataset, nodes: set[str]) -> int:
    children = {node: 0 for node in nodes}
    for node in nodes:
        parent = data.parent.get(node)
        if parent in children:
            children[parent] += 1
    return sum((value == 0 for value in children.values()))


def _read_table_if_present(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _bool_value(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y", "是"}


def _natural_structure_key(value: Any) -> tuple[int, str]:
    text = str(value)
    digits = ""
    for char in reversed(text):
        if not char.isdigit():
            break
        digits = char + digits
    return (int(digits) if digits else 10**9, text)


def _unique_ids(value: Any, limit: int | None = None) -> list[str]:
    values = _split_pipe(value)
    values = list(dict.fromkeys(values))
    return values[:limit] if limit is not None else values


def _unified_record(
    data: TopicTreeDataset,
    *,
    structure_uid: str,
    display_id: str,
    source_type: str,
    source_label: str,
    original_id: str,
    interval_label: str,
    nodes: set[str],
    top15: list[str],
    summary_row: dict[str, Any] | None = None,
    snapshot_start: int | None = None,
    snapshot_end: int | None = None,
    source_definition: str = "",
) -> dict[str, Any]:
    summary_row = summary_row or {}
    node_names = [str(data.tree[node].get("name", node)) for node in top15 if node in data.tree]
    summary_path_count = summary_row.get("classification_path_count")
    if summary_path_count is None or (
        isinstance(summary_path_count, float) and np.isnan(summary_path_count)
    ):
        summary_path_count = summary_row.get("all_predicted_path_count")
    if summary_path_count is None or (
        isinstance(summary_path_count, float) and np.isnan(summary_path_count)
    ):
        summary_path_count = _direct_path_count(
            data, set((str(node) for node in nodes if str(node) in data.tree))
        )
    paper_count = len(_node_pmids(data, nodes))
    return {
        "structure_uid": structure_uid,
        "display_structure_id": display_id,
        "source_type": source_type,
        "source_label": source_label,
        "source_community_id": original_id,
        "interval_label": interval_label,
        "snapshot_start": snapshot_start if snapshot_start is not None else "",
        "snapshot_end": snapshot_end if snapshot_end is not None else "",
        "nodes": set((str(node) for node in nodes if str(node) in data.tree)),
        "top15_node_ids": list(
            dict.fromkeys((str(node) for node in top15 if str(node) in data.tree))
        )[:15],
        "top15_node_names": node_names[:15],
        "node_count": len(nodes),
        "all_node_unique_all_paper_pmid_count": paper_count,
        "summary_node_count": _safe_int(summary_row.get("node_count"), len(nodes)),
        "summary_all_node_unique_all_paper_pmid_count": _safe_int(
            summary_row.get("all_node_unique_all_paper_pmid_count"), paper_count
        ),
        "internal_chord_count": _safe_int(
            summary_row.get(
                "internal_chord_count",
                summary_row.get(
                    "all_predicted_edge_count",
                    _safe_int(summary_row.get("significant_horizontal_relations"))
                    + _safe_int(summary_row.get("significant_direct_parent_child_relations")),
                ),
            )
        ),
        "internal_horizontal_chord_count": _safe_int(
            summary_row.get(
                "internal_horizontal_chord_count",
                summary_row.get(
                    "all_predicted_horizontal_edge_count",
                    summary_row.get("significant_horizontal_relations"),
                ),
            )
        ),
        "internal_vertical_chord_count": _safe_int(
            summary_row.get(
                "internal_vertical_chord_count",
                summary_row.get(
                    "all_predicted_vertical_edge_count",
                    summary_row.get("significant_direct_parent_child_relations"),
                ),
            )
        ),
        "classification_path_count": _safe_int(summary_path_count),
        "source_definition": source_definition,
    }


def _build_unified_structure_records(out: Output, data: TopicTreeDataset) -> list[dict[str, Any]]:
    hyper_tables = artifact_directory(out.root.parent / "03_hypergraph" / "tables")
    records: list[dict[str, Any]] = []
    s_summary = _read_table_if_present(hyper_tables / "16_S社群_完整清单.csv")
    s_core = _read_table_if_present(hyper_tables / "16_S社群_核心节点清单.csv")
    s_members = _read_table_if_present(hyper_tables / "12_PMID逐层显著性_全部节点状态.csv")
    if not s_summary.empty:
        s_summary = (
            s_summary[s_summary.get("formal_community_confirmed", True).map(_bool_value)]
            if "formal_community_confirmed" in s_summary
            else s_summary
        )
    if not s_members.empty and "formal_community_confirmed" in s_members:
        s_members = s_members[s_members.formal_community_confirmed.map(_bool_value)].copy()
    s_top15: dict[str, list[str]] = {}
    if not s_core.empty and {"community_id", "node_id"}.issubset(s_core.columns):
        s_core = s_core.copy()
        s_core["_rank"] = pd.to_numeric(s_core.get("core_rank", 10**9), errors="coerce").fillna(
            10**9
        )
        for community, group in s_core.sort_values(
            ["community_id", "_rank"], kind="stable"
        ).groupby("community_id", sort=False):
            s_top15[str(community)] = _unique_ids(
                " | ".join(group.node_id.astype(str).tolist()), 15
            )
    s_summary_by_id = (
        {str(row.community_id): row._asdict() for row in s_summary.itertuples(index=False)}
        if not s_summary.empty
        else {}
    )
    if not s_members.empty and "significance_block_id" in s_members.columns:
        s_member_sets = {
            str(key): set(group.node_id.astype(str))
            for (key, group) in s_members.groupby("significance_block_id", sort=False)
        }
    else:
        s_member_sets = {}
    for community in sorted(s_summary_by_id, key=_natural_structure_key):
        nodes = s_member_sets.get(community, set())
        records.append(
            _unified_record(
                data,
                structure_uid=f"full_S:{community}",
                display_id=community,
                source_type="full_S",
                source_label="全量正式S",
                original_id=community,
                interval_label=TIME.text("全量2001–2025"),
                nodes=nodes,
                top15=s_top15.get(community, []),
                summary_row=s_summary_by_id.get(community),
                source_definition="全量数据正式 S 结构块；作为统一对齐的主原始结构空间。",
            )
        )

    def add_weighted(
        prefix: str, source_label: str, summary_name: str, node_name: str, source_type: str
    ) -> None:
        summary = _read_table_if_present(hyper_tables / summary_name)
        members = _read_table_if_present(hyper_tables / node_name)
        if summary.empty:
            return
        model = "JCR_Q" if source_type == "full_JCR" else "IF_year"
        source_data = data.subset_pmids(quality_subset_mask(data, model))
        if "formal_community_confirmed" in summary:
            summary = summary[summary.formal_community_confirmed.map(_bool_value)].copy()
        if "formal_community_confirmed" in members:
            members = members[members.formal_community_confirmed.map(_bool_value)].copy()
        summary_by_id = {
            str(row.community_id): row._asdict() for row in summary.itertuples(index=False)
        }
        member_sets = (
            {
                str(key): set(group.node_id.astype(str))
                for (key, group) in members.groupby("significance_block_id", sort=False)
            }
            if "significance_block_id" in members.columns
            else {}
        )
        display_map = {
            community: f"{prefix}{index}"
            for (index, community) in enumerate(
                sorted(summary_by_id, key=_natural_structure_key), start=1
            )
        }
        for community in sorted(summary_by_id, key=_natural_structure_key):
            row = summary_by_id[community]
            records.append(
                _unified_record(
                    source_data,
                    structure_uid=f"{source_type}:{community}",
                    display_id=display_map[community],
                    source_type=source_type,
                    source_label=source_label,
                    original_id=community,
                    interval_label=TIME.text("全量2001–2025"),
                    nodes=member_sets.get(community, set()),
                    top15=_unique_ids(row.get("core_node_ids", ""), 15),
                    summary_row=row,
                    source_definition=f"全量数据{source_label}结构块；作为 S 无法直接对齐时的第二层原始结构空间。",
                )
            )

    add_weighted(
        "J",
        "JCR加权",
        "22b_探索性质量加权_JCR_Q_正式候选社群清单.csv",
        "22b_探索性质量加权_JCR_Q_正式候选社群节点.csv",
        "full_JCR",
    )
    add_weighted(
        "I",
        "IF加权",
        "22b_探索性质量加权_IF_year_正式候选社群清单.csv",
        "22b_探索性质量加权_IF_year_正式候选社群节点.csv",
        "full_IF",
    )
    hist_summary = _read_table_if_present(out.tables / "09_历史累积S结构块.csv")
    hist_members = _read_table_if_present(out.tables / "09_历史累积S结构块节点.csv")
    if not hist_summary.empty:
        members_by_period = (
            {
                (_safe_int(end), str(community)): set(part.node_id.astype(str))
                for ((end, community), part) in hist_members.groupby(
                    ["snapshot_end", "significance_block_id"], sort=False
                )
            }
            if not hist_members.empty
            and {"snapshot_end", "significance_block_id"}.issubset(hist_members)
            else {}
        )
        history_label = "独立历史区间 S" if TIME.history_disjoint else "历史累积 S"
        for row in hist_summary.itertuples(index=False):
            end = _safe_int(getattr(row, "snapshot_end", 0))
            start = _safe_int(getattr(row, "snapshot_start", 0))
            community = str(row.community_id)
            nodes = members_by_period.get((end, community), set())
            records.append(
                _unified_record(
                    data,
                    structure_uid=f"historical:{end}:{community}",
                    display_id=f"H{end}_{community}",
                    source_type="historical",
                    source_label=f"{history_label} {start}–{end}",
                    original_id=community,
                    interval_label=f"{start}–{end}",
                    nodes=nodes,
                    top15=_unique_ids(getattr(row, "top15_node_ids", ""), 15),
                    summary_row=row._asdict(),
                    snapshot_start=start,
                    snapshot_end=end,
                    source_definition=f"{history_label}快照，应用与正式 S 一致的发现后结构门槛。",
                )
            )
    return records


def _reference_led_one_to_one_claims(
    references: list[dict[str, Any]],
    candidate_pool: dict[str, dict[str, Any]],
    *,
    find: Any,
    union: Any,
    members_by_root: dict[str, set[str]],
    slot_by_uid: dict[str, str],
    assignments: dict[str, dict[str, Any]],
    stage: str,
    status: str,
    order_start: int = 0,
) -> int:
    available = {uid: record for (uid, record) in candidate_pool.items() if uid not in assignments}
    ordered_references = sorted(
        references,
        key=lambda record: (
            -int(record.get("node_count", 0)),
            _natural_structure_key(record.get("display_structure_id", "")),
        ),
    )
    order = order_start
    for reference in ordered_references:
        root = find(reference["structure_uid"])
        occupied_slots = {slot_by_uid[member_uid] for member_uid in members_by_root[root]}
        ranked = list(dict.fromkeys(reference.get("top15_node_ids", [])[:15]))
        best: tuple[tuple[int, int, tuple[int, str]], dict[str, Any], list[str]] | None = None
        for cand_uid, candidate in available.items():
            if cand_uid == reference["structure_uid"]:
                continue
            candidate_root = find(cand_uid)
            if candidate_root == root or any(
                (
                    slot_by_uid[member_uid] in occupied_slots
                    for member_uid in members_by_root[candidate_root]
                )
            ):
                continue
            hits = [node for node in ranked if node in candidate["nodes"]]
            score = len(hits)
            if score < 1:
                continue
            key = (
                -score,
                -int(candidate.get("node_count", 0)),
                _natural_structure_key(candidate.get("display_structure_id", "")),
            )
            if best is None or key < best[0]:
                best = (key, candidate, hits)
        if best is None:
            continue
        (_, candidate, hits) = best
        metrics = {
            "score": int(len(hits)),
            "source_top15_count": int(len(ranked)),
            "fraction": float(len(hits) / max(len(ranked), 1)),
            "hits": hits,
            "candidate_count": int(len(available)),
            "claim_reference_structure_id": str(reference.get("display_structure_id", "")),
            "claim_reference_source_type": str(reference.get("source_type", "")),
        }
        order += 1
        assignments[candidate["structure_uid"]] = _apply_alignment_result(
            candidate, reference, metrics, stage, order, status
        )
        del available[candidate["structure_uid"]]
        union(candidate["structure_uid"], reference["structure_uid"])
    return order


def _cross_model_weighted_pairs(
    unmatched_jcr: list[dict[str, Any]], unmatched_if: list[dict[str, Any]]
) -> list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]]:
    records = list(unmatched_jcr) + list(unmatched_if)
    others = {"full_JCR": unmatched_if, "full_IF": unmatched_jcr}
    claimed: set[str] = set()
    pairs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    ordered = sorted(
        records,
        key=lambda record: (
            -int(record.get("node_count", 0)),
            _natural_structure_key(record.get("display_structure_id", "")),
        ),
    )
    for record in ordered:
        uid = record["structure_uid"]
        if uid in claimed:
            continue
        ranked = list(dict.fromkeys(record.get("top15_node_ids", [])[:15]))
        best: (
            tuple[tuple[int, int, tuple[int, str]], dict[str, Any], list[str], list[str]] | None
        ) = None
        for candidate in others[record["source_type"]]:
            if candidate["structure_uid"] in claimed:
                continue
            forward = [node for node in ranked if node in candidate["nodes"]]
            backward_ranked = list(dict.fromkeys(candidate.get("top15_node_ids", [])[:15]))
            backward = [node for node in backward_ranked if node in record["nodes"]]
            score = len(forward) + len(backward)
            if score < 1:
                continue
            key = (
                -score,
                -int(candidate.get("node_count", 0)),
                _natural_structure_key(candidate.get("display_structure_id", "")),
            )
            if best is None or key < best[0]:
                best = (key, candidate, forward, backward)
        if best is None:
            continue
        (_, candidate, forward, backward) = best
        claimed.add(uid)
        claimed.add(candidate["structure_uid"])
        if record["source_type"] == "full_JCR":
            (jcr_record, if_record) = (record, candidate)
            (jcr_hits, if_hits) = (forward, backward)
        else:
            (if_record, jcr_record) = (record, candidate)
            (if_hits, jcr_hits) = (forward, backward)
        jcr_metrics = {
            "score": int(len(jcr_hits)),
            "source_top15_count": int(len(jcr_record.get("top15_node_ids", []))),
            "fraction": float(len(jcr_hits) / max(len(jcr_record.get("top15_node_ids", [])), 1)),
            "hits": jcr_hits,
            "candidate_count": len(others["full_JCR"]),
        }
        if_metrics = {
            "score": int(len(if_hits)),
            "source_top15_count": int(len(if_record.get("top15_node_ids", []))),
            "fraction": float(len(if_hits) / max(len(if_record.get("top15_node_ids", [])), 1)),
            "hits": if_hits,
            "candidate_count": len(others["full_IF"]),
        }
        pairs.append((jcr_record, if_record, jcr_metrics, if_metrics))
    return pairs


def _apply_alignment_result(
    source: dict[str, Any],
    base: dict[str, Any] | None,
    metrics: dict[str, Any],
    stage: str,
    order: int,
    status: str,
) -> dict[str, Any]:
    source_nodes = set(source.get("nodes", set()))
    if base is None:
        overlap = 0
        jaccard = 0.0
        base_id = ""
        base_type = ""
        base_count = 0
        base_pmids = 0
        base_top15 = []
    else:
        base_nodes = set(base.get("nodes", set()))
        overlap = len(source_nodes & base_nodes)
        jaccard = overlap / max(len(source_nodes | base_nodes), 1)
        base_id = str(base.get("display_structure_id", ""))
        base_type = str(base.get("source_type", ""))
        base_count = int(base.get("node_count", 0))
        base_pmids = int(base.get("all_node_unique_all_paper_pmid_count", 0))
        base_top15 = list(base.get("top15_node_names", []))
    return {
        "matched_base_structure_id": base_id,
        "matched_base_source_type": base_type,
        "matched_base_node_count": base_count,
        "matched_base_unique_pmid_count": base_pmids,
        "matched_base_top15_node_names": " | ".join(base_top15),
        "alignment_stage": stage,
        "alignment_status": status,
        "matching_order_by_source_node_count": order,
        "top15_presence_score": int(metrics.get("score", 0)),
        "top15_source_node_count": int(metrics.get("source_top15_count", 0)),
        "top15_presence_fraction": float(metrics.get("fraction", 0.0)),
        "matched_top15_node_ids": " | ".join(metrics.get("hits", [])),
        "candidate_count_at_stage": int(metrics.get("candidate_count", 0)),
        "all_node_overlap": int(overlap),
        "all_node_jaccard": float(jaccard),
    }


def _canonical_edge(
    row: Any,
    first: str = "start_node_id",
    second: str = "end_node_id",
    relation_column: str = "edge_orientation",
) -> tuple[str, str, str] | None:
    left = getattr(row, first, None)
    right = getattr(row, second, None)
    relation = str(getattr(row, relation_column, "")).strip().lower()
    if left is None or right is None or str(left) == "nan" or (str(right) == "nan"):
        return None
    if relation in {"horizontal", "horizontal_same_level_pmid_chord"}:
        return ("horizontal",) + tuple(sorted((str(left), str(right))))
    if (
        relation in {"vertical", "vertical_direct_parent_child", "direct_parent_child"}
        or "vertical" in relation
    ):
        return ("vertical",) + tuple(sorted((str(left), str(right))))
    return None


def _record_edge_sets_from_rows(
    records: list[dict[str, Any]],
    edge_rows: pd.DataFrame,
    first: str = "start_node_id",
    second: str = "end_node_id",
    relation_column: str = "edge_orientation",
    group_column: str | None = None,
) -> dict[str, dict[str, set[tuple[str, str, str]]]]:
    result = {
        record["structure_uid"]: {"horizontal": set(), "vertical": set()} for record in records
    }
    if edge_rows.empty:
        return result
    edge_list: list[tuple[tuple[str, str, str], str | None]] = []
    for row in edge_rows.itertuples(index=False):
        edge = _canonical_edge(row, first, second, relation_column)
        if edge is None:
            continue
        group = (
            str(getattr(row, group_column)) if group_column and hasattr(row, group_column) else None
        )
        edge_list.append((edge, group))
    for record in records:
        nodes = record["nodes"]
        group_id = str(record.get("source_community_id", ""))
        for edge, row_group in edge_list:
            if (
                row_group is not None
                and record["source_type"] in {"full_S", "full_JCR", "full_IF"}
                and (row_group not in {group_id, record["display_structure_id"]})
            ):
                continue
            (_, left, right) = edge
            if left in nodes and right in nodes:
                result[record["structure_uid"]][edge[0]].add(edge)
    return result


def _historical_edge_sets(
    data: TopicTreeDataset, records: list[dict[str, Any]]
) -> dict[str, dict[str, set[tuple[str, str, str]]]]:
    result = {
        record["structure_uid"]: {"horizontal": set(), "vertical": set()}
        for record in records
        if record["source_type"] == "historical"
    }
    if not result:
        return result
    ends = sorted(
        {
            _safe_int(record.get("snapshot_end"))
            for record in records
            if record["source_type"] == "historical"
        }
    )
    for end in ends:
        snapshot_records = [
            record
            for record in records
            if record["source_type"] == "historical"
            and _safe_int(record.get("snapshot_end")) == end
        ]
        if not snapshot_records:
            continue
        start = TIME.snapshot_start(end)
        print(f"[统一对齐] 核验 {start}–{end} 年结构的内部显著弦", flush=True)
        snapshot = TopicTreeDataset(data.tree_path, data.papers_path, start, end)
        graph = build_pmid_hypergraph(snapshot, include_catalogue=False)
        calibration = levelwise_pmid_significance(snapshot, graph)
        vertical = significant_vertical_evidence(snapshot, graph, calibration["active_sources"])
        horizontal_rows: list[tuple[str, str, str]] = []
        horizontal = calibration.get("horizontal", pd.DataFrame())
        if not horizontal.empty and "significant_horizontal_relation" in horizontal:
            for row in horizontal[
                horizontal.significant_horizontal_relation.astype(bool)
            ].itertuples(index=False):
                left = graph.ids[int(row.node_1_index)]
                right = graph.ids[int(row.node_2_index)]
                horizontal_rows.append(("horizontal",) + tuple(sorted((str(left), str(right)))))
        vertical_rows: list[tuple[str, str, str]] = []
        if not vertical.empty and "significant_vertical_relation" in vertical:
            for row in vertical[vertical.significant_vertical_relation.astype(bool)].itertuples(
                index=False
            ):
                left = graph.ids[int(row.parent_index)]
                right = graph.ids[int(row.child_index)]
                vertical_rows.append(("vertical",) + tuple(sorted((str(left), str(right)))))
        for record in snapshot_records:
            nodes = record["nodes"]
            result[record["structure_uid"]]["horizontal"].update(
                (edge for edge in horizontal_rows if edge[1] in nodes and edge[2] in nodes)
            )
            result[record["structure_uid"]]["vertical"].update(
                (edge for edge in vertical_rows if edge[1] in nodes and edge[2] in nodes)
            )
        del snapshot, graph, calibration, vertical, horizontal
    return result


def _build_source_edge_sets(
    out: Output, data: TopicTreeDataset, records: list[dict[str, Any]]
) -> dict[str, dict[str, set[tuple[str, str, str]]]]:
    result = {
        record["structure_uid"]: {"horizontal": set(), "vertical": set()} for record in records
    }
    hyper_tables = artifact_directory(out.root.parent / "03_hypergraph" / "tables")
    groups = {
        "full_S": (
            "16_S社群_显著性筛选弦列表.csv",
            "start_node_id",
            "end_node_id",
            "edge_orientation",
        ),
        "full_JCR": (
            "22b_探索性质量加权_JCR_Q_显著弦清单.csv",
            "start_node_id",
            "end_node_id",
            "edge_orientation",
        ),
        "full_IF": (
            "22b_探索性质量加权_IF_year_显著弦清单.csv",
            "start_node_id",
            "end_node_id",
            "edge_orientation",
        ),
    }
    for source_type, (filename, first, second, relation) in groups.items():
        source_records = [record for record in records if record["source_type"] == source_type]
        path = hyper_tables / filename
        rows = (
            pd.read_csv(path, usecols=[first, second, relation])
            if path.is_file()
            else pd.DataFrame()
        )
        assigned = _record_edge_sets_from_rows(source_records, rows, first, second, relation)
        for key, value in assigned.items():
            result[key]["horizontal"].update(value["horizontal"])
            result[key]["vertical"].update(value["vertical"])
    del rows
    historical = _historical_edge_sets(data, records)
    for key, value in historical.items():
        result[key]["horizontal"].update(value["horizontal"])
        result[key]["vertical"].update(value["vertical"])
    return result


def _compact_interval_label(record: dict[str, Any]) -> str:
    if record["source_type"] == "full_S":
        return "正式s"
    if record["source_type"] == "full_JCR":
        return "JCR加权"
    if record["source_type"] == "full_IF":
        return "IF加权"
    end = _safe_int(record.get("snapshot_end"))
    labels = TIME.history_slots
    return labels.get(end, str(record.get("interval_label", f"历史{end}")))


def _compact_source_id(record: dict[str, Any]) -> str:
    if record["source_type"] == "historical":
        return str(record["source_community_id"])
    return str(record["display_structure_id"])


SLOT_ORDER = [
    "正式s",
    "JCR加权",
    "IF加权",
    *(TIME.history_slots[end] for end in reversed(TIME.snapshot_ends)),
]

SLOT_COLUMN_NAMES = {slot: (f"{slot}结构编号", f"{slot}前15名节点名称") for slot in SLOT_ORDER}
SLOT_COLUMN_NAMES["正式s"] = ("正式s结构块编号", "正式s结构块前15名节点名称")


def source_nesting(
    out: Output, data: TopicTreeDataset, records: list[dict[str, Any]]
) -> pd.DataFrame:
    from topic_tree_analysis import (
        _community_nesting_candidates,
        _compact_subtree_intervals,
        _select_direct_community_parents,
        _tree_euler_intervals,
    )

    parents: dict[str, str] = {}
    groups: dict[tuple[str, int | str], dict[str, set[str]]] = {}
    formal = {}
    for record in records:
        uid, kind = record["structure_uid"], record["source_type"]
        if kind == "full_S":
            formal[record["source_community_id"]] = uid
        else:
            snapshot = record["snapshot_end"] if kind == "historical" else ""
            groups.setdefault((kind, snapshot), {})[uid] = record["nodes"]
    if formal:
        observed = pd.read_csv(
            out.root.parent / "03_hypergraph" / "tables" / "20_S正式社群_嵌套层级.csv",
            usecols=["community_id", "direct_parent_community_id"],
            dtype=str,
            keep_default_na=False,
        )
        if set(observed.community_id) != set(formal):
            raise ValueError(
                "The observed nesting table does not cover the full set of formal structures."
            )
        parents.update(
            (formal[row.community_id], formal[row.direct_parent_community_id])
            for row in observed.itertuples(index=False)
            if row.direct_parent_community_id
        )
    if groups:
        entry, exit_ = _tree_euler_intervals(data)
        for members in groups.values():
            intervals = {
                uid: _compact_subtree_intervals(nodes, entry, exit_)
                for uid, nodes in members.items()
            }
            extent = {uid: int((ends - starts).sum()) for uid, (starts, ends) in intervals.items()}
            direct = _select_direct_community_parents(
                _community_nesting_candidates(data.paths, members, extent)
            )
            if not direct.empty:
                parents.update(
                    zip(direct.child_community_id, direct.parent_community_id, strict=True)
                )
    depth: dict[str, int] = {}

    def nesting_level(uid: str) -> int:
        if uid not in depth:
            depth[uid] = nesting_level(parents[uid]) + 1 if uid in parents else 1
        return depth[uid]

    return pd.DataFrame(
        [
            (
                record["structure_uid"],
                record["source_type"],
                record["snapshot_end"],
                nesting_level(record["structure_uid"]),
                parents.get(record["structure_uid"], ""),
            )
            for record in records
        ],
        columns=["structure_uid", "source_type", "snapshot_end", "nesting_level", "parent_uid"],
    )


def _compact_structure_columns(
    records: list[dict[str, Any]],
    edge_sets: dict[str, dict[str, set[tuple[str, str, str]]]],
    find: Any,
) -> pd.DataFrame:
    slot_order = {slot: index for (index, slot) in enumerate(SLOT_ORDER)}
    components: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        components.setdefault(find(record["structure_uid"]), []).append(record)

    def component_sort_key(members: list[dict[str, Any]]) -> tuple[int, tuple[int, str]]:
        present = [
            slot
            for slot in SLOT_ORDER
            if any((_compact_interval_label(record) == slot for record in members))
        ]
        first_slot = slot_order.get(present[0], 99) if present else 99
        natural = _natural_structure_key(
            min((str(record.get("display_structure_id", "")) for record in members), default="")
        )
        return (first_slot, natural)

    component_rows: list[dict[str, Any]] = []
    for members in sorted(components.values(), key=component_sort_key):
        by_slot: dict[str, dict[str, Any] | None] = dict.fromkeys(SLOT_ORDER)
        for member in members:
            slot = _compact_interval_label(member)
            if slot not in by_slot or by_slot[slot] is not None:
                raise ValueError(
                    f"统一对齐的来源槽位缺失或冲突：{slot}，结构 {member['structure_uid']}。"
                )
            by_slot[slot] = member
        row: dict[str, Any] = {"整合结构块编号": f"U{len(component_rows) + 1}"}
        for slot in SLOT_ORDER:
            (id_column, name_column) = SLOT_COLUMN_NAMES[slot]
            member = by_slot[slot]
            if member is None:
                row[id_column] = ""
                row[name_column] = ""
            else:
                row[id_column] = _compact_source_id(member)
                row[name_column] = " | ".join(member["top15_node_names"])
        for left_index, left in enumerate(SLOT_ORDER):
            left_member = by_slot[left]
            for right in SLOT_ORDER[left_index + 1 :]:
                right_member = by_slot[right]
                prefix = f"{left}vs{right}"
                if left_member is None or right_member is None:
                    continue
                left_nodes = left_member["nodes"]
                right_nodes = right_member["nodes"]
                common_nodes = len(left_nodes & right_nodes)
                node_jaccard = common_nodes / max(len(left_nodes | right_nodes), 1)
                left_edges = edge_sets.get(
                    left_member["structure_uid"], {"horizontal": set(), "vertical": set()}
                )
                right_edges = edge_sets.get(
                    right_member["structure_uid"], {"horizontal": set(), "vertical": set()}
                )
                row[f"{prefix}Jaccard"] = float(node_jaccard)
                row[f"{prefix}相同节点数"] = int(common_nodes)
                row[f"{prefix}相同纵向边数"] = int(
                    len(left_edges["vertical"] & right_edges["vertical"])
                )
                row[f"{prefix}相同横向边数"] = int(
                    len(left_edges["horizontal"] & right_edges["horizontal"])
                )
        component_rows.append(row)
    compact = pd.DataFrame(component_rows)
    if compact.empty:
        return compact
    ordered_columns = ["整合结构块编号"]
    for slot in SLOT_ORDER:
        (id_column, name_column) = SLOT_COLUMN_NAMES[slot]
        ordered_columns.append(id_column)
        ordered_columns.append(name_column)
    pair_columns: list[str] = []
    for left_index, left in enumerate(SLOT_ORDER):
        for right in SLOT_ORDER[left_index + 1 :]:
            prefix = f"{left}vs{right}"
            pair_columns.extend(
                [
                    f"{prefix}Jaccard",
                    f"{prefix}相同节点数",
                    f"{prefix}相同纵向边数",
                    f"{prefix}相同横向边数",
                ]
            )
    missing_columns = [column for column in ordered_columns + pair_columns if column not in compact]
    if missing_columns:
        compact = pd.concat(
            [compact, pd.DataFrame("", index=compact.index, columns=missing_columns)], axis=1
        )
    return compact[ordered_columns + pair_columns]


def build_unified_structure_alignment(out: Output, data: TopicTreeDataset) -> dict[str, Any]:
    records = _build_unified_structure_records(out, data)
    if not records:
        empty = pd.DataFrame()
        out.table(empty, "21_所有年度与全量S_JCR_IF_结构身份统一对齐")
        out.table(empty, "21_统一对齐汇总")
        return {"record_count": 0, "matched_count": 0}
    uid_map = {record["structure_uid"]: record for record in records}
    slot_by_uid = {uid: _compact_interval_label(record) for (uid, record) in uid_map.items()}
    by_type: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_type.setdefault(record["source_type"], []).append(record)
    s_records = by_type.get("full_S", [])
    jcr_records = by_type.get("full_JCR", [])
    if_records = by_type.get("full_IF", [])
    historical_records = by_type.get("historical", [])
    assignments: dict[str, dict[str, Any]] = {}
    parent: dict[str, str] = {uid: uid for uid in uid_map}
    members_by_root: dict[str, set[str]] = {uid: {uid} for uid in uid_map}

    def find(uid: str) -> str:
        parent.setdefault(uid, uid)
        while parent[uid] != uid:
            parent[uid] = parent[parent[uid]]
            uid = parent[uid]
        return uid

    def union(left: str, right: str) -> None:
        (root_left, root_right) = (find(left), find(right))
        if root_left == root_right:
            return
        left_slots = {slot_by_uid[member] for member in members_by_root[root_left]}
        right_slots = {slot_by_uid[member] for member in members_by_root[root_right]}
        if left_slots & right_slots:
            raise ValueError(f"统一对齐不能合并含相同来源槽位的两个身份：{left}、{right}。")
        parent[root_right] = root_left
        members_by_root[root_left] |= members_by_root[root_right]
        del members_by_root[root_right]

    order = 0
    source_pools: list[list[dict[str, Any]]] = [jcr_records, if_records]
    for end in sorted({_safe_int(record.get("snapshot_end")) for record in historical_records}):
        source_pools.append(
            [
                record
                for record in historical_records
                if _safe_int(record.get("snapshot_end")) == end
            ]
        )
    for source_pool in source_pools:
        if not source_pool:
            continue
        order = _reference_led_one_to_one_claims(
            s_records,
            {record["structure_uid"]: record for record in source_pool},
            find=find,
            union=union,
            members_by_root=members_by_root,
            slot_by_uid=slot_by_uid,
            assignments=assignments,
            stage="full_data_S_primary",
            status="aligned_to_full_S",
            order_start=order,
        )
    for record in s_records:
        metrics = {
            "score": len(record["top15_node_ids"]),
            "source_top15_count": len(record["top15_node_ids"]),
            "fraction": 1.0,
            "hits": record["top15_node_ids"],
            "candidate_count": 1,
        }
        assignments[record["structure_uid"]] = _apply_alignment_result(
            record, record, metrics, "primary_S_identity", 0, "primary_full_S"
        )
    weighted_unmatched = [
        record for record in jcr_records + if_records if record["structure_uid"] not in assignments
    ]
    unmatched_jcr = [record for record in weighted_unmatched if record["source_type"] == "full_JCR"]
    unmatched_if = [record for record in weighted_unmatched if record["source_type"] == "full_IF"]
    for jcr_record, if_record, jcr_metrics, if_metrics in _cross_model_weighted_pairs(
        unmatched_jcr, unmatched_if
    ):
        order += 1
        assignments[jcr_record["structure_uid"]] = _apply_alignment_result(
            jcr_record,
            if_record,
            jcr_metrics,
            "weighted_cross_model_fallback",
            order,
            "aligned_to_weighted_fallback",
        )
        order += 1
        assignments[if_record["structure_uid"]] = _apply_alignment_result(
            if_record,
            jcr_record,
            if_metrics,
            "weighted_cross_model_fallback",
            order,
            "aligned_to_weighted_fallback",
        )
        union(jcr_record["structure_uid"], if_record["structure_uid"])
    for record in sorted(
        weighted_unmatched,
        key=lambda item: (-int(item.get("node_count", 0)), item["structure_uid"]),
    ):
        if record["structure_uid"] in assignments:
            continue
        order += 1
        assignments[record["structure_uid"]] = _apply_alignment_result(
            record,
            record,
            {
                "score": 0,
                "source_top15_count": len(record["top15_node_ids"]),
                "fraction": 0.0,
                "hits": [],
                "candidate_count": 0,
            },
            "weighted_self_anchor",
            order,
            "weighted_unmatched_anchor",
        )
    weighted_anchors = jcr_records + if_records
    fallback_pools: list[list[dict[str, Any]]] = []
    for end in sorted(
        {_safe_int(record.get("snapshot_end")) for record in historical_records}, reverse=True
    ):
        fallback_pools.append(
            [
                record
                for record in historical_records
                if _safe_int(record.get("snapshot_end")) == end
            ]
        )
    for source_pool in fallback_pools:
        residual = {
            record["structure_uid"]: record
            for record in source_pool
            if record["structure_uid"] not in assignments
        }
        if not residual:
            continue
        order = _reference_led_one_to_one_claims(
            weighted_anchors,
            residual,
            find=find,
            union=union,
            members_by_root=members_by_root,
            slot_by_uid=slot_by_uid,
            assignments=assignments,
            stage="weighted_fallback_after_S",
            status="aligned_to_weighted_fallback",
            order_start=order,
        )
    residual = {
        uid: record
        for (uid, record) in uid_map.items()
        if uid not in assignments and record["source_type"] in {"historical"}
    }
    for end in sorted({int(record["snapshot_end"]) for record in historical_records}, reverse=True):
        if not residual:
            break
        references = [record for record in historical_records if int(record["snapshot_end"]) == end]
        if not references:
            continue
        order = _reference_led_one_to_one_claims(
            references,
            residual,
            find=find,
            union=union,
            members_by_root=members_by_root,
            slot_by_uid=slot_by_uid,
            assignments=assignments,
            stage="historical_fallback_recent_to_old",
            status="aligned_to_historical_fallback",
            order_start=order,
        )
        residual = {uid: record for (uid, record) in residual.items() if uid not in assignments}
    residual = {uid: record for (uid, record) in uid_map.items() if uid not in assignments}
    for record in sorted(
        residual.values(), key=lambda item: _natural_structure_key(item["display_structure_id"])
    ):
        order += 1
        assignments[record["structure_uid"]] = _apply_alignment_result(
            record,
            None,
            {
                "score": 0,
                "source_top15_count": len(record["top15_node_ids"]),
                "fraction": 0.0,
                "hits": [],
                "candidate_count": 0,
            },
            "unmatched_zero_score",
            order,
            "unmatched_no_positive_claim",
        )
    source_order = {
        "full_S": 0,
        "full_JCR": 1,
        "full_IF": 2,
        "historical": 3,
    }
    rows: list[dict[str, Any]] = []
    for position, record in enumerate(
        sorted(
            records,
            key=lambda item: (
                source_order.get(item["source_type"], 99),
                _safe_int(item.get("snapshot_end"), 9999),
                _natural_structure_key(item["display_structure_id"]),
            ),
        ),
        start=1,
    ):
        alignment = assignments[record["structure_uid"]]
        base_type = alignment.get("matched_base_source_type", "")
        base_id = alignment.get("matched_base_structure_id", "")
        lineage_id = (
            f"{base_type}:{base_id}" if base_id else f"unmatched:{record['display_structure_id']}"
        )
        rows.append(
            {
                "全表唯一行号": int(position),
                "structure_uid": record["structure_uid"],
                "source_type": record["source_type"],
                "source_label": record["source_label"],
                "source_structure_id": record["display_structure_id"],
                "source_community_id": record["source_community_id"],
                "interval_label": record["interval_label"],
                "snapshot_start": record["snapshot_start"],
                "snapshot_end": record["snapshot_end"],
                "source_node_count": record["node_count"],
                "source_summary_node_count": record["summary_node_count"],
                "source_unique_pmid_count": record["all_node_unique_all_paper_pmid_count"],
                "source_summary_unique_pmid_count": record[
                    "summary_all_node_unique_all_paper_pmid_count"
                ],
                "source_internal_chord_count": record["internal_chord_count"],
                "source_internal_horizontal_chord_count": record["internal_horizontal_chord_count"],
                "source_internal_vertical_chord_count": record["internal_vertical_chord_count"],
                "source_classification_path_count": record["classification_path_count"],
                "source_top15_node_ids": " | ".join(record["top15_node_ids"]),
                "source_top15_node_names": " | ".join(record["top15_node_names"]),
                "matched_base_identity": lineage_id,
                **alignment,
                "source_definition": record["source_definition"],
            }
        )
    aligned_table = pd.DataFrame(rows)
    if not aligned_table.empty:
        aligned_table["is_primary_full_S_identity"] = aligned_table.matched_base_source_type.eq(
            "full_S"
        )
        aligned_table["is_positive_claim"] = aligned_table.top15_presence_score.ge(1)
        aligned_table["_source_sort_order"] = aligned_table.source_type.map(source_order).fillna(99)
        aligned_table["_end_sort_order"] = pd.to_numeric(
            aligned_table.snapshot_end, errors="coerce"
        ).fillna(9999)
        aligned_table = (
            aligned_table.sort_values(
                [
                    "_source_sort_order",
                    "_end_sort_order",
                    "source_node_count",
                    "source_structure_id",
                ],
                ascending=[True, True, False, True],
                kind="stable",
            )
            .drop(columns=["_source_sort_order", "_end_sort_order"])
            .reset_index(drop=True)
        )
    out.table(aligned_table, "21_统一对齐明细审计")
    out.table(source_nesting(out, data, records), "21_来源内直接嵌套关系")
    del rows
    edge_sets = _build_source_edge_sets(out, data, records)
    compact_table = _compact_structure_columns(records, edge_sets, find)
    out.table(compact_table, "21_所有年度与全量S_JCR_IF_结构身份统一对齐")
    if aligned_table.empty:
        summary = pd.DataFrame()
    else:
        summary = (
            aligned_table.groupby(
                ["source_type", "alignment_status", "alignment_stage"], dropna=False
            )
            .agg(
                structure_count=("structure_uid", "size"),
                positive_claim_count=("is_positive_claim", "sum"),
                median_top15_presence_score=("top15_presence_score", "median"),
                median_all_node_jaccard=("all_node_jaccard", "median"),
                median_source_node_count=("source_node_count", "median"),
            )
            .reset_index()
        )
        summary = summary.sort_values(["source_type", "alignment_stage"], kind="stable")
    out.table(summary, "21_统一对齐汇总")
    return {
        "record_count": int(len(aligned_table)),
        "compact_identity_count": int(len(compact_table)),
        "positive_claim_count": int(aligned_table.is_positive_claim.sum())
        if not aligned_table.empty
        else 0,
        "direct_full_S_identity_count": int(aligned_table.is_primary_full_S_identity.sum())
        if not aligned_table.empty
        else 0,
        "unmatched_count": int((~aligned_table.is_positive_claim).sum())
        if not aligned_table.empty
        else 0,
        "source_counts": aligned_table.source_type.value_counts().to_dict()
        if not aligned_table.empty
        else {},
    }

from topic_tree_analysis import (
    apply_posthoc_community_screen,
    build_community_catalog,
    build_readable_pmid_chord_list,
    significant_pmid_blocks,
)



SEED = 20260913
OBSERVATION_END = TIME.observation_end

def _snapshot_blocks(
    tree_path: Path, papers_path: Path, start: int | None, end: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, set[str]], pd.DataFrame]:
    data = TopicTreeDataset(tree_path, papers_path, start, end)
    graph = build_pmid_hypergraph(data)
    calibration = levelwise_pmid_significance(data, graph)
    vertical = significant_vertical_evidence(data, graph, calibration["active_sources"])
    (members, blocks, _, resolution) = significant_pmid_blocks(
        data, graph, calibration["horizontal"], vertical, seed
    )
    chords = build_readable_pmid_chord_list(
        data,
        graph,
        calibration["horizontal"],
        vertical,
        members,
        structure="S_snapshot",
        membership_column="significance_block_id",
        status_column="node_status",
    )
    (summary, _, _, _) = build_community_catalog(
        data,
        graph,
        members,
        "significance_block_id",
        chords,
        calibration["active_sources"],
        structure="S_snapshot",
    )
    (screened_summary, confirmed) = apply_posthoc_community_screen(summary)
    screened_summary.insert(
        0, "snapshot_start", int(start if start is not None else data.year_values.min())
    )
    screened_summary.insert(1, "snapshot_end", int(end))
    snapshot = "period_only" if TIME.history_disjoint else "cumulative"
    screened_summary.insert(2, "snapshot_type", snapshot)
    block_rows: list[dict[str, Any]] = []
    sets: dict[str, set[str]] = {}
    members_by_block = members.groupby("significance_block_id", sort=False).indices
    for row in blocks[blocks.significance_block_id.astype(str).isin(confirmed)].itertuples(
        index=False
    ):
        community = str(row.significance_block_id)
        node_part = members.iloc[members_by_block[community]]
        ordered = node_part.sort_values(
            ["significant_horizontal_degree", "significant_vertical_degree", "level", "node_id"],
            ascending=[False, False, True, True],
            kind="stable",
        )
        node_ids = ordered.node_id.astype(str).tolist()
        sets[community] = set(node_ids)
        block_rows.append(
            {
                "snapshot_type": snapshot,
                "snapshot_start": int(start if start is not None else data.year_values.min()),
                "snapshot_end": int(end),
                "community_id": community,
                "node_count": int(len(node_ids)),
                "lowest_level": int(row.lowest_level),
                "highest_level": int(row.highest_level),
                "level_distribution": row.levels_present,
                "significant_horizontal_relations": int(row.significant_horizontal_relations),
                "significant_direct_parent_child_relations": int(
                    row.significant_direct_parent_child_relations
                ),
                "total_evidence_z": float(row.total_evidence_z),
                "top15_node_ids": " | ".join(node_ids[:15]),
                "top15_node_names": " | ".join((data.tree[node]["name"] for node in node_ids[:15])),
                "definition": f"独立执行 PMID 逐层校正、直接父子约束、Infomap 第{PROFILE.get('infomap_module_depth', 1)}层及正式 S 筛选。",
            }
        )
    block_table = pd.DataFrame(block_rows)
    members = members.copy()
    members.insert(0, "snapshot_type", snapshot)
    members.insert(1, "snapshot_start", int(start if start is not None else data.year_values.min()))
    members.insert(2, "snapshot_end", int(end))
    members = members[members.significance_block_id.astype(str).isin(confirmed)].copy()
    resolution.insert(0, "snapshot_type", snapshot)
    resolution.insert(
        1, "snapshot_start", int(start if start is not None else data.year_values.min())
    )
    resolution.insert(2, "snapshot_end", int(end))
    block_table.attrs["resolution"] = resolution
    return (block_table, members, sets, screened_summary)


def _snapshot_top15_ids(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return [item.strip() for item in str(value).split(" | ") if item.strip()]


def align_snapshot_blocks(
    snapshot_blocks: list[pd.DataFrame], snapshot_sets: list[dict[str, set[str]]]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for index in range(len(snapshot_blocks) - 1):
        (old_table, new_table) = (snapshot_blocks[index], snapshot_blocks[index + 1])
        (old_sets, new_sets) = (snapshot_sets[index], snapshot_sets[index + 1])
        old_meta = old_table.set_index("community_id").to_dict("index")
        new_meta = new_table.set_index("community_id").to_dict("index")
        remaining_targets = set(new_sets)
        old_order = sorted(
            old_sets,
            key=lambda community: (
                -int(old_meta[community].get("node_count", len(old_sets[community]))),
                str(community),
            ),
        )
        assigned_targets: set[str] = set()
        for match_order, old_id in enumerate(old_order, start=1):
            old_nodes = old_sets[old_id]
            ranked_top15 = _snapshot_top15_ids(old_meta[old_id].get("top15_node_ids", ""))[:15]
            if not ranked_top15:
                ranked_top15 = sorted(old_nodes)[:15]
            candidates: list[tuple[int, int, str, list[str]]] = []
            for new_id in sorted(remaining_targets):
                hits = [node for node in ranked_top15 if node in new_sets[new_id]]
                candidates.append((len(hits), len(new_sets[new_id]), new_id, hits))
            candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
            if not candidates or candidates[0][0] < 1:
                rows.append(
                    {
                        "from_snapshot": f"{old_meta[old_id]['snapshot_start']}-{old_meta[old_id]['snapshot_end']}",
                        "to_snapshot": f"{new_table.snapshot_start.iloc[0]}-{new_table.snapshot_end.iloc[0]}",
                        "from_community_id": old_id,
                        "to_community_id": "",
                        "event_type": "dissolution_or_unmatched",
                        "matching_method": "top15_presence_greedy_one_to_one",
                        "matching_order_by_source_node_count": match_order,
                        "top15_presence_score": 0,
                        "top15_source_node_count": len(ranked_top15),
                        "top15_presence_fraction": 0.0,
                        "matched_top15_node_ids": "",
                        "node_overlap": 0,
                        "node_jaccard": 0.0,
                        "from_node_count": int(len(old_nodes)),
                        "to_node_count": 0,
                        "jaccard_role": "report_only_not_used_for_matching",
                    }
                )
                continue
            (score, _, new_id, hits) = candidates[0]
            remaining_targets.remove(new_id)
            assigned_targets.add(new_id)
            new_nodes = new_sets[new_id]
            overlap = len(old_nodes & new_nodes)
            union = len(old_nodes | new_nodes)
            jaccard = overlap / max(union, 1)
            rows.append(
                {
                    "from_snapshot": f"{old_meta[old_id]['snapshot_start']}-{old_meta[old_id]['snapshot_end']}",
                    "to_snapshot": f"{new_meta[new_id]['snapshot_start']}-{new_meta[new_id]['snapshot_end']}",
                    "from_community_id": old_id,
                    "to_community_id": new_id,
                    "event_type": "best_match",
                    "matching_method": "top15_presence_greedy_one_to_one",
                    "matching_order_by_source_node_count": match_order,
                    "top15_presence_score": int(score),
                    "top15_source_node_count": int(len(ranked_top15)),
                    "top15_presence_fraction": float(score / max(len(ranked_top15), 1)),
                    "matched_top15_node_ids": " | ".join(hits),
                    "node_overlap": int(overlap),
                    "node_jaccard": float(jaccard),
                    "from_node_count": int(len(old_nodes)),
                    "to_node_count": int(len(new_nodes)),
                    "jaccard_role": "report_only_not_used_for_matching",
                }
            )
        for new_id in sorted(remaining_targets):
            new_nodes = new_sets[new_id]
            rows.append(
                {
                    "from_snapshot": f"{old_table.snapshot_start.iloc[0]}-{old_table.snapshot_end.iloc[0]}",
                    "to_snapshot": f"{new_meta[new_id]['snapshot_start']}-{new_meta[new_id]['snapshot_end']}",
                    "from_community_id": "",
                    "to_community_id": new_id,
                    "event_type": "birth_or_unmatched",
                    "matching_method": "top15_presence_greedy_one_to_one",
                    "matching_order_by_source_node_count": "",
                    "top15_presence_score": 0,
                    "top15_source_node_count": 0,
                    "top15_presence_fraction": 0.0,
                    "matched_top15_node_ids": "",
                    "node_overlap": 0,
                    "node_jaccard": 0.0,
                    "from_node_count": 0,
                    "to_node_count": int(len(new_nodes)),
                    "jaccard_role": "report_only_not_used_for_matching",
                }
            )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["split_signal"] = False
    result["merge_signal"] = False
    result["evolution_interpretation"] = np.select(
        [
            result.event_type.eq("birth_or_unmatched"),
            result.event_type.eq("dissolution_or_unmatched"),
        ],
        ["possible_birth", "possible_dissolution"],
        default="continuity_by_top15_presence",
    )
    return result


def run_historical_structures(
    tree_path: Path,
    papers_path: Path,
    output_root: Path,
    seed: int = SEED,
    skip_snapshots: bool = False,
) -> None:
    """Rebuild historical S snapshots and cross-source structural identities.

    The forecast model, forecast structure simulation, forecast-structure
    records and forecast alignment columns of the former temporal pipeline
    are not part of this entry.
    """
    output = Output(output_root)
    full_data = TopicTreeDataset(tree_path, papers_path, TIME.observation_start, OBSERVATION_END)
    output.json(
        {
            "pipeline": "fixed_topic_tree_historical_structures",
            "seed": seed,
            "observation_end": OBSERVATION_END,
            "infomap_module_depth": int(PROFILE.get("infomap_module_depth", 1)),
            "scope": "历史快照与跨来源结构身份；未来结构预测已从正式管线删除",
        },
        "00_历史结构运行清单",
    )
    if not skip_snapshots:
        snapshot_ends = list(TIME.snapshot_ends)
        snapshot_blocks: list[pd.DataFrame] = []
        snapshot_members: list[pd.DataFrame] = []
        snapshot_sets: list[dict[str, set[str]]] = []
        snapshot_resolution: list[pd.DataFrame] = []
        snapshot_screening: list[pd.DataFrame] = []
        for end in snapshot_ends:
            start = TIME.snapshot_start(end)
            print(f"[S结构快照] {start}–{end} 年重建", flush=True)
            (blocks, members, sets, screening) = _snapshot_blocks(
                tree_path, papers_path, start, end, seed + end
            )
            print(f"[S结构快照] {start}–{end} 年通过筛选 {len(blocks):,} 个结构", flush=True)
            snapshot_blocks.append(blocks)
            snapshot_members.append(members)
            snapshot_sets.append(sets)
            snapshot_resolution.append(blocks.attrs.get("resolution", pd.DataFrame()))
            snapshot_screening.append(screening)

        def cleared(frames):
            out_frames = []
            for frame in frames:
                clean = frame.copy()
                clean.attrs = {}
                out_frames.append(clean)
            return pd.concat(out_frames, ignore_index=True) if out_frames else pd.DataFrame()

        output.table(cleared(snapshot_blocks), "09_历史累积S结构块")
        output.table(cleared(snapshot_members), "09_历史累积S结构块节点")
        output.table(cleared(snapshot_resolution), "09_历史累积S结构块分辨率审计")
        output.table(cleared(snapshot_screening), "09_历史累积S结构块发现后筛选审计")
        aligned_history = align_snapshot_blocks(snapshot_blocks, snapshot_sets)
        output.table(aligned_history, "10_历史S结构块跨时间对齐与演化事件")

    unified_alignment_summary = build_unified_structure_alignment(output, full_data)
    output.json(unified_alignment_summary, "21_统一结构块对齐审计")
