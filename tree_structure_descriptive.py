from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

VERSION = "descriptive-statistics-v1"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def topology(data: Any) -> dict[str, Any]:
    ids = list(data.ids)
    index = {key: i for (i, key) in enumerate(ids)}
    children = [[index[c] for c in sorted(set(data.tree[key]["children_ids"]))] for key in ids]
    levels = np.asarray([int(data.tree[key]["level"]) for key in ids], dtype=int)
    parent = np.full(len(ids), -1, dtype=int)
    for i, cc in enumerate(children):
        for j in cc:
            if levels[j] <= levels[i]:
                raise ValueError(
                    "Descriptive Level analysis requires increasing parent-child levels."
                )
            parent[j] = i
    roots = [index[key] for key in data.roots]
    entry = np.empty(len(ids), dtype=int)
    exit_ = np.empty(len(ids), dtype=int)
    order: list[int] = []
    stack = [(i, False) for i in reversed(roots)]
    while stack:
        (i, closing) = stack.pop()
        if closing:
            exit_[i] = len(order)
        else:
            entry[i] = len(order)
            order.append(i)
            stack.append((i, True))
            stack.extend(((j, False) for j in reversed(children[i])))
    return {"ids": ids, "children": children, "levels": levels, "entry": entry, "exit": exit_}


def maximal_memberships(positions: np.ndarray, entry: np.ndarray, exit_: np.ndarray) -> np.ndarray:
    positions = np.asarray(positions, dtype=int)
    if not len(positions):
        return positions
    ordered = positions[np.argsort(entry[positions], kind="stable")]
    keep = np.r_[entry[ordered[1:]] >= exit_[ordered[:-1]], True]
    return ordered[keep]


def frequency(values: Any, value_name: str) -> pd.DataFrame:
    values = np.asarray(values, dtype=int)
    (unique, counts) = np.unique(values, return_counts=True)
    frame = pd.DataFrame(
        {
            value_name: unique,
            "frequency": counts,
            "fraction": counts / max(len(values), 1),
            "denominator": len(values),
        }
    )
    return frame


def log_bins(values: Any) -> pd.DataFrame:
    values = np.asarray(values, dtype=int)
    positive = values[values > 0]
    maximum = int(positive.max()) if len(positive) else 1
    edges = np.unique(np.r_[1, np.floor(np.geomspace(1, maximum + 1, 31)).astype(int), maximum + 1])
    (counts, edges) = np.histogram(positive, bins=edges)
    widths = np.diff(edges)
    centres = np.sqrt(edges[:-1].astype(np.float64) * edges[1:])
    frequency_density = counts / widths
    frame = pd.DataFrame(
        {
            "left": edges[:-1],
            "right": edges[1:],
            "centre": centres,
            "width": widths,
            "frequency": counts,
            "frequency_density": frequency_density,
            "probability_density": frequency_density / max(len(values), 1),
            "zero_nodes": int((values == 0).sum()),
            "node_total": len(values),
        }
    )
    return frame


def level_statistics(data: Any) -> pd.DataFrame:
    groups: dict[int, list[str]] = {}
    for key in data.ids:
        groups.setdefault(int(data.tree[key]["level"]), []).append(key)
    rows = []
    previous = None
    for level, ids in sorted(groups.items()):
        participating = len({int(p) for key in ids for p in data.node_papers[key]})
        completed = 0 if previous is None else previous - participating
        if completed < 0:
            raise ValueError(
                f"Level {level}: participating papers increased from {previous} to {participating}; the requested completed-paper count is negative."
            )
        rows.append(
            {
                "level": level,
                "nodes": len(ids),
                "leaf_nodes": sum((not data.tree[key]["children_ids"] for key in ids)),
                "participating_papers": participating,
                "completed_papers": completed,
            }
        )
        previous = participating
    return pd.DataFrame(rows)


def annual_statistics(
    nodes: pd.DataFrame, papers: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if papers.pmid.astype(str).duplicated().any():
        raise ValueError("Annual statistics requires one row per unique PMID.")
    if not len(papers):
        raise ValueError("Annual statistics requires a nonempty paper cohort.")
    years = np.arange(int(papers.year.min()), int(papers.year.max()) + 1)
    starts = pd.to_numeric(nodes.earliest_year, errors="coerce").to_numpy(float)
    ends = pd.to_numeric(nodes.latest_year, errors="coerce").to_numpy(float)
    dated = np.isfinite(starts) & np.isfinite(ends)
    if np.any(starts[dated] > ends[dated]):
        raise ValueError("Annual statistics node intervals must start no later than they end.")
    leaf = (
        nodes.is_leaf.to_numpy()
        if nodes.is_leaf.dtype == bool
        else nodes.is_leaf.astype(str).str.lower().eq("true").to_numpy()
    )
    rows = []
    for year in years:
        covered = dated & (starts <= year) & (year <= ends)
        rows.append(
            {
                "year": int(year),
                "nodes": int(covered.sum()),
                "leaf_nodes": int((covered & leaf).sum()),
                "papers": int(papers.year.eq(year).sum()),
            }
        )
    annual = pd.DataFrame(rows)
    delta = np.zeros(len(years) + 1, dtype=int)
    for start, end in zip(starts[dated], ends[dated]):
        (lo, hi) = (max(int(start), int(years[0])), min(int(end), int(years[-1])))
        if lo <= hi:
            delta[lo - years[0]] += 1
            delta[hi - years[0] + 1] -= 1
    checks = {
        "annual_papers_sum_to_cohort": int(annual.papers.sum()) == len(papers),
        "leaf_nodes_are_subset_of_all_nodes": bool(annual.leaf_nodes.le(annual.nodes).all()),
        "inclusive_interval_counts_match_event_sweep": bool(
            np.array_equal(np.cumsum(delta)[:-1], annual.nodes)
        ),
        "interval_node_years_conserved": int(annual.nodes.sum())
        == int(
            sum(
                (
                    max(0, min(int(e), int(years[-1])) - max(int(s), int(years[0])) + 1)
                    for (s, e) in zip(starts[dated], ends[dated])
                )
            )
        ),
    }
    if not all(checks.values()):
        raise AssertionError(checks)
    return (
        annual,
        {
            "checks": checks,
            "cohort_papers": len(papers),
            "nodes_with_year_interval": int(dated.sum()),
            "nodes_without_year_interval": int((~dated).sum()),
            "year_range": [int(years[0]), int(years[-1])],
            "node_counting": "A node is counted once in every year from earliest_year through latest_year, inclusive, including intervening years without papers. No minimum support threshold.",
            "paper_counting": "Each unique cohort PMID is counted once in its actual publication year.",
        },
    )


def build_statistics(data: Any) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    topo = topology(data)
    rows = []
    for i, key in enumerate(topo["ids"]):
        years = data.years[data.node_papers[key]].astype(float)
        rows.append(
            {
                "node_id": key,
                "name": str(data.tree[key]["name"]),
                "level": int(topo["levels"][i]),
                "direct_children": len(topo["children"][i]),
                "is_leaf": not topo["children"][i],
                "cohort_papers": len(years),
                "median_year": float(np.median(years)) if len(years) else np.nan,
                "mean_year": float(years.mean()) if len(years) else np.nan,
                "earliest_year": float(years.min()) if len(years) else np.nan,
                "latest_year": float(years.max()) if len(years) else np.nan,
            }
        )
    nodes = pd.DataFrame(rows)
    incidence = data.incidence(topo["ids"]).tocsc()
    paper_rows = []
    sample = set(
        np.unique(
            np.linspace(0, len(data.pmids) - 1, min(200, len(data.pmids)), dtype=int)
        ).tolist()
    )
    for p, pmid in enumerate(data.pmids):
        positions = incidence.indices[incidence.indptr[p] : incidence.indptr[p + 1]]
        terminal = maximal_memberships(positions, topo["entry"], topo["exit"])
        if p in sample:
            observed = {topo["ids"][int(i)] for i in positions}
            ancestors = {a for key in observed for a in data.paths[key][:-1]}
            assert {topo["ids"][int(i)] for i in terminal} == observed - ancestors
        paper_rows.append(
            {"pmid": str(pmid), "year": int(data.years[p]), "path_count": len(terminal)}
        )
    papers = pd.DataFrame(paper_rows)
    (annual, annual_audit) = annual_statistics(nodes, papers)
    frames = {
        "levels": level_statistics(data),
        "children": frequency(nodes.direct_children, "direct_children"),
        "paths": frequency(papers.path_count, "path_count"),
        "bins": log_bins(nodes.cohort_papers),
        "annual": annual,
        "nodes": nodes,
        "papers": papers,
    }
    checks = {
        "node_total": int(frames["levels"].nodes.sum()) == len(nodes),
        "leaf_total": int(frames["levels"].leaf_nodes.sum()) == int(nodes.is_leaf.sum()),
        "histogram_b_total": int(frames["children"].frequency.sum()) == len(nodes),
        "histogram_c_total": int(frames["paths"].frequency.sum()) == len(papers),
        "positive_paths": bool(papers.path_count.ge(1).all()),
        "log_bins_conserved": int(frames["bins"].frequency.sum())
        + int(nodes.cohort_papers.eq(0).sum())
        == len(nodes),
        "frequency_density_conserved": bool(
            np.isclose(
                (frames["bins"].frequency_density * frames["bins"].width).sum(),
                nodes.cohort_papers.gt(0).sum(),
            )
        ),
        "independent_observed_path_reference": True,
        **annual_audit["checks"],
    }
    if not all(checks.values()):
        raise AssertionError(checks)
    metadata = {
        "version": VERSION,
        "input_sha256": {
            data.tree_path.name: file_hash(data.tree_path),
            data.papers_path.name: file_hash(data.papers_path),
        },
        "cohort_fingerprint_sha256": data.audit["cohort_fingerprint_sha256"],
        "year_range": [int(data.years.min()), int(data.years.max())],
        "requested_year_range": [data.start_year, data.end_year],
        "analysis_scope": "all_papers"
        if data.start_year is None and data.end_year is None
        else "year_range",
        "nodes": len(nodes),
        "papers": len(papers),
        "leaf_nodes": int(nodes.is_leaf.sum()),
        "zero_support_nodes": int(nodes.cohort_papers.eq(0).sum()),
        "checks": checks,
        "definitions": {
            "paths": "Maximal observed memberships, with ancestor prefixes removed. No inferred descendants.",
            "node_year": "Earliest <= year <= latest, inclusive; intervening publication gaps count.",
            "completed_papers": "Previous level participating count minus current level participating count; first level zero.",
            "year_maps": "Median/mean/earliest/latest cohort publication years; deduplicated within each topic.",
            "zero_support": "Retain topology with missing year statistics.",
            "density": "Bin node frequency / integer bin width.",
        },
    }
    return (frames, metadata)
