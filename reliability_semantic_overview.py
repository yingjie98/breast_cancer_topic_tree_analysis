from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("PubMedBERT", "TFIDF_SVD")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def coverage_statistics(data):
    all_levels = pd.Series([int(data.tree[k]["level"]) for k in data.ids]).value_counts()
    included = pd.Series([int(data.tree[k]["level"]) for k in data.eligible]).value_counts()
    return pd.DataFrame(
        [
            {
                "level": int(level),
                "all_nodes": int(all_levels[level]),
                "included_nodes": int(included.get(level, 0)),
            }
            for level in sorted(all_levels.index)
        ]
    )


def node_statistics(data, vectors, label):
    counts = np.array([data.counts[k] for k in data.eligible], dtype=float)
    if vectors.ndim != 2 or len(vectors) != len(data.pmids):
        raise ValueError(f"{label}: paper-vector order/shape does not match the cohort")
    means = data.incidence(data.eligible) @ vectors / counts[:, None]
    dispersion = 1 - np.linalg.norm(means, axis=1)
    frame = pd.DataFrame([data.meta(k) for k in data.eligible])
    frame.insert(0, "embedding", label)
    frame["W"] = dispersion
    centres = np.asarray(means, dtype=np.float32)
    centres /= np.maximum(np.linalg.norm(centres, axis=1, keepdims=True), 1e-12)
    return (frame, centres)


def histogram_statistics(nodes, bins=55):
    edges = np.histogram_bin_edges(nodes.W.to_numpy(), bins=bins)
    rows = []
    for label in MODELS:
        (counts, _) = np.histogram(nodes.loc[nodes.embedding == label, "W"], bins=edges)
        rows.extend(
            (
                {"embedding": label, "bin_left": left, "bin_right": right, "node_count": int(count)}
                for (left, right, count) in zip(edges[:-1], edges[1:], counts)
            )
        )
    return pd.DataFrame(rows)


def distance_statistics(data, centres, pairs):
    a = np.array([data.ei[k] for k in pairs.node_A])
    b = np.array([data.ei[k] for k in pairs.node_B])
    distances = 1 - np.sum(centres[a] * centres[b], axis=1)
    rows = []
    for (level, k), indices in pairs.groupby(["level", "k"], sort=True).groups.items():
        ix = np.array(list(indices), dtype=int)
        rows.append(
            {
                "level": int(level),
                "k": int(k),
                "node_pairs": len(ix),
                "mean_center_distance": np.mean(distances[ix]),
            }
        )
    return pd.DataFrame(rows)


def calculate(common):
    data = common.Data()
    metadata_path = common.OUT1 / "语义向量" / "向量元数据.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["cohort_fingerprint"] != data.fingerprint or metadata["pmid_order"] != data.pmids:
        raise ValueError("Semantic overview embeddings do not match the frozen paper cohort")
    from semantic_statistics import sibling_sample

    pairs = sibling_sample(data).reset_index(drop=True)
    nodes = []
    source_hashes = {str(path): sha256(path) for path in data.source_paths}
    for label in MODELS:
        path = common.OUT1 / "语义向量" / f"{label}.npy"
        (frame, centres) = node_statistics(data, np.load(path, mmap_mode="r"), label)
        source_hashes[str(path)] = sha256(path)
        nodes.append(frame)
        if label == "PubMedBERT":
            distances = distance_statistics(data, centres, pairs)
    nodes = pd.concat(nodes, ignore_index=True)
    coverage = coverage_statistics(data)
    histograms = histogram_statistics(nodes)
    for label in MODELS:
        if histograms.loc[histograms.embedding == label, "node_count"].sum() != len(data.eligible):
            raise ValueError(f"{label}: histogram lost nodes")
    frames = {
        "语义可靠性_A_逐层验证覆盖": coverage,
        "语义可靠性_B_节点文本离散度": nodes,
        "语义可靠性_B_文本离散度直方图": histograms,
        "语义可靠性_D_旁系距离汇总": distances,
    }
    audit = {
        "version": "semantic-overview-dispersion-v2",
        "papers": len(data.pmids),
        "all_nodes": len(data.ids),
        "included_nodes": len(data.eligible),
        "year_range": data.year_range,
        "requested_year_range": [common.START, common.END],
        "analysis_scope": common.ANALYSIS_SCOPE,
        "sources_sha256": source_hashes,
        "definitions": {
            "W": "text dispersion = mean text-to-centre cosine distance = 1 - norm(mean(unit paper vectors)); not mean pairwise distance",
            "k": "kinship order; unchanged",
            "D": "mean cosine distance between unit node text centres; PubMedBERT",
        },
        "random_baseline_used": False,
        "size_adjustment_used": False,
        "histogram_bins": 55,
        "histogram_statistic": "node counts; shared bin edges",
    }
    checks = {}
    for label in MODELS:
        reference = common.OUT1 / f"{label}_节点内聚度.csv"
        if reference.is_file():
            old = pd.read_csv(reference, usecols=["node_id", "W_real"])
            merged = nodes[nodes.embedding == label].merge(old, on="node_id", validate="one_to_one")
            if len(merged) != len(data.eligible):
                raise ValueError(f"{label}: original raw-node reference has a different cohort")
            checks[label + "_raw_value_max_error"] = float(np.max(np.abs(merged.W - merged.W_real)))
    reference = common.OUT1 / "PubMedBERT_旁系距离汇总.csv"
    if reference.is_file():
        old = pd.read_csv(reference, usecols=["level", "k", "mean"])
        from io import StringIO

        exported = pd.read_csv(StringIO(distances.to_csv(index=False)))
        merged = exported.merge(old, on=["level", "k"], validate="one_to_one")
        if len(merged) != len(distances):
            raise ValueError("Original D reference has a different pair-sampling framework")
        checks["D_mean_distance_max_error"] = float(
            np.max(np.abs(merged.mean_center_distance - merged["mean"]))
        )
    if any((error > 1e-12 for error in checks.values())):
        raise ValueError(f"Original raw values changed unexpectedly: {checks}")
    audit["original_raw_data_checks"] = checks
    return (frames, audit)
