from __future__ import annotations

import numpy as np
import pandas as pd
from reliability_semantic_overview import MODELS, sha256
from reliability_vertical_refinement import holm, significance
from threadpoolctl import threadpool_limits

PERMUTATIONS = 49999

SEED = 20261031


def trend_weights(k):
    k = np.asarray(k)
    (groups, inverse, counts) = np.unique(k, return_inverse=True, return_counts=True)
    if len(groups) < 2:
        return None
    centered = groups.astype(float) - groups.mean()
    return (centered / np.sum(centered**2) / counts)[inverse]


def permuted_slopes(distances, a, b, weights, permutations):
    (aa, bb) = (permutations[:, a], permutations[:, b])
    return np.column_stack([matrix[aa, bb] @ weights for matrix in distances])


def read_means(common):
    return {
        label: pd.read_csv(
            common.OUT1 / f"{label}_旁系距离汇总.csv", usecols=["level", "k", "n", "mean"]
        )
        for label in MODELS
    }


def calculate(common, repetitions=PERMUTATIONS):
    means = read_means(common)
    (nodes, centres, pairs, hashes) = ({}, {}, {}, {})
    for label in MODELS:
        paths = [
            common.OUT1 / f"{label}_节点内聚度.csv",
            common.OUT1 / f"{label}_旁系抽样明细.csv",
            common.OUT1 / f"{label}_旁系距离汇总.csv",
            common.OUT1 / "语义向量" / f"{label}_node_centers.npy",
        ]
        nodes[label] = pd.read_csv(paths[0], usecols=["node_id", "level"])
        pairs[label] = pd.read_csv(
            paths[1], usecols=["level", "k", "node_A", "node_B", "cosine_distance"]
        )
        centres[label] = np.load(paths[3], mmap_mode="r")
        hashes.update({str(path): sha256(path) for path in paths})
        if centres[label].shape[0] != len(nodes[label]) or nodes[label].node_id.duplicated().any():
            raise ValueError(f"{label}: node centre order/IDs are invalid")
        lengths = np.linalg.norm(centres[label], axis=1)
        if not np.isfinite(centres[label]).all() or not np.allclose(lengths, 1, atol=3e-06):
            raise ValueError(f"{label}: node centres must be finite unit vectors")
    columns = ["level", "k", "node_A", "node_B"]
    if not pairs[MODELS[0]][columns].equals(pairs[MODELS[1]][columns]):
        raise ValueError("The two representations do not use identical sampled node pairs")
    if not nodes[MODELS[0]].equals(nodes[MODELS[1]]):
        raise ValueError("Node order differs between representations")
    records = []
    source_nodes = nodes[MODELS[0]]
    for level, group in pairs[MODELS[0]].groupby("level", sort=True):
        level_indices = np.flatnonzero(source_nodes.level.to_numpy() == level)
        ids = source_nodes.iloc[level_indices].node_id.tolist()
        index = {key: i for (i, key) in enumerate(ids)}
        a = np.array([index[key] for key in group.node_A])
        b = np.array([index[key] for key in group.node_B])
        weights = trend_weights(group.k.to_numpy())
        if weights is None:
            for label in MODELS:
                records.append(
                    {
                        "embedding": label,
                        "level": int(level),
                        "k_groups": 1,
                        "n_pairs": len(group),
                        "n_nodes": len(ids),
                        "slope": np.nan,
                        "p_raw": np.nan,
                        "status": "only one k; no trend can be estimated",
                    }
                )
            continue
        distances = []
        with threadpool_limits(limits=8):
            for label in MODELS:
                vectors = np.asarray(centres[label][level_indices], dtype=float)
                distances.append(1 - vectors @ vectors.T)
        observed = np.array([matrix[a, b] @ weights for matrix in distances])
        saved_slopes = []
        for j, label in enumerate(MODELS):
            saved = means[label][means[label].level == level].sort_values("k")
            counts = group.groupby("k").size().sort_index()
            if not np.array_equal(saved.k, counts.index) or not np.array_equal(saved.n, counts):
                raise ValueError(f"{label}, L{level}: mean cells and sampled pair groups differ")
            x = saved.k.to_numpy(float)
            saved_slope = float(np.dot(x - x.mean(), saved["mean"]) / np.sum((x - x.mean()) ** 2))
            if abs(saved_slope - observed[j]) > 2e-06:
                raise ValueError(f"{label}, L{level}: saved means and centre distances disagree")
            saved_slopes.append(saved_slope)
        rng = np.random.default_rng(SEED + int(level))
        greater = np.zeros(len(MODELS), dtype=np.int64)
        with threadpool_limits(limits=8):
            for start in range(0, repetitions, 128):
                count = min(128, repetitions - start)
                permutations = np.array(
                    [rng.permutation(len(ids)) for _ in range(count)], dtype=np.int32
                )
                slopes = permuted_slopes(distances, a, b, weights, permutations)
                greater += np.count_nonzero(slopes >= observed[None, :] - 1e-12, axis=0)
        for j, label in enumerate(MODELS):
            records.append(
                {
                    "embedding": label,
                    "level": int(level),
                    "k_groups": int(group.k.nunique()),
                    "n_pairs": len(group),
                    "n_nodes": len(ids),
                    "slope": observed[j],
                    "slope_from_saved_means": saved_slopes[j],
                    "p_raw": (1 + int(greater[j])) / (repetitions + 1),
                    "status": "tested: increasing mean-distance trend",
                }
            )
        print(
            f"S3 trend L{level}: {len(group)} pairs, {group.k.nunique()} k groups, {repetitions} whole-node permutations.",
            flush=True,
        )
    tests = pd.DataFrame(records)
    tests["p_holm"] = holm(tests.p_raw)
    tests["significance"] = tests.p_holm.map(significance)
    tests["method"] = (
        "one-sided whole-node centre permutation within Level; slope of equally weighted k-group means"
    )
    tests["correction"] = "Holm across all testable Levels in both embeddings"
    audit = {
        "version": "sibling-distance-trend-v1",
        "permutations": repetitions,
        "seed": SEED,
        "test_statistic": "slope of observed mean centre distance vs k; equal weight per k group",
        "alternative": "positive slope (global increasing trend; not every adjacent k contrast)",
        "permutation_unit": "whole node centre within its Level, same label mapping in every pair and embedding",
        "assumptions": "node-centre exchangeability within Level under no relationship to tree kinship; conditional on fixed pair sample",
        "paper_count_stratification": False,
        "size_adjustment": False,
        "null_subtraction": False,
        "multiple_testing": "Holm across both models and all testable rows",
        "test_family_size": int(tests.p_raw.notna().sum()),
        "not_testable": tests.loc[tests.p_raw.isna(), ["embedding", "level", "status"]].to_dict(
            "records"
        ),
        "source_sha256": hashes,
    }
    return (means, tests, audit)
