from __future__ import annotations

import json

import numpy as np
import pandas as pd
from reliability_semantic_overview import MODELS, sha256
from scipy import sparse
from threadpoolctl import threadpool_limits

BOOTSTRAPS = 49999

SEED = 20261030

MIN_TEST_PAPERS = 30


def holm(values):
    values = np.asarray(values, float)
    result = np.full(len(values), np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    order = valid[np.argsort(values[valid])]
    if len(order):
        result[order] = np.minimum(
            1, np.maximum.accumulate(values[order] * np.arange(len(order), 0, -1))
        )
    return result


def significance(p):
    if not np.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def paper_influence(incidence, vectors, chunk=4096):
    matrix = incidence.tocsr()
    counts = np.asarray(matrix.sum(axis=1)).ravel().astype(float)
    if np.any(counts <= 0):
        raise ValueError("Node has no papers")
    means = matrix @ vectors / counts[:, None]
    lengths = np.linalg.norm(means, axis=1)
    if np.any(lengths < 1e-10):
        raise ValueError("Node centre is too close to zero to linearise")
    directions = means / lengths[:, None]
    rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    values = np.empty(matrix.nnz, dtype=float)
    for start in range(0, matrix.nnz, chunk):
        stop = min(start + chunk, matrix.nnz)
        rr = rows[start:stop]
        products = np.einsum(
            "ij,ij->i", directions[rr], vectors[matrix.indices[start:stop]], optimize=True
        )
        values[start:stop] = (lengths[rr] - products) / counts[rr]
    influence = sparse.csr_matrix(
        (values, matrix.indices.copy(), matrix.indptr.copy()), shape=matrix.shape
    )
    return (1 - lengths, influence)


def statistic_weights(data):
    levels = np.array([data.tree[k]["level"] for k in data.eligible], dtype=int)
    (records, rows) = ([], [])
    for level in sorted(set(levels)):
        ix = np.flatnonzero(levels == level)
        rows.append(
            sparse.csr_matrix(
                (np.full(len(ix), 1 / len(ix)), (np.zeros(len(ix), int), ix)),
                shape=(1, len(levels)),
            )
        )
        records.append({"kind": "level_mean", "level": int(level), "n_items": len(ix)})
    for level in sorted(set(levels) - {int(levels.min())}):
        children = [
            i
            for (i, key) in enumerate(data.eligible)
            if levels[i] == level and data.parent.get(key) in data.ei
        ]
        if not children:
            continue
        parents = np.array([data.ei[data.parent[data.eligible[i]]] for i in children])
        if not np.all(levels[parents] == level - 1):
            raise ValueError("A parent-child edge skips a Level")
        n = len(children)
        row = np.zeros(len(levels))
        np.add.at(row, parents, 1 / n)
        np.add.at(row, children, -1 / n)
        rows.append(sparse.csr_matrix(row[None, :]))
        records.append(
            {
                "kind": "paired_difference",
                "level": int(level),
                "n_items": n,
                "source_parents": len(set(parents)),
            }
        )
    return (pd.DataFrame(records), sparse.vstack(rows, format="csr"))


def multiplier_draws(influence, reps=BOOTSTRAPS, seed=SEED):
    rng = np.random.default_rng(seed)
    matrix = np.ascontiguousarray(np.asarray(influence, float).T)
    matrix -= matrix.mean(axis=0, keepdims=True)
    matrix *= np.sqrt(len(matrix) / (len(matrix) - 1))
    draws = np.empty((reps, matrix.shape[1]))
    with threadpool_limits(limits=8):
        for start in range(0, reps, 256):
            size = min(256, reps - start)
            signs = rng.integers(0, 2, size=(size, len(matrix)), dtype=np.int8).astype(float)
            signs *= 2
            signs -= 1
            draws[start : start + size] = signs @ matrix
            if start and start % 10240 == 0:
                print(f"S2 shared-paper multiplier bootstrap: {start}/{reps}", flush=True)
    return draws


def summarize(records, estimates, draws):
    result = records.copy()
    result["mean_w"] = estimates
    quantiles = np.quantile(draws, [0.025, 0.975], axis=0)
    result["CI_low"] = estimates - quantiles[1]
    result["CI_high"] = estimates - quantiles[0]
    result["bootstrap_SE"] = draws.std(axis=0, ddof=1)
    result["p_raw"] = np.nan
    result["test_status"] = "descriptive Level mean"
    for i, row in result.iterrows():
        if row.kind != "paired_difference":
            continue
        if row.support_papers < MIN_TEST_PAPERS:
            result.loc[i, "test_status"] = (
                "fewer than 30 supporting PMIDs; interval descriptive only"
            )
            continue
        if np.ptp(draws[:, i]) < 1e-12 and abs(estimates[i]) > 1e-12:
            result.loc[i, "test_status"] = "no estimable multiplier variation"
            continue
        p = (1 + np.count_nonzero(np.abs(draws[:, i]) >= abs(estimates[i]) - 1e-12)) / (
            len(draws) + 1
        )
        result.loc[i, ["p_raw", "test_status"]] = [
            p,
            "two-sided zero mean paired-difference test; first-order paper wild bootstrap",
        ]
    result["p_holm"] = holm(result.p_raw)
    result["significance"] = result.p_holm.map(significance)
    result["interval_method"] = (
        "pointwise 95% basic first-order shared-PMID Rademacher bootstrap; fixed tree and embeddings"
    )
    result["multiplicity_family"] = "all testable adjacent-Level contrasts across both embeddings"
    return result


def calculate(common, reps=BOOTSTRAPS):
    data = common.Data()
    directory = common.OUT1 / "语义向量"
    meta = json.loads((directory / "向量元数据.json").read_text(encoding="utf-8"))
    if meta["cohort_fingerprint"] != data.fingerprint or meta["pmid_order"] != data.pmids:
        raise ValueError("Paper cohort does not match the embedding order")
    incidence = data.incidence(data.eligible)
    (base_records, coefficients) = statistic_weights(data)
    supports = []
    for i in range(len(base_records)):
        node_indices = coefficients.getrow(i).indices
        supports.append(len(np.unique(incidence[node_indices].indices)))
    (all_records, estimates, influences, hashes) = ([], [], [], {})
    for label in MODELS:
        print(f"S2 raw values and shared-paper derivatives: {label}", flush=True)
        source = directory / f"{label}.npy"
        vectors = np.load(source, mmap_mode="r")
        with threadpool_limits(limits=8):
            (values, derivative) = paper_influence(incidence, vectors)
            effect = np.asarray(coefficients @ values).ravel()
            gradient = (coefficients @ derivative).toarray()
        old = pd.read_csv(
            common.OUT1 / f"{label}_节点内聚度.csv", usecols=["node_id", "W_real"]
        ).set_index("node_id")
        error = np.max(np.abs(old.loc[data.eligible, "W_real"].to_numpy() - values))
        if error > 1e-12:
            raise ValueError(f"{label}: original raw w_bar changed ({error})")
        frame = base_records.copy()
        frame.insert(0, "embedding", label)
        frame["support_papers"] = supports
        all_records.append(frame)
        estimates.append(effect)
        influences.append(gradient)
        hashes[label] = sha256(source)
    records = pd.concat(all_records, ignore_index=True)
    estimates = np.concatenate(estimates)
    draws = multiplier_draws(np.vstack(influences), reps=reps)
    result = summarize(records, estimates, draws)
    audit = {
        "version": "vertical-raw-means-paired-v1",
        "papers": len(data.pmids),
        "nodes": len(data.eligible),
        "source_embedding_sha256": hashes,
        "sources_sha256": {str(p): sha256(p) for p in data.source_paths},
        "bootstrap_replicates": reps,
        "seed": SEED,
        "resampling_unit": "unique PMID",
        "shared_multiplier": "same PMID multiplier across every node, Level, edge and embedding",
        "first_order_derivative": "H_ip=(norm(mean(E_i))-unit(mean(E_i)) dot E_p)/n_i for member paper p",
        "intervals": "pointwise conditional first-order multiplier-bootstrap intervals; not exact nonlinear bootstrap",
        "assumptions": "fixed tree, fixed embeddings; paper observations treated as independent; shared memberships retained",
        "test": "two-sided first-order wild bootstrap against zero raw mean paired difference",
        "minimum_test_support_papers": MIN_TEST_PAPERS,
        "small_support": "intervals descriptive; do not force ns or significant labels",
        "correction": "Holm across all testable contrasts in both embeddings",
        "test_family_size": int(result.p_raw.notna().sum()),
        "difference": "mean paired text dispersion W(Level n) minus W(Level n+1); paired by the deeper level",
        "level_mean": "equal weight per eligible node; not child-count weighted",
        "not_tested": result.loc[
            (result.kind == "paired_difference") & result.p_raw.isna(),
            ["embedding", "level", "n_items", "support_papers", "test_status"],
        ].to_dict("records"),
        "random_baseline_used": False,
        "size_adjustment_used": False,
    }
    return (result, audit)
