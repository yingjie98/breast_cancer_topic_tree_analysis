"""All-year main P2 input preparation with a data-derived chain cap.

The former full model used papers through 2025, at most nine terminal chains.
The current main-model recipe uses the full all-year corpus (264,390 papers,
1881–2027) and retains the longest chains up to a cap inferred once from the
full-library chain-count frequency distribution.  The cap is persisted in
``chain_cap.json`` so every later full/holdout/cutoff run reads the same value.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from common import BASE, arr, log, mmap, require, sha
from data20 import _place_papers, geometry, geometry_stats

INPUT = BASE / "input_all_year"
MANIFEST = BASE / "input_all_year_manifest.json"
CHAIN_CAP = BASE / "chain_cap.json"
CHAIN_CAP_RULE = "mode_elbow_largest_absolute_frequency_drop"


def verify_all_year_sources() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    require(set(manifest) == {"X.npz", "lev.npy", "par.npy", "pid.npy",
                              "withdrawn.npy", "year.npy"}, "all-year input inventory")
    for name, expected in manifest.items():
        path = INPUT / name
        require(path.is_file() and sha(path) == expected["sha256"],
                "all-year input changed: " + name)


def _frontier(input_dir: Path):
    par = np.load(input_dir / "par.npy", mmap_mode="r")
    lev = np.load(input_dir / "lev.npy", mmap_mode="r")
    year = np.load(input_dir / "year.npy", mmap_mode="r")
    pid = np.load(input_dir / "pid.npy", mmap_mode="r")
    bad = np.load(input_dir / "withdrawn.npy", mmap_mode="r").astype(bool)
    x = sp.load_npz(input_dir / "X.npz").tocsr()
    n, npapers = len(par), len(pid)
    require(x.shape == (n, npapers) and x.nnz == 7782151, "all-year membership")
    require(len(par) == len(lev) == n and len(year) == npapers == len(bad),
            "all-year cardinality")
    require((x.data == 1).all(), "all-year membership is not binary")
    xx = x.tocoo()
    mask = xx.row != 0
    cover = sp.csr_matrix(
        (np.ones(int(mask.sum()), dtype=np.int32),
         (par[xx.row[mask]], xx.col[mask])),
        shape=x.shape,
    )
    cover.data[:] = 1
    end = (x - cover).T.tocsr()  # rows papers, columns terminal nodes
    end.eliminate_zeros()
    end.sort_indices()
    require((end.data == 1).all(), "all-year frontier not binary")
    require((x - cover).nnz + cover.nnz == x.nnz, "all-year frontier arithmetic")
    require(np.all(par[0] == 0) and int(lev[0]) == 1, "all-year root")
    require(np.all(lev[1:] == lev[par[1:]] + 1), "all-year parent/level")
    return end, par, lev, year, pid, bad


def chain_cap_statistics(counts: np.ndarray, clean: np.ndarray) -> dict:
    """Infer the chain cap once from the full-library chain-count distribution.

    The chain-count distribution is strongly right-skewed with a clear mode at
    three chains and a frequency cliff between four and five chains.  We select
    the threshold at the largest absolute frequency drop *after the mode*:

        T = argmax_{t >= mode} (freq[t] - freq[t+1])

    For this library (all clean all-year papers, including single-chain
    papers) the mode is 3 and the largest drop is 69,759 -> 4,150 at t=4, so
    T resolves to 4.  This is a tail-cut criterion, not an arbitrary
    percentile: it finds the point where the bulk of the observed paper
    population stops and the long tail begins.  The 95% quantile is recorded
    for audit, but it would give 5 because 6.01% of clean papers have >4
    chains; the paper asked exactly whether that percentile would recover 4.
    """
    values = np.asarray(counts)[np.asarray(clean, dtype=bool)]
    require(values.size > 0 and values.min() >= 1, "chain-cap distribution")
    max_count = int(values.max())
    frequency = np.bincount(values, minlength=max_count + 1)[1:max_count + 1]
    require(frequency.sum() == len(values), "chain-count frequency")
    mode = int(np.argmax(frequency)) + 1
    low = max(2, mode)
    if low >= max_count:
        threshold = low
        gap = 0
        gap_next = 0
    else:
        gaps = frequency[low - 1:-1] - frequency[low:]
        index = int(np.argmax(gaps))
        threshold = low + index
        gap = int(gaps[index])
        gap_next = int(frequency[threshold]) if threshold < max_count else 0
    p95 = float(np.quantile(values, .95))
    return {
        "rule": CHAIN_CAP_RULE,
        "threshold": int(threshold),
        "mode_chain_count": int(mode),
        "mode_papers": int(frequency[mode - 1]),
        "selected_frequency_drop": int(gap),
        "frequency_at_threshold": int(frequency[threshold - 1]),
        "frequency_after_threshold": int(gap_next),
        "coverage_at_threshold": float((values <= threshold).mean()),
        "p95_floor_for_audit_only": int(np.floor(p95)),
        "p95_coverage_at_4_for_audit_only": float((values <= 4).mean()),
        "distribution_papers": int(len(values)),
        "min_chains": int(values.min()),
        "max_chains": int(max_count),
        "mean_chains": float(values.mean()),
        "single_chain_papers": int((values == 1).sum()),
        "multi_chain_papers": int((values >= 2).sum()),
        "frequency_by_chain_count": {
            str(value): int(frequency[value - 1])
            for value in range(1, max_count + 1)
        },
    }


def write_chain_cap(path: Path = CHAIN_CAP) -> dict:
    """Compute the all-year threshold once and persist it with its audit trail."""
    end, par, lev, year, pid, bad = _frontier(INPUT)
    counts = np.diff(end.indptr).astype(np.int32)
    clean = (~bad) & (counts > 0)
    payload = chain_cap_statistics(counts, clean)
    payload.update({
        "scope": "all clean papers in the full-year library, including single-chain papers; withdrawn papers excluded",
        "source": "training/input_all_year (all years, 1881-2027)",
        "source_manifest_sha256": sha(MANIFEST),
    })
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log("chain_cap", {key: payload[key] for key in (
        "threshold", "rule", "coverage_at_threshold", "p95_floor_for_audit_only",
        "distribution_papers")})
    return payload


def load_chain_cap() -> int:
    """Read the single persisted all-year threshold; never refit it per cutoff."""
    require(CHAIN_CAP.is_file(), "run write_chain_cap() once before training")
    payload = json.loads(CHAIN_CAP.read_text(encoding="utf-8"))
    require(payload.get("source_manifest_sha256") == sha(MANIFEST),
            "chain_cap.json does not match the all-year input manifest")
    threshold = int(payload["threshold"])
    require(2 <= threshold <= 63, "chain cap outside valid terminal range")
    return threshold


def ensure_chain_cap() -> int:
    """Load the persisted threshold; compute it once only if it is absent."""
    if not CHAIN_CAP.is_file():
        write_chain_cap()
    return load_chain_cap()


def _retain_longest(end: sp.csr_matrix, lev: np.ndarray, clean: np.ndarray,
                    chain_cap: int):
    """Retain deepest ``chain_cap`` terminal nodes per clean paper."""
    counts = np.diff(end.indptr).astype(np.int32)
    retained = counts.copy()
    over = np.flatnonzero(clean & (counts > chain_cap))
    if len(over) == 0:
        return retained, np.asarray(end.indices)
    h = lev.astype(np.int32) - 1
    pieces = []
    for i in range(len(counts)):
        nodes = np.asarray(end.indices[end.indptr[i]:end.indptr[i + 1]])
        if clean[i] and counts[i] > chain_cap:
            order = np.lexsort((nodes, -h[nodes]))
            kept = np.sort(nodes[order[:chain_cap]])
            retained[i] = chain_cap
            pieces.append(kept)
        else:
            pieces.append(nodes)
    return retained, np.concatenate(pieces).astype(np.int32)


def build_all_year(chain_cap: int | None = None) -> dict:
    """Build the all-year capped-chain geometry in memory."""
    if chain_cap is None:
        chain_cap = ensure_chain_cap()
    end, par, lev, year, pid, bad = _frontier(INPUT)
    counts = np.diff(end.indptr).astype(np.int32)
    clean = (~bad) & (counts > 0)
    retained, kept_indices = _retain_longest(end, lev, clean, chain_cap)
    indptr = np.r_[0, np.cumsum(retained, dtype=np.int64)].astype(np.int64)
    kept = sp.csr_matrix(
        (np.ones(len(kept_indices), dtype=np.int32), kept_indices, indptr),
        shape=end.shape,
    )
    kept.sum_duplicates()
    u = np.bincount(kept[clean].indices, minlength=len(par)).astype(np.int64)
    h = lev.astype("i4") - 1
    tree = geometry(par, h, u)
    ids = np.flatnonzero(clean & (retained >= 2)).astype(np.int32)
    papers = np.full((len(pid), chain_cap), -1, "i4")
    invalid = _place_papers(papers, ids, kept.indptr, kept.indices,
                            tree.left, tree.width)
    require(not invalid.any(),
            ("all-year placement", ids[invalid != 0][:5]))
    stats = geometry_stats(tree)
    stats.update(chain_cap=int(chain_cap), eligible=len(ids),
                 max_chains=int(retained[ids].max()),
                 clean_papers=int(clean.sum()),
                 retained_terminals=int(retained[clean].sum()),
                 dropped_by_cap=int((counts[clean] - retained[clean]).sum()))
    expected = {
        "eligible": int((clean & (counts >= 2)).sum()),
        "clean_papers": int(clean.sum()),
        "retained_terminals": int(retained[clean].sum()),
    }
    require(all(stats[key] == value for key, value in expected.items())
            and stats["max_chains"] <= chain_cap,
            ("all-year counts", stats))
    return dict(tree=tree, papers=papers, ids=ids, clean=clean,
                year=year, pid=pid, bad=bad, counts=counts,
                retained=retained, kept=kept, stats=stats)


def prepare_all_year(out: Path, chain_cap: int | None = None) -> None:
    """Materialize the all-year capped-chain geometry under ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    built = build_all_year(chain_cap)
    tree, papers, ids, clean, stats = (
        built["tree"], built["papers"], built["ids"], built["clean"], built["stats"])
    kept = built["kept"]
    retained = built["retained"]
    from data20 import dump
    dump(out, tree)
    # Retained terminal rows are the training observation set.  They are
    # also the correct blocked-set input for this configuration.
    arr(out / "papers.npy", papers)
    arr(out / "rawptr.npy", kept.indptr.astype(np.int32))
    arr(out / "rawends.npy", kept.indices.astype(np.int32))
    arr(out / "raw_counts.npy", retained.astype(np.int32))
    (out / "all_year_geometry.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    log("all_year_geometry", stats)


if __name__ == "__main__":
    write_chain_cap()
