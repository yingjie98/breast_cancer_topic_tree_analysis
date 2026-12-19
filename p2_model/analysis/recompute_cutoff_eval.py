"""Recompute the Figure 6E historical-width cutoff validation after the chain cap change.

The three P2 cutoff models are now trained with the same persisted all-year
chain cap used by the all-year main model (chain_cap.json; currently 4).
The topology is still the frozen pre-2025 tree and each cutoff still rebuilds
only its historical widths from papers up to that cutoff.  Only the chain
selection policy changes, so the old 2010/2015/2020 predictions are replaced.

Outputs under the version-owned results/<version>/06_final_figure6/data):
  cutoff_eval_{cut}.npz   new P2 Top-10 predictions for that cutoff
  time.csv                5-year windows, eligible + common cohorts
  annual.csv              annual estimates for the E panel
  cutoff_eval_checks.json provenance/count checks
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "training"
DATA = HERE / "data"
if str(TRAIN) not in sys.path:
    sys.path.insert(0, str(TRAIN))

_NUMBA_CACHE = Path(tempfile.mkdtemp(prefix="p2_cutoff_eval_numba_"))
os.environ["NUMBA_CACHE_DIR"] = str(_NUMBA_CACHE)
atexit.register(shutil.rmtree, _NUMBA_CACHE, ignore_errors=True)

import data20
import kernel20
from all_year import _retain_longest, load_chain_cap
from data20 import _place_papers, geometry
from main_holdout_eval import (best_hits, estimates, lca, metric_values, save,
                              stat, summary, units)

CAP = load_chain_cap()
CUTS = (2010, 2015, 2020)
LAST_YEAR = 2025


def old_frontier():
    """Terminal (paper x node) frontier of the frozen old 2025 library."""
    src = TRAIN / "input"
    par = np.load(src / "par.npy", mmap_mode="r")
    lev = np.load(src / "lev.npy", mmap_mode="r")
    year = np.load(src / "year.npy", mmap_mode="r")
    pid = np.load(src / "pid.npy", mmap_mode="r")
    bad = np.load(src / "withdrawn.npy", mmap_mode="r").astype(bool)
    x = sparse.load_npz(src / "X.npz").tocsr()
    xx = x.tocoo()
    mask = xx.row != 0
    cover = sparse.csr_matrix(
        (np.ones(int(mask.sum()), dtype=np.int32),
         (par[xx.row[mask]], xx.col[mask])), shape=x.shape)
    cover.data[:] = 1
    end = (x - cover).T.tocsr()
    end.eliminate_zeros()
    end.sort_indices()
    if not (np.all(end.data == 1) and (x - cover).nnz + cover.nnz == x.nnz):
        raise ValueError("old terminal frontier")
    return x, end, par, lev, year, pid, bad


def build_old_capped(year_limit: int | None, cap: int):
    """Rebuild old-library capped geometry in memory (full or one cutoff)."""
    x, end, par, lev, year, pid, bad = old_frontier()
    counts = np.diff(end.indptr).astype(np.int32)
    clean = (~bad) & (counts > 0)
    if year_limit is not None:
        clean &= year <= year_limit
    retained, kept_indices = _retain_longest(end, lev, clean, cap)
    indptr = np.r_[0, np.cumsum(retained, dtype=np.int64)].astype(np.int64)
    kept = sparse.csr_matrix(
        (np.ones(len(kept_indices), dtype=np.int32), kept_indices, indptr),
        shape=end.shape)
    kept.sum_duplicates()
    u = np.bincount(kept[clean].indices, minlength=len(par)).astype(np.int64)
    t = geometry(par, lev.astype("i4") - 1, u)
    ids = np.flatnonzero(clean & (retained >= 2)).astype(np.int32)
    papers = np.full((len(pid), cap), -1, "i4")
    invalid = _place_papers(papers, ids, kept.indptr, kept.indices, t.left, t.width)
    if invalid.any():
        raise ValueError(("old capped placement", ids[invalid != 0][:5]))
    counts_node = np.asarray(x.astype("i4") @ clean.astype("i4")).ravel()
    return dict(x=x, end=end, par=par, lev=lev, year=year, pid=pid, bad=bad,
                clean=clean, counts=counts, retained=retained, kept=kept,
                tree=t, ids=ids, papers=papers, count_by_node=counts_node)


def blocked_from_dataset(d):
    rows = d["papers"][d["ids"]]
    mask = rows >= 0
    sizes = mask.sum(axis=1).astype(np.int32)
    ends = rows[mask].astype(np.int32)
    ptr = np.r_[0, np.cumsum(sizes, dtype=np.int64)].astype(np.int32)
    return data20.block_keys(
        np.arange(len(d["ids"]), dtype=np.int32), ptr, ends, len(d["tree"].par))


def infer_cutoff(cut: int, d_full):
    """One historical-width cutoff: new fixed cap model, T2 prediction set."""
    d = build_old_capped(cut, CAP)
    t = d["tree"]
    ids = d["ids"]
    mem = data20.history(t, d["papers"], ids.astype(np.int32))
    blocked = blocked_from_dataset(d)
    coef = np.load(TRAIN / "models" / f"P2_cutoff_{cut}.npz")["coef"].astype(np.float64)
    n = len(t.par)
    papers = d_full["papers"]
    year = d["year"]
    p, i = np.nonzero((papers > 0) & ((year > cut) & (year <= LAST_YEAR))[:, None])
    keep = t.width[n + papers[p, i]] > 0
    p, i = p[keep], i[keep]
    u, j = np.nonzero((papers[p] > 0) &
                      (np.arange(papers.shape[1]) != i[:, None]))
    a = papers[p[u], i[u]].astype(np.int32)
    p = p[u].astype(np.int32)
    y = papers[p, j].astype(np.int32)
    mask = ~data20.known(blocked, n, a.astype(np.int64), y.astype(np.int64))
    p, a, y = p[mask], a[mask], y[mask]
    fork = (t.h[lca(t, a, y)] + 2).astype(np.int16)
    sel = fork <= 6
    p, a, y, fork = p[sel], a[sel], y[sel], fork[sel]
    q, iq = np.unique(a, return_inverse=True)
    beta = np.ascontiguousarray(coef, dtype=np.float64).reshape(1, -1)
    top, logp = kernel20.search_many(
        t, mem, q.astype(np.int32), beta, 10, blocked)
    top, logp = top[:, 0, :], logp[:, 0, :]
    r = dict(p=p, a=a, y=y, fork=fork, year=year[p], q=q, iq=iq,
             top=top, logp=logp)
    np.savez_compressed(DATA / f"cutoff_eval_{cut}.npz", **r)
    print("cutoff", cut, "records", len(p), "papers", len(np.unique(p)),
          "queries", len(q), flush=True)
    return r, d


def main():
    global DATA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None,
                        help="Version-owned figure6 data directory; defaults to the source seed data directory.")
    args = parser.parse_args()
    if args.data is not None:
        DATA = args.data.resolve()
    DATA.mkdir(exist_ok=True)
    d_full = build_old_capped(None, CAP)
    counts = d_full["count_by_node"]
    cutouts = {}
    metric_cache = {}
    checks = []
    for cut in CUTS:
        r, d = infer_cutoff(cut, d_full)
        m = metric_values(d_full["tree"], counts, r)
        cutouts[cut] = (r, m, d)
        metric_cache[cut] = m
        checks.append(dict(
            cutoff=cut, chain_cap=CAP, training_papers=int(len(d["ids"])),
            clean_papers=int(d["clean"].sum()), records=len(r["p"]),
            papers=len(np.unique(r["p"])), queries=len(r["q"]),
            retained_terminals=int(d["retained"][d["clean"]].sum()),
            dropped_by_cap=int((d["counts"][d["clean"]] -
                               d["retained"][d["clean"]]).sum())))
    # 5-year windows: eligible + common across cutoffs in the same test window.
    cohorts = {}
    for cut in CUTS:
        r, m, _ = cutouts[cut]
        for end in range(cut + 5, LAST_YEAR + 1, 5):
            k = (r["year"] <= end) & (r["year"] > end - 5)
            ids = list(zip(r["p"][k], r["a"][k], r["y"][k]))
            if len(set(ids)) != len(ids):
                raise ValueError(("duplicate cutoff cohort ids", cut, end))
            cohorts[(cut, end)] = (
                ids, np.stack((m[0][k].max(1), m[1][k].max(1)), 1))
    rows = []
    for end in (2015, 2020, 2025):
        keys = [key for key in cohorts if key[1] == end]
        shared = set.intersection(*(set(cohorts[key][0]) for key in keys))
        for cut, _ in keys:
            ids, values = cohorts[cut, end]
            p = np.asarray([item[0] for item in ids])
            for label, sel in [
                ("eligible", np.ones(len(p), dtype=bool)),
                ("common", np.asarray([item in shared for item in ids])),
            ]:
                seed = 20261217 if (cut == 2020 and label == "eligible") else 20261217 + end
                rows.extend(summary(
                    p[sel], values[sel], seed,
                    thresholds=((50,), (90,)),
                    cohort=label, train_through=cut,
                    test_start=end - 4, test_end=end,
                ))
    pd.DataFrame(rows).to_csv(DATA / "time.csv", index=False, encoding="utf-8-sig")
    # Annual estimates over every post-cutoff year to 2025.
    annual = []
    for cut in CUTS:
        r, m, _ = cutouts[cut]
        flags = best_hits(m)
        for yr in range(cut + 1, LAST_YEAR + 1):
            keep = r["year"] == yr
            info = dict(train_through=cut, year=yr,
                        status="evaluated" if keep.any() else "no eligible targets")
            if not keep.any():
                for metric, threshold in zip(("coverage", "reduction"), (50, 90)):
                    annual.append(dict(**info, metric=metric, threshold_pct=threshold))
                continue
            papers = r["p"][keep]
            values = flags[keep]
            ci = estimates(papers, values, 20261217 + cut * 10000 + yr)
            for j, metric in enumerate(("coverage", "reduction")):
                annual.append(dict(
                    **info, metric=metric, threshold_pct=(50, 90)[j],
                    **units(papers), hits=int(values[:, j].sum()), **stat(ci[j]),
                ))
    annual_frame = pd.DataFrame(annual)
    for col in ("records", "papers", "hits"):
        annual_frame[col] = annual_frame[col].astype("Int64")
    annual_frame.to_csv(DATA / "annual.csv", index=False, encoding="utf-8-sig")
    (DATA / "cutoff_eval_checks.json").write_text(
        json.dumps({"chain_cap": CAP, "cutoffs": checks,
                    "label": "new fixed chain cap; historical-width T2 validation"},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
    print(annual_frame.query("status=='evaluated'")
          .pivot(index=["train_through", "year"], columns="metric",
                 values="rate").round(5), flush=True)


if __name__ == "__main__":
    main()
