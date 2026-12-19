"""Evaluate the all-year main-model configuration on its fixed paper holdout.

The deployed main model (``P2_full_all``) is refitted on all 258,768 eligible
all-year papers.  For an unbiased Figure 6B–D this module uses the same recipe
with the fixed 2,000-paper holdout removed (256,768 training papers), saved as
``P2_full_all_holdout.npz``.  The holdout is the same seed-20261218 split used
in the formal ablation and is never trained on.

Outputs replace the main-model B–D tables in the version-owned
``results/<version>/06_final_figure6/data`` (thresholds, steps, rank, trend,
field strata, records, checks and the matched-input exchange).  ``annual.csv``
and ``time.csv`` for the historical cutoff panel E are written by
``recompute_cutoff_eval.py`` into that same version data directory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
PACKAGE = HERE
TRAIN = HERE.parent / "training"
DATA = HERE / "data"
TREE_SOURCE = HERE.parents[1] / "data" / "input" / "主题树文件.json"
if str(TRAIN) not in sys.path:
    sys.path.insert(0, str(TRAIN))

_NUMBA_CACHE = Path(tempfile.mkdtemp(prefix="p2_main_eval_numba_"))
os.environ["NUMBA_CACHE_DIR"] = str(_NUMBA_CACHE)

import json as _json
import data20
import kernel20
from all_year import INPUT as ALL_YEAR_INPUT, build_all_year

SEED = 20261217
BOOT = 2000
KEYS = ("coverage", "reduction")
TARGETS = (50, 90)
GRID = ((0, 25, 50, 75), (50, 90, 99, 99.9))
FIELDS = {
    "基础与病理研究": "Basic research and pathology",
    "临床诊疗体系研究": "Clinical diagnosis and care",
    "诊疗技术药物研发": "Technology and drug development",
    "公共卫生领域研究": "Public health",
    "科研支撑条件建设": "Research infrastructure",
}


def save(name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(DATA / (name + ".csv"), index=False, encoding="utf-8-sig")
    return frame


def estimates(p, values, seed):
    """Paper-cluster percentile bootstrap from the frozen Figure 6 definition."""
    mat = np.asarray(values, dtype="d").reshape(len(p), -1)
    pid, idx = np.unique(p, return_inverse=True)
    m = len(pid)
    weights = np.bincount(idx)
    agg = np.zeros((m, mat.shape[1]))
    np.add.at(agg, idx, mat)
    rng = np.random.default_rng(seed)
    out = np.empty((BOOT, mat.shape[1]))
    for j in range(0, BOOT, 100):
        draws = rng.integers(0, m, size=(100, m))
        b = (
            np.bincount((draws + np.arange(100)[:, None] * m).ravel(), minlength=m * 100)
            .reshape(100, m)
            .astype("d")
        )
        out[j:j + 100] = (b @ agg) / (b @ weights)[:, None]
    return np.stack((mat.mean(0), *np.quantile(out, [0.025, 0.975], axis=0)), axis=1)


def units(p):
    return dict(records=len(p), papers=len(np.unique(p)))


def stat(row):
    return dict(zip(("rate", "low", "high"), row))


def hit(vals, threshold):
    return vals > 0 if threshold == 0 else vals >= threshold / 100


def summary(p, v, seed, thresholds=GRID, **context):
    tags = [(key, th) for key, threshold in zip(KEYS, thresholds) for th in threshold]
    flags = np.column_stack([hit(v[:, KEYS.index(key)], th) for key, th in tags])
    stats = estimates(p, flags, seed)
    return [
        dict(**context, **units(p), metric=key, threshold_pct=th,
             hits=int(flags[:, k].sum()), **stat(stats[k]))
        for k, (key, th) in enumerate(tags)
    ]


def lca(t, x, y):
    a, b = [v.copy() for v in np.broadcast_arrays(x, y)]
    for _ in range(int(t.h.max()) + 1):
        ha, hb = t.h[a], t.h[b]
        diff = a != b
        if not diff.any():
            return a
        a, b = np.where(diff & (ha >= hb), t.par[a], a), np.where(diff & (hb >= ha), t.par[b], b)
    raise ValueError("Broken ancestry")


def metric_values(t, counts, r):
    a, y = r["a"], r["y"]
    z = r["top"][r["iq"]]
    base = lca(t, a, y)
    n = len(t.par)
    depth = t.h[y] + (t.width[y] > t.width[n + y])
    exact = z == y[:, None]
    shared = lca(t, y[:, None], z)
    progress = np.maximum(0, np.where(exact, depth[:, None], t.h[shared]) - t.h[base, None])
    length = depth - t.h[base]
    assert np.all(length > 0)
    q = progress / length[:, None]
    den = counts[base]
    num = np.where(progress > 0,
                   np.where(exact, t.width[n + y, None], counts[shared]),
                   den[:, None])
    s = (den[:, None] - num) / den[:, None]
    assert ((q >= 0) & (q <= 1) & (s >= 0) & (s < 1)).all() and (num > 0).all()
    return q, s, den, num, length, progress, base, shared


def best_hits(values):
    q, s, den, num, length, progress, _, _ = values
    flags = np.column_stack((2 * progress.max(1) >= length, 10 * num.min(1) <= den))
    assert np.array_equal(flags, np.column_stack((q.max(1) >= .5, s.max(1) >= .9)))
    return flags.astype("i4")


def build_snapshot():
    """Recompute held-out far-target Top-10 lists with the frozen holdout model."""
    built = build_all_year()
    t, papers, ids = built["tree"], built["papers"], built["ids"]
    pid = np.asarray(built["pid"])
    test_pids = np.load(DATA / "main_holdout_pids.npy")
    test_ids = np.searchsorted(pid, test_pids).astype(np.int32)
    if not np.array_equal(pid[test_ids], test_pids):
        raise ValueError("holdout PMIDs do not map to the all-year corpus")
    train_ids = np.setdiff1d(ids, test_ids).astype(np.int32)
    if len(train_ids) != 256768 or len(test_ids) != 2000:
        raise ValueError(("unexpected split", len(train_ids), len(test_ids)))
    print("build history", flush=True)
    mem = data20.history(t, papers, train_ids)
    rows = papers[train_ids]
    mask = rows >= 0
    counts = mask.sum(axis=1).astype(np.int32)
    ends = rows[mask].astype(np.int32)
    ptr = np.r_[0, np.cumsum(counts, dtype=np.int64)].astype(np.int32)
    blocked = data20.block_keys(
        np.arange(len(train_ids), dtype=np.int32), ptr, ends, len(t.par)
    )
    print("blocked", len(blocked), flush=True)
    coef = np.load(TRAIN / "models" / "P2_full_all_holdout.npz")["coef"]
    p_list, a_list, y_list, fork_list = [], [], [], []
    for i in test_ids:
        chain = papers[i]
        chain = chain[chain >= 0].astype(np.int32)
        if len(chain) < 2:
            continue
        for ia, a in enumerate(chain):
            for iy, y in enumerate(chain):
                if ia == iy:
                    continue
                fork = int(t.h[kernel20.lca(t, int(a), int(y))]) + 2
                if fork <= 6:
                    p_list.append(int(i))
                    a_list.append(int(a))
                    y_list.append(int(y))
                    fork_list.append(fork)
    p0 = np.asarray(p_list, dtype=np.int32)
    a0 = np.asarray(a_list, dtype=np.int32)
    y0 = np.asarray(y_list, dtype=np.int32)
    fork0 = np.asarray(fork_list, dtype=np.int16)
    keep = ~data20.known(blocked, len(t.par), a0.astype(np.int64), y0.astype(np.int64))
    p0, a0, y0, fork0 = p0[keep], a0[keep], y0[keep], fork0[keep]
    print("far records", len(p0), "papers", len(np.unique(p0)), flush=True)
    if len(p0) != 7976 or len(np.unique(p0)) != 1694:
        raise ValueError(("unexpected heldout far count", len(p0), len(np.unique(p0))))
    q, iq = np.unique(a0, return_inverse=True)
    beta = np.ascontiguousarray(coef, dtype=np.float64).reshape(1, -1)
    top, logp = kernel20.search_many(
        t, mem, q.astype(np.int32), beta, 10, blocked
    )
    top, logp = top[:, 0, :], logp[:, 0, :]
    if len(q) != 5124:
        raise ValueError(("unexpected unique query count", len(q)))
    year = np.asarray(built["year"])[p0]
    r = dict(p=p0, a=a0, y=y0, fork=fork0, year=year, q=q, iq=iq,
             top=top, logp=logp)
    np.savez_compressed(DATA / "main_holdout_eval.npz", **r,
                        test_pids=test_pids.astype(np.int64))
    print("snapshot written", len(q), len(p0), flush=True)
    return built, r, mem, blocked


def field_node(t, nodes):
    u = np.asarray(nodes, dtype=np.int32).copy()
    while np.any(t.h[u] > 1):
        u = np.where(t.h[u] > 1, t.par[u], u)
    return u


def matched_control(t, counts, r, real, mem, blocked):
    """Stratified matched-input exchange, adapted to the all-year holdout."""
    q, iq, top = r["q"], r["iq"], r["top"]
    n = len(t.par)
    fields = field_node(t, q)
    depth_bin = np.digitize(
        np.asarray(t.h)[q], np.quantile(np.asarray(t.h)[q], [.2, .40, .60, .80])
    ).astype(np.int32)
    logw = np.log1p(np.asarray(t.width)[q])
    width_bin = np.digitize(
        logw, np.quantile(logw, [.10, .25, .50, .75, .90, .97])
    ).astype(np.int32)
    support = np.asarray(mem.support)[q]
    supported = (support > 0).astype(np.int32)
    groups = {}
    for i, key in enumerate(zip(fields.tolist(), depth_bin.tolist(),
                                width_bin.tolist(), supported.tolist())):
        groups.setdefault(key, []).append(i)
    rng = np.random.default_rng(140917)
    donor = np.full(len(q), -1, dtype=np.int32)
    for members in groups.values():
        members = np.asarray(members, dtype=np.int32)
        if len(members) < 2:
            continue
        perm = members[rng.permutation(len(members))]
        for j in range(0, len(perm) - 1, 2):
            donor[perm[j]] = perm[j + 1]
            donor[perm[j + 1]] = perm[j]
    safe = np.maximum(donor, 0)
    alt = top[safe]
    conflict = np.any(
        (q[:, None] == alt) | data20.known(blocked, n, q[:, None], alt), axis=1
    )
    valid = (donor >= 0) & ~conflict & ~conflict[safe]
    ids = np.flatnonzero(valid)
    if len(ids) == 0 or not np.array_equal(donor[donor[ids]], ids):
        raise ValueError("matched exchange is not reciprocal")
    keep = valid[iq]
    transferred = np.where(valid[:, None], alt, top)
    control = best_hits(metric_values(t, counts, dict(r, top=transferred)))[keep]
    observed = real[keep]
    papers = r["p"][keep]
    scores = np.stack((observed, control, observed - control), axis=1)
    ci = estimates(papers, scores, SEED + 10).reshape(3, 2, 3)
    summary_rows = []
    for group, name in enumerate(("model", "control", "difference")):
        for j, metric in enumerate(KEYS):
            summary_rows.append(
                dict(metric=metric, threshold_pct=TARGETS[j], group=name,
                     **units(papers), inputs=len(ids), match_seed=140917,
                     bootstrap=BOOT, count=int(scores[:, group, j].sum()),
                     **stat(ci[group, j]))
            )
    save("comparison", summary_rows)
    reasons = np.where(donor < 0, "unmatched",
                       np.where(valid, "included", "invalid exchange"))
    save("exchange_inputs", dict(
        query=q, partner=np.where(donor >= 0, q[safe], -1), field=fields,
        depth_bin=depth_bin, width_bin=width_bin, supported=supported,
        valid=valid.astype(int), reason=reasons,
    ))
    save("exchange_records", dict(
        paper_row=papers, input=r["a"][keep], target=r["y"][keep],
        partner=q[donor[iq[keep]]], coverage_model=observed[:, 0],
        coverage_control=control[:, 0], reduction_model=observed[:, 1],
        reduction_control=control[:, 1],
    ))
    print("matched comparison", len(papers), "records,", len(ids), "inputs", flush=True)
    return summary_rows


def run_panels(t, r, m, counts, built, mem, blocked):
    q, s, den, num, length, progress, base, shared = m
    p, a = r["p"], r["a"]
    best = np.stack((q.max(1), s.max(1)), axis=1)
    grid = sorted(set(range(101)) | {99.5, 99.9, 99.99, 99.999})
    curve = summary(p, best, SEED, thresholds=(grid, grid))
    save("thresholds", curve)
    for j, key in enumerate(KEYS):
        vals = best[:, j]
        jump = np.unique(np.r_[0.0, vals, 1.0])
        flags = vals[:, None] >= jump[None, :]
        flags[:, 0] = vals > 0
        est = estimates(p, flags, SEED)
        save(key + "_steps",
             [dict(threshold_pct=100 * u, **stat(v)) for u, v in zip(jump, est)])
    pos = np.stack((hit(q, TARGETS[0]), hit(s, TARGETS[1])), axis=2).astype("d")
    slope = np.arange(1.0, 11.0) - 5.5
    contrast = np.concatenate((
        pos,
        pos[:, :3].mean(1, keepdims=True) - pos[:, -3:].mean(1, keepdims=True),
        (pos * slope[None, :, None]).sum(1, keepdims=True) / (slope @ slope),
    ), axis=1)
    ci = estimates(p, contrast, SEED + 1).reshape(12, 2, 3)
    save("rank", [
        dict(rank=i + 1, metric=key, threshold_pct=TARGETS[j], **units(p),
             hits=int(pos[:, i, j].sum()), **stat(ci[i, j]))
        for j, key in enumerate(KEYS) for i in range(10)
    ])
    save("trend", [
        dict(contrast=label, metric=key, threshold_pct=TARGETS[j], **units(p),
             nonincreasing=bool((np.diff(ci[:10, j, 0]) <= 0).all()),
             **stat(ci[i, j]))
        for j, key in enumerate(KEYS)
        for i, label in [(10, "mean ranks 1-3 minus 8-10"),
                         (11, "linear slope per rank")]
    ])
    import orjson
    tree_json = orjson.loads(TREE_SOURCE.read_bytes())
    u = field_node(t, a)
    u_values = set(np.unique(u).tolist())
    labels_by_index = {
        i: node.get("name", "")
        for i, node in enumerate(tree_json.values()) if i in u_values
    }
    ids = {labels_by_index[k]: k for k in u_values}
    if set(ids) != set(FIELDS):
        raise ValueError(("unexpected input fields", set(ids), set(FIELDS)))
    rows = []
    for i, (ch, en) in enumerate(FIELDS.items()):
        keep = u == ids[ch]
        rows.extend(summary(p[keep], best[keep], SEED + 2 + i, field=en))
    save("fields", rows)
    for key, grid_j in zip(KEYS, GRID):
        for th in grid_j:
            pooled = sum(x["hits"] for x in rows
                         if x["metric"] == key and x["threshold_pct"] == th)
            assert pooled == int(hit(best[:, KEYS.index(key)], th).sum())
    ix = q.argmax(1)
    k = np.arange(len(p))
    save("records", dict(
        paper_row=p, input=a, target=r["y"], shared_ancestor=base,
        best_rank=ix + 1, best_candidate=r["top"][r["iq"], ix],
        recovered_node=np.where(q.max(1) > 0, shared[k, ix], base),
        recovered_steps=progress.max(1), target_steps=length,
        baseline_papers=den, remaining_papers=num.min(1),
        coverage=best[:, 0], reduction=best[:, 1],
    ))
    region = np.where(best[:, 0] > 0, shared[k, ix], base)
    angular_area = np.where(best[:, 0] == 1, t.width[len(t.par) + r["y"]],
                            t.width[region])
    checks = dict(
        records=len(p), papers=len(np.unique(p)), inputs=len(np.unique(a)),
        conditions=len(np.unique(np.stack((p, a), 1), axis=0)),
        distinct_papers=int(den.max()), terminal_assignments=int(t.width[0]),
        bootstrap=BOOT, seed=SEED,
        count_check_90pct_by_angular_width=int((10 * angular_area <= t.width[base]).sum()),
        count_check_90pct_by_unique_papers=int((10 * num.min(1) <= den).sum()),
        source_window="all-year fixed holdout", trained_through="all-year holdout model",
        holdout_papers=2000, training_papers=256768,
        model="P2_full_all_holdout.npz",
    )
    (DATA / "checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    real = best_hits(m)
    matched_control(t, counts, r, real, mem, blocked)
    print("B-D main-model tables written", flush=True)


def main():
    global DATA, TREE_SOURCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None,
                        help="Version-owned figure6 data directory; defaults to the source seed data directory.")
    parser.add_argument("--tree", type=Path, default=None,
                        help="Optional topic-tree JSON for field labels; defaults to data/input/主题树文件.json.")
    args = parser.parse_args()
    if args.data is not None:
        DATA = args.data.resolve()
    if args.tree is not None:
        TREE_SOURCE = args.tree.resolve()
    DATA.mkdir(parents=True, exist_ok=True)
    built, r, mem, blocked = build_snapshot()
    t = built["tree"]
    x = sparse.load_npz(ALL_YEAR_INPUT / "X.npz").tocsr()
    counts = np.asarray(x.astype("i4") @ built["clean"].astype("i4")).ravel()
    if int(counts.max()) != 262942:
        raise ValueError(("distinct paper count", counts.max()))
    print("counts", int(counts.max()), flush=True)
    m = metric_values(t, counts, r)
    run_panels(t, r, m, counts, built, mem, blocked)
    (DATA / "main_holdout_source.json").write_text(
        json.dumps({
            "model": "P2_full_all_holdout.npz",
            "training_papers": 256768,
            "holdout_papers": 2000,
            "evaluation_records": int(len(r["p"])),
            "evaluation_papers": int(len(np.unique(r["p"]))),
            "unique_inputs": int(len(r["q"])),
            "seed": 20261218,
            "labels": "B-D main-model held-out evaluation; E remains historical cutoffs",
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
