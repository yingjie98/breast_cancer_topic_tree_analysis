from __future__ import annotations

import itertools
import time

import pandas as pd
from rq13_common import (
    ANALYSIS_SCOPE,
    END,
    OUT1,
    SEED,
    START,
    Data,
    adjust,
    dump,
    hashlib,
    normalize,
    np,
    save_table,
)
from scipy import stats
from threadpoolctl import threadpool_limits

B = 999


def sibling_sample(d):
    rng = np.random.default_rng(SEED)
    rows = []
    by_level = {}
    for node_id in d.eligible:
        level = d.tree[node_id]["level"]
        if level >= 3:
            by_level.setdefault(level, []).append(node_id)
    for lev, ids in sorted(by_level.items()):
        for korder in range(1, lev):
            groups = {}
            for node in ids:
                path = d.paths[node]
                anc = path[lev - korder - 1]
                child = path[lev - korder]
                groups.setdefault(anc, {}).setdefault(child, []).append(node)
            blocks = []
            weights = []
            for sub in groups.values():
                for a, b in itertools.combinations(sub.values(), 2):
                    blocks.append((a, b))
                    weights.append(len(a) * len(b))
            total = sum(weights)
            if not total:
                continue
            cumulative = np.cumsum(weights, dtype=np.int64)
            ranks = np.sort(rng.choice(total, min(500, total), replace=False))
            for r in ranks:
                bi = np.searchsorted(cumulative, r, side="right")
                offset = int(r - (cumulative[bi - 1] if bi else 0))
                (a, b) = blocks[bi]
                (na, nb) = (a[offset // len(b)], b[offset % len(b)])
                rows.append(
                    dict(
                        level=lev,
                        k=korder,
                        node_A=na,
                        node_B=nb,
                        A_papers=d.counts[na],
                        B_papers=d.counts[nb],
                        candidate_pairs=total,
                        sampled_pairs=len(ranks),
                        sampling_fraction=len(ranks) / total,
                        paper_jaccard=len(np.intersect1d(d.ix[na], d.ix[nb]))
                        / len(np.union1d(d.ix[na], d.ix[nb])),
                    )
                )
    return pd.DataFrame(rows)


def jt_stat(groups):
    value = 0.0
    for a, b in itertools.combinations(groups, 2):
        s = np.sort(np.asarray(a))
        b = np.asarray(b)
        value += np.sum(np.searchsorted(s, b, "left")) + 0.5 * np.sum(
            np.searchsorted(s, b, "right") - np.searchsorted(s, b, "left")
        )
    return float(value)


def sibling_analysis(d, centers, pairs, label):
    rng = np.random.default_rng(SEED + 2)
    rows = []
    summ = []
    posts = []
    p = pairs.copy()
    a = np.array([d.ei[k] for k in p.node_A])
    b = np.array([d.ei[k] for k in p.node_B])
    p["cosine_distance"] = 1 - np.sum(centers[a] * centers[b], axis=1)
    for lev, ix0 in p.groupby("level").groups.items():
        ix = np.array(list(ix0))
        sub = p.loc[ix]
        ks = sorted(sub.k.unique())
        groups = [sub.loc[sub.k == k, "cosine_distance"].values for k in ks]
        kw = stats.kruskal(*groups) if len(groups) > 1 else None
        testable = len(ks) >= 3 and min(map(len, groups)) >= 30
        rho = stats.spearmanr(sub.k, sub.cosine_distance).statistic if len(ks) > 1 else np.nan
        obs_jt = jt_stat(groups) if len(ks) > 1 else np.nan
        far = ks[-1]
        effect = np.mean(groups[-1]) - np.mean(groups[0]) if len(ks) > 1 else np.nan
        nullrho = []
        nulljt = []
        ci = []
        vertices = sorted(set(a[ix]) | set(b[ix]))
        vmap = {v: i for (i, v) in enumerate(vertices)}
        aa = np.array([vmap[v] for v in a[ix]])
        bb = np.array([vmap[v] for v in b[ix]])
        local = centers[vertices]
        K = sub.k.to_numpy()
        sizes = np.array([d.counts[d.eligible[i]] for i in vertices])
        strata = np.floor(np.log2(sizes)).astype(int)
        for r in range(B if testable else 0):
            perm = np.arange(len(vertices))
            for s in np.unique(strata):
                sel = np.where(strata == s)[0]
                perm[sel] = rng.permutation(sel)
            z = 1 - np.sum(local[perm[aa]] * local[perm[bb]], axis=1)
            nullrho.append(stats.spearmanr(K, z).statistic)
            nulljt.append(jt_stat([z[K == k] for k in ks]))
        group_ci = {k: [] for k in ks}
        for r in range(499):
            w = rng.exponential(size=len(vertices))
            dw = w[aa] * w[bb]
            v = sub.cosine_distance.to_numpy()
            means = {k: float(np.average(v[K == k], weights=dw[K == k])) for k in ks}
            for k in ks:
                group_ci[k].append(means[k])
            if len(ks) > 1:
                ci.append(means[far] - means[ks[0]])
        for k, vals in zip(ks, groups):
            sg = sub[sub.k == k]
            summ.append(
                dict(
                    level=lev,
                    k=k,
                    n=len(vals),
                    candidate_pairs=int(sg.candidate_pairs.iloc[0]),
                    coverage=float(sg.sampling_fraction.iloc[0]),
                    mean=np.mean(vals),
                    SD=np.std(vals, ddof=1) if len(vals) > 1 else np.nan,
                    median=np.median(vals),
                    Q1=np.quantile(vals, 0.25),
                    Q3=np.quantile(vals, 0.75),
                    CI_low=np.quantile(group_ci[k], 0.025),
                    CI_high=np.quantile(group_ci[k], 0.975),
                )
            )
        rows.append(
            dict(
                level=lev,
                n_pairs=len(sub),
                k_groups=len(ks),
                min_group_n=min(map(len, groups)),
                KW_stat=kw.statistic if kw else np.nan,
                KW_P_naive=kw.pvalue if kw else np.nan,
                JT_stat=obs_jt,
                JT_P_node_permutation=(1 + sum((x >= obs_jt for x in nulljt))) / (B + 1)
                if testable
                else np.nan,
                rho=rho,
                rho_P_node_permutation=(1 + sum((x >= rho for x in nullrho))) / (B + 1)
                if testable
                else np.nan,
                effect_far_minus_k1=effect,
                CI_low=np.quantile(ci, 0.025) if ci else np.nan,
                CI_high=np.quantile(ci, 0.975) if ci else np.nan,
                status="逐层节点置换" if testable else "组数或样本不足，仅描述；不跨层混合",
            )
        )
        if len(ks) > 1:
            vals = sub.cosine_distance.to_numpy()
            ranks = stats.rankdata(vals)
            N = len(vals)
            (_, cnt) = np.unique(vals, return_counts=True)
            var = N * (N + 1) / 12 - np.sum(cnt**3 - cnt) / (12 * (N - 1))
            for x, y in itertools.combinations(ks, 2):
                (nx, ny) = (sum(K == x), sum(K == y))
                z = (
                    (ranks[K == y].mean() - ranks[K == x].mean()) / np.sqrt(var * (1 / nx + 1 / ny))
                    if var > 0
                    else 0
                )
                posts.append(
                    dict(
                        level=lev,
                        k1=x,
                        k2=y,
                        z=z,
                        P_Bonferroni_naive=min(
                            1, 2 * stats.norm.sf(abs(z)) * len(ks) * (len(ks) - 1) / 2
                        ),
                        use="描述性诊断；共享节点使常规独立样本P值不适合作主证据",
                    )
                )
        print(f"{label} sibling level {lev}: {len(sub)} pairs", flush=True)
    tests = pd.DataFrame(rows)
    tests["JT_q_BH"] = adjust(tests.JT_P_node_permutation)
    tests["JT_q_BY"] = adjust(tests.JT_P_node_permutation, "BY")
    tests["rho_q_BY"] = adjust(tests.rho_P_node_permutation, "BY")
    for name, df in [
        ("旁系抽样明细", p),
        ("旁系距离汇总", pd.DataFrame(summ)),
        ("旁系逐层检验", tests),
        ("Dunn诊断", pd.DataFrame(posts)),
    ]:
        save_table(df, OUT1, f"{label}_{name}")
    return tests


def semantic(d, label, pairs):
    import torch

    E = np.load(OUT1 / "语义向量" / f"{label}.npy")
    M = d.incidence(d.eligible)
    counts = np.array([d.counts[k] for k in d.eligible], float)
    centers = M @ E / counts[:, None]
    W = 1 - np.linalg.norm(centers, axis=1)
    np.save(OUT1 / "语义向量" / f"{label}_node_centers.npy", normalize(centers))
    rows = [d.meta(k) for k in d.eligible]
    node = pd.DataFrame(rows)
    node["W_real"] = W
    edge_keys = [k for k in d.eligible if d.parent.get(k) in d.ei]
    child = np.array([d.ei[k] for k in edge_keys])
    parent = np.array([d.ei[d.parent[k]] for k in edge_keys])
    delta = W[parent] - W[child]
    informative = counts[parent] > counts[child]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(8)
    TM = torch.sparse_csr_tensor(
        torch.tensor(M.indptr, device=dev),
        torch.tensor(M.indices, device=dev),
        torch.tensor(M.data, device=dev),
        size=M.shape,
        device=dev,
    )
    TE = torch.tensor(E, device=dev)
    TC = torch.tensor(counts[:, None], dtype=torch.float32, device=dev)
    rng = np.random.default_rng(SEED + 1)
    null = np.empty((len(counts), B), np.float32)
    start = time.time()
    null_path = OUT1 / "语义向量" / f"{label}_W_null.npy"
    if null_path.exists():
        null = np.load(null_path)
    else:
        with torch.inference_mode():
            for b in range(B):
                perm = torch.tensor(rng.permutation(len(E)), device=dev)
                z = torch.sparse.mm(TM, TE[perm]) / TC
                null[:, b] = (1 - torch.linalg.vector_norm(z, dim=1)).cpu().numpy()
                if b % 100 == 0:
                    print(f"{label} permutation {b}/{B}; {time.time() - start:.0f}s", flush=True)
        np.save(null_path, null)
    node["W_null_mean"] = null.mean(1)
    node["cohesion_excess"] = null.mean(1) - W
    node["P_lower"] = (1 + (null <= W[:, None] + 1e-07).sum(1)) / (B + 1)
    node["q_BH"] = adjust(node.P_lower)
    node["q_BY"] = adjust(node.P_lower, "BY")
    node["percentile_lower_100"] = (null[:, :100] <= W[:, None] + 1e-07).mean(1)
    node = pd.concat(
        [node, pd.DataFrame(null[:, :100], columns=[f"W_perm_{j + 1}" for j in range(100)])], axis=1
    )
    save_table(node, OUT1, f"{label}_节点内聚度")
    dn = null[parent] - null[child]
    edges = pd.DataFrame(
        {
            "child_id": edge_keys,
            "child_level": [d.tree[k]["level"] for k in edge_keys],
            "child_total_papers": counts[child].astype(int),
            "parent_id": [d.parent[k] for k in edge_keys],
            "parent_total_papers": counts[parent].astype(int),
            "W_parent": W[parent],
            "W_child": W[child],
            "delta": delta,
            "delta_null_mean": dn.mean(1),
            "delta_excess": delta - dn.mean(1),
            "informative_size_change": informative,
            "expected_direction": delta > 1e-07,
            "P_upper": (1 + (dn >= delta[:, None] - 1e-07).sum(1)) / (B + 1),
        }
    )
    edges["q_BY"] = adjust(edges.P_upper, "BY")
    save_table(edges, OUT1, f"{label}_父子边")
    vert = []
    for lev in [0] + sorted(edges.child_level.unique()):
        for mode in ["all", "nonidentical_sets"]:
            use = np.ones(len(edges), bool) if lev == 0 else edges.child_level.to_numpy() == lev
            if mode != "all":
                use &= informative
            v = delta[use]
            nd = dn[use]
            if len(v) == 0:
                continue
            obs = np.median(v)
            nv = np.median(nd, axis=0)
            cluster = np.unique(parent[use], return_inverse=True)[1]
            ncl = cluster.max() + 1
            order = np.argsort(v)
            vs = v[order]
            bootmed = []
            for r in range(999):
                weights = np.bincount(rng.integers(0, ncl, ncl), minlength=ncl)[cluster][order]
                cum = np.cumsum(weights)
                cut = cum[-1] / 2
                at = np.searchsorted(cum, cut, side="left")
                if cum[at] == cut and at + 1 < len(vs):
                    nxt = at + 1
                    while nxt < len(vs) - 1 and weights[nxt] == 0:
                        nxt += 1
                    bootmed.append((vs[at] + vs[nxt]) / 2)
                else:
                    bootmed.append(vs[at])
            ci = np.quantile(bootmed, [0.025, 0.975])
            nz = v[np.abs(v) > 1e-07]
            vert.append(
                dict(
                    child_level=lev,
                    subset=mode,
                    n_edges=len(v),
                    parent_clusters=ncl,
                    positive_fraction=np.mean(v > 1e-07),
                    zero_fraction=np.mean(np.abs(v) <= 1e-07),
                    median_delta=obs,
                    null_median_mean=nv.mean(),
                    excess_median_delta=obs - nv.mean(),
                    CI_low=ci[0],
                    CI_high=ci[1],
                    CI_method="999次父节点成组bootstrap；条件描述区间，不完全消除跨分支PMID依赖",
                    P_joint=(1 + sum(nv >= obs - 1e-07)) / (B + 1) if len(v) >= 30 else np.nan,
                    Wilcoxon_P_naive=stats.wilcoxon(nz, alternative="greater").pvalue
                    if len(nz) >= 30
                    else np.nan,
                )
            )
    vert = pd.DataFrame(vert)
    vert["q_BY"] = adjust(vert.P_joint, "BY")
    save_table(vert, OUT1, f"{label}_垂直检验")
    trials = []
    for i, k in enumerate(d.eligible):
        if counts[i] <= 200:
            continue
        cs = normalize(
            np.array([E[rng.choice(d.ix[k], 200, replace=False)].mean(0) for _ in range(3)])
        )
        sim = (cs @ cs.T)[np.triu_indices(3, 1)]
        trials.append(
            dict(
                node_id=k,
                n=int(counts[i]),
                min_repeat_similarity=sim.min(),
                mean_repeat_similarity=sim.mean(),
                threshold_098_pass=bool(sim.min() > 0.98),
                main_method="全量论文中心，无200篇抽样误差",
            )
        )
    save_table(pd.DataFrame(trials), OUT1, f"{label}_200篇抽样敏感性")
    st = sibling_analysis(d, normalize(centers), pairs, label)
    return {
        "nodes": len(node),
        "node_BY_significant": int(sum(node.q_BY < 0.05)),
        "median_W": float(np.median(W)),
        "median_cohesion_excess": float(np.median(node.cohesion_excess)),
        "global_mean_W_P": float((1 + sum(null.mean(0) <= W.mean() + 1e-07)) / (B + 1)),
        "vertical": vert[vert.child_level == 0].replace({np.nan: None}).to_dict("records"),
        "sibling_levels_BY_significant": st.loc[st.JT_q_BY < 0.05, "level"].tolist(),
    }


def expert_pack(d):
    rng = np.random.default_rng(SEED + 5)
    pool = []
    for c in d.eligible:
        p = d.parent.get(c)
        if p not in d.ei or d.tree[p]["level"] < 2:
            continue
        L = d.tree[p]["level"]
        n = d.counts[p]
        pool.append(
            (
                c,
                p,
                f"{('浅层2–4' if L <= 4 else '中层5–7' if L <= 7 else '深层≥8')}_{('小3–10' if n <= 10 else '中11–100' if n <= 100 else '大>100')}",
            )
        )
    groups = {s: [] for (_, _, s) in pool}
    for c, p, s in pool:
        groups[s].append((c, p))
    exact = {s: 300 * len(v) / len(pool) for (s, v) in groups.items()}
    target = {s: int(np.floor(v)) for (s, v) in exact.items()}
    for s in sorted(groups, key=lambda s: exact[s] - target[s], reverse=True)[
        : 300 - sum(target.values())
    ]:
        target[s] += 1
    picked = []
    used = set()
    deficits = {}
    for s in sorted(groups, key=lambda s: len(groups[s])):
        got = 0
        if target[s] == 0:
            deficits[s] = 0
            continue
        for i in rng.permutation(len(groups[s])):
            (c, p) = groups[s][i]
            if c in used or p in used:
                continue
            picked.append((c, p, s))
            used.update([c, p])
            got += 1
            if got >= target[s]:
                break
        deficits[s] = target[s] - got
    remaining = [(c, p, s) for (c, p, s) in pool if c not in used and p not in used]
    for i in rng.permutation(len(remaining)):
        if len(picked) >= 300:
            break
        (c, p, s) = remaining[i]
        if c not in used and p not in used:
            picked.append((c, p, s))
            used.update([c, p])
    rng.shuffle(picked)
    blind = []
    key = []

    def titles(k):
        ix = d.ix[k]
        mid = np.median(d.years[ix])
        order = sorted(ix, key=lambda i: (abs(d.years[i] - mid), d.pmids[i]))[:5]
        return (
            [str(d.papers[str(d.pmids[i])].get("Title", "")) for i in order],
            [d.pmids[i] for i in order],
        )

    for j, (c, p, s) in enumerate(picked, 1):
        (pt, pm) = titles(p)
        (ct, cm) = titles(c)
        sid = f"E{j:03}"
        rec = {"sample_id": sid, "父主题": d.tree[p]["name"], "子主题": d.tree[c]["name"]}
        rec.update({f"父代表标题_{i + 1}": pt[i] if i < len(pt) else "" for i in range(5)})
        rec.update({f"子代表标题_{i + 1}": ct[i] if i < len(ct) else "" for i in range(5)})
        rec.update({"评分_1至4": None, "意见": None})
        blind.append(rec)
        key.append(
            dict(
                sample_id=sid,
                parent_id=p,
                child_id=c,
                stratum=s,
                parent_pmids=";".join(map(str, pm)),
                child_pmids=";".join(map(str, cm)),
            )
        )
    save_table(pd.DataFrame(blind), OUT1, "专家独立盲评模板")
    save_table(pd.DataFrame(key), OUT1, "专家抽样管理员对应表")
    realized = pd.Series([s for (c, p, s) in picked]).value_counts()
    save_table(
        pd.DataFrame(
            [
                dict(
                    stratum=s,
                    pool_n=len(groups[s]),
                    target_n=target[s],
                    sample_n=int(realized.get(s, 0)),
                    initial_deficit=deficits[s],
                )
                for s in groups
            ]
        ),
        OUT1,
        "专家抽样分层分配",
    )
    dump(
        {
            "status": "未提供专家评分；不计算或填补通过率、CVI和AC2",
            "sample_n": len(picked),
            "unique_nodes": len(used),
            "design": "比例分配后实施节点不重复约束；受约束抽样不是简单随机样本，保留各层实际分配；300仅为目标样本量，不能保证±4%精度",
            "scoring": "1完全不支持；2边界模糊；3较为支持；4完全支持。至少2名评分者各自复制模板独立盲评。",
            "I_CVI": "评分≥3的专家比例；2位专家时0.78阈值等价于2人均通过",
            "S_CVI_Ave": "I-CVI的均值",
            "S_CVI_UA": "全部评分者均评分≥3的条目比例",
            "AC2": "使用4级评分与二次权重；提供完整评分后运行专家评分分析程序",
        },
        OUT1 / "专家抽样协议.json",
    )


def main():
    d = Data()
    OUT1.mkdir(parents=True, exist_ok=True)
    audit = {
        "paper_n": len(d.pmids),
        "node_n": len(d.ids),
        "eligible_node_n": len(d.eligible),
        "eligible_fraction": len(d.eligible) / len(d.ids),
        "year_range": d.year_range,
        "requested_year_range": [START, END],
        "analysis_scope": ANALYSIS_SCOPE,
        "seed": SEED,
        "permutations": B,
        "parent_child_subset_violations": sum(
            (not set(d.ix[c]).issubset(set(d.ix[p])) for (c, p) in d.parent.items())
        ),
        "model_source": "pubmedbert_model",
        "sources_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.source_paths
        },
    }
    dump(audit, OUT1 / "数据审计.json")
    expert_pack(d)
    pairs = sibling_sample(d)
    save_table(pairs, OUT1, "旁系配对抽样框架")
    results = {}
    with threadpool_limits(limits=8):
        for label in ["PubMedBERT", "TFIDF_SVD"]:
            results[label] = semantic(d, label, pairs)
            dump(results, OUT1 / "分析结果摘要.json")
    a = pd.read_csv(OUT1 / "PubMedBERT_节点内聚度.csv")
    b = pd.read_csv(OUT1 / "TFIDF_SVD_节点内聚度.csv")
    corr = {
        "W_Spearman": float(stats.spearmanr(a.W_real, b.W_real).statistic),
        "cohesion_excess_Spearman": float(
            stats.spearmanr(a.cohesion_excess, b.cohesion_excess).statistic
        ),
    }
    M = d.incidence(d.eligible)
    E = np.load(OUT1 / "语义向量" / "PubMedBERT_mean_sensitivity.npy")
    wm = 1 - np.linalg.norm(M @ E / np.array([d.counts[k] for k in d.eligible])[:, None], axis=1)
    corr["CLS_mean_pool_W_Spearman"] = float(stats.spearmanr(a.W_real, wm).statistic)
    save_table(
        pd.DataFrame(
            {"node_id": d.eligible, "W_CLS": a.W_real, "W_mean_pool": wm, "W_TFIDF_SVD": b.W_real}
        ),
        OUT1,
        "嵌入口径敏感性",
    )
    results["embedding_comparison"] = corr
    dump(results, OUT1 / "分析结果摘要.json")
    print("RQ1 COMPLETE", flush=True)
