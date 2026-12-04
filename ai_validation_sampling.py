from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from project_config import analysis_scope, analysis_year_bounds

SEED = 20261029

VERSION = "ai-content-validation-v2-balanced"

RUBRIC = [
    ["1", "主要内容与分类明显不符", "主要研究内容几乎未被覆盖", "无合理细化关系，或方向明显相反"],
    [
        "2",
        "部分相关，但有实质性错配或无依据推断",
        "遗漏重要研究主题或关键角度",
        "相关但属于并列、泛化或关系不清",
    ],
    [
        "3",
        "主要正确，仅有次要不精确",
        "覆盖核心内容，存在少量次要遗漏",
        "基本构成合理细分，边界或表述略含糊",
    ],
    [
        "4",
        "全部路径有内容依据，无实质错误",
        "充分覆盖核心对象、问题和关键角度，层级适当",
        "给定语境下明确、方向正确的细分",
    ],
]


def dump(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        ),
        encoding="utf-8",
    )
    temp.replace(path)


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def filehash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(df, root, name):
    folder = Path(root) / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / (name + ".csv"), index=False, encoding="utf-8-sig")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def extract_text(paper):
    tandem = str(paper.get("TandA") or "")
    match = re.search("\\bTitle\\s*:\\s*(.*?)\\s*;?\\s*Abstract\\s*:\\s*(.*)", tandem, re.I | re.S)
    title = str(paper.get("Title") or (match.group(1) if match else "")).strip()
    abstract = str(paper.get("Abstract") or (match.group(2) if match else "")).strip()
    if abstract.lower() in ("none", "nan", "no abstract available", ""):
        abstract = ""
    return (title, abstract)


def maximal_nodes(nodes, parent):
    return sorted(set(nodes) - {parent[k] for k in nodes if k in parent})


def allocate(total, sizes, block_size=2):
    keys = sorted(sizes)
    ideal = {k: total * sizes[k] / sum(sizes.values()) for k in keys}
    result = {k: min(int(ideal[k]), sizes[k] // block_size) for k in keys}
    while sum(result.values()) < total:
        choices = [k for k in keys if result[k] < sizes[k] // block_size]
        if not choices:
            raise ValueError("不足1000个合格不同论文。")
        k = max(choices, key=lambda k: (ideal[k] - result[k], k))
        result[k] += 1
    return result


def edge_group_counts(population, cap=50):
    return (
        {"original": cap // 2, "random_mismatch": cap // 2}
        if population >= cap
        else {"original": population}
    )


def prepare(args):
    root = args.output
    cache = root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    (start_year, end_year) = analysis_year_bounds("reliability")
    source = {"tree": filehash(args.tree), "papers": filehash(args.papers)}
    requested = {
        "version": VERSION,
        "sources": source,
        "seed": SEED,
        "rounds": args.rounds,
        "model": args.model,
        "paper_count": 1000,
        "edge_cap": 50,
        "year_range": [start_year, end_year],
        "analysis_scope": analysis_scope("reliability"),
        "temperature": 0.3,
        "top_p": 0.9,
        "max_tokens": 2048,
        "paper_groups": {"original": 500, "random_mismatch": 500},
        "edge_large_level_groups": {"original": 25, "random_mismatch": 25},
        "small_levels": "census original only",
        "min_valid_rounds": 3,
        "summary": "mean of the three model rounds",
    }
    protocol = cache / "protocol.json"
    if protocol.exists():
        old = load_json(protocol)
        if {k: v for (k, v) in old["settings"].items() if k != "summary"} != {
            k: v for (k, v) in requested.items() if k != "summary"
        }:
            raise ValueError(
                "输入/模型/轮次/抽样规则与冻结版本不同，请指定新的output，不覆盖已有评分。"
            )
        verify_samples(root)
        print("复用冻结样本与协议。", flush=True)
        return
    from ai_validation_outputs import read_preprocessed

    (tree, papers, preprocessed_hashes) = read_preprocessed(args, include_papers=True)
    ids = sorted(tree, key=lambda k: (tree[k]["level"], k))
    parent = {c: p for (p, n) in tree.items() for c in n["children_ids"]}
    paths = {}
    for k in ids:
        paths[k] = paths.get(parent.get(k), []) + [k]
    valid = {
        int(p)
        for (p, v) in papers.items()
        if (start_year is None or int(v.get("year") or 0) >= start_year)
        and (end_year is None or int(v.get("year") or 0) <= end_year)
    }
    inv = collections.defaultdict(set)
    for k in ids:
        for p in set(tree[k]["all_paper_pmid"]):
            if int(p) in valid:
                inv[int(p)].add(k)
    meta = {}
    groups = collections.defaultdict(list)
    excluded = collections.Counter()
    for pmid, nodes in inv.items():
        (title, abstract) = extract_text(papers[str(pmid)])
        if not title or not abstract:
            excluded["missing_title_or_abstract"] += 1
            continue
        terminals = maximal_nodes(nodes, parent)
        if not terminals:
            excluded["no_path"] += 1
            continue
        depth = max((tree[k]["level"] for k in terminals))
        band = (
            0 if len(terminals) == 1 else 1 if len(terminals) <= 3 else 2,
            0 if depth <= 6 else 1 if depth <= 12 else 2,
        )
        meta[pmid] = {
            "title": title,
            "abstract": abstract,
            "terminals": terminals,
            "depth": depth,
            "band": band,
        }
        groups[band].append(pmid)
    while len(groups) > 1 and min(map(len, groups.values())) < 160:
        small = min(groups, key=lambda k: (len(groups[k]), k))
        other = min(
            (k for k in groups if k != small),
            key=lambda k: (abs(k[0] - small[0]) + abs(k[1] - small[1]), k),
        )
        groups[other].extend(groups.pop(small))
    allot = allocate(500, {str(k): len(v) for (k, v) in groups.items()})
    rng = np.random.default_rng(SEED)
    selected = []
    conditions = {}
    stratum = {}
    popsize = {}
    for band, pool in sorted(groups.items()):
        s = str(band)
        picked = rng.choice(sorted(pool), 2 * allot[s], replace=False).tolist()
        b = len(picked) // 2
        labels = ["original"] * b + ["random_mismatch"] * b
        rng.shuffle(labels)
        for pmid, condition in zip(picked, labels):
            selected.append(pmid)
            conditions[pmid] = condition
            stratum[pmid] = s
            popsize[s] = len(pool)
    displayed = {
        p: [" / ".join((tree[k]["name"] for k in paths[t])) for t in meta[p]["terminals"]]
        for p in selected
    }
    tops = {p: {paths[t][1] for t in meta[p]["terminals"] if len(paths[t]) > 1} for p in selected}
    used_donors = set()
    records = []
    for pmid in selected:
        m = meta[pmid]
        condition = conditions[pmid]
        donor = pmid
        if condition != "original":
            candidates = [
                p
                for p in selected
                if p != pmid
                and set(displayed[p]) != set(displayed[pmid])
                and (p not in used_donors)
            ]
            if condition == "near_mismatch":
                candidates = [p for p in candidates if tops[p] & tops[pmid]]
            if not candidates:
                raise ValueError(f"对照候选不足：{pmid}/{condition}。没有增加样本或伪造对照。")
            distances = {
                p: abs(meta[p]["band"][0] - m["band"][0]) + abs(meta[p]["band"][1] - m["band"][1])
                for p in candidates
            }
            best = min(distances.values())
            donor = int(rng.choice(sorted((p for p in candidates if distances[p] == best))))
            used_donors.add(donor)
        payload = {
            "title": m["title"],
            "abstract": m["abstract"],
            "paths": [
                {"path_id": f"P{i + 1:03}", "full_path": s}
                for (i, s) in enumerate(displayed[donor])
            ],
        }
        records.append(
            {
                "task_type": "paper",
                "condition": condition,
                "stratum": stratum[pmid],
                "population_n": popsize[stratum[pmid]],
                "pmid": pmid,
                "donor_pmid": donor,
                "parent_id": "",
                "child_id": "",
                "level": 0,
                "max_level": m["depth"],
                "original_path_count": len(displayed[pmid]),
                "payload": payload,
            }
        )
    edge_counts = collections.Counter()
    level_ids = collections.defaultdict(list)
    for c in ids:
        if c in parent:
            level_ids[tree[c]["level"]].append(c)
    for level, pool in sorted(level_ids.items()):
        counts = edge_group_counts(len(pool))
        n = sum(counts.values())
        picked = rng.choice(pool, n, replace=False).tolist()
        labels = {c: "original" for c in picked}
        if len(pool) >= 50:
            wrong = set(rng.choice(picked, counts["random_mismatch"], replace=False).tolist())
            for c in wrong:
                labels[c] = "random_mismatch"
        used_prompts = set()
        for c in picked:
            p = parent[c]
            condition = labels[c]
            context_ids = paths[p]
            candidate = c
            if condition == "random_mismatch":
                true_names = {tree[k]["name"].strip() for k in tree[p]["children_ids"]}
                choices = [
                    k for k in pool if parent[k] != p and tree[k]["name"].strip() not in true_names
                ]
                rng.shuffle(choices)
                candidate = next(
                    (k for k in choices if (p, tree[k]["name"]) not in used_prompts), None
                )
                if candidate is None:
                    raise ValueError(f"L{level}错配候选不足。")
            elif condition == "reversed":
                context_ids = paths[p][:-1] + [c]
                candidate = p
            context = " / ".join((tree[k]["name"] for k in context_ids))
            payload = {
                "context": context,
                "parent_concept": tree[context_ids[-1]]["name"],
                "child_concept": tree[candidate]["name"],
            }
            used_prompts.add((p, tree[candidate]["name"]))
            records.append(
                {
                    "task_type": "edge",
                    "condition": condition,
                    "stratum": str(level),
                    "population_n": len(pool),
                    "pmid": None,
                    "donor_pmid": None,
                    "parent_id": p,
                    "child_id": c,
                    "candidate_id": candidate,
                    "level": level,
                    "max_level": level,
                    "original_path_count": None,
                    "payload": payload,
                }
            )
            edge_counts[condition] += 1
    rng.shuffle(records)
    from ai_validation_revision import assign_ids

    assign_ids(records, [])
    public = [{k: r[k] for k in ("item_id", "task_type", "input_hash", "payload")} for r in records]
    runid = digest({"settings": requested, "tasks": public})[:20]
    dump(records, cache / "admin_tasks.json")
    dump(public, cache / "public_tasks.json")
    dump(
        {
            "run_id": runid,
            "settings": requested,
            "tasks_sha256": digest(public),
            "admin_tasks_sha256": digest(records),
            "created_from_preprocessed": preprocessed_hashes,
        },
        protocol,
    )
    audit = {
        "eligible_papers": len(meta),
        "excluded_papers": dict(excluded),
        "paper_conditions": dict(collections.Counter(conditions.values())),
        "edge_conditions": dict(edge_counts),
        "edge_populations": {str(k): len(v) for (k, v) in level_ids.items()},
        "paper_stratum_populations": popsize,
        "paper_items": 1000,
        "edge_items": len(records) - 1000,
        "planned_requests": len(records) * args.rounds,
        "max_paper_input_characters": max(
            (
                len(json.dumps(r["payload"], ensure_ascii=False))
                for r in records
                if r["task_type"] == "paper"
            )
        ),
    }
    dump(audit, root / "reports/01_抽样审计.json")
    private = pd.DataFrame([{k: v for (k, v) in r.items() if k != "payload"} for r in records])
    table(private, root, "01_管理员抽样与对照键")
    verify_samples(root)
    print("抽样完成：" + json.dumps(audit, ensure_ascii=False), flush=True)


def verify_samples(root):
    records = load_json(Path(root) / "cache/admin_tasks.json")
    protocol = load_json(Path(root) / "cache/protocol.json")
    public = load_json(Path(root) / "cache/public_tasks.json")
    assert digest(public) == protocol["tasks_sha256"]
    if "admin_tasks_sha256" in protocol:
        assert digest(records) == protocol["admin_tasks_sha256"]
    assert len({r["item_id"] for r in records}) == len(records)
    papers = [r for r in records if r["task_type"] == "paper"]
    edges = [r for r in records if r["task_type"] == "edge"]
    assert len(papers) == 1000 and len({r["pmid"] for r in papers}) == 1000
    settings = protocol["settings"]
    assert collections.Counter((r["condition"] for r in papers)) == settings["paper_groups"]
    assert max(collections.Counter((r["level"] for r in edges)).values()) <= settings["edge_cap"]
    for level in {r["level"] for r in edges}:
        items = [r for r in edges if r["level"] == level]
        N = items[0]["population_n"]
        assert len(items) == min(settings["edge_cap"], N)
        target = (
            settings["edge_large_level_groups"] if N >= settings["edge_cap"] else {"original": N}
        )
        assert collections.Counter((r["condition"] for r in items)) == target
    assert len({r["child_id"] for r in edges}) == len(edges)
    for r, p in zip(records, public):
        assert set(p) == {"item_id", "task_type", "input_hash", "payload"}
        assert r["input_hash"] == digest(p["payload"]) and r["payload"] == p["payload"]
    return records
