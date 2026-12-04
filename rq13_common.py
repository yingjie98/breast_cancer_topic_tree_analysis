from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from project_config import analysis_scope, analysis_year_bounds
from scipy import sparse

BASE = Path(__file__).resolve().parent

OUT1 = BASE / "2_主题树可靠性分析_output"

SEED = 20260906

(START, END) = analysis_year_bounds("reliability")

ANALYSIS_SCOPE = analysis_scope("reliability")


def dump(obj, path):
    def conv(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x))

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=conv), encoding="utf-8"
    )


def save_table(df, out, name):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def adjust(p, method="BH"):
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    good = np.where(np.isfinite(p))[0]
    ix = good[np.argsort(p[good])]
    n = len(ix)
    if n:
        v = p[ix] * n / np.arange(1, n + 1)
        if method == "BY":
            v *= np.sum(1 / np.arange(1, n + 1))
        q[ix] = np.minimum(1, np.minimum.accumulate(v[::-1])[::-1])
    return q


class Data:
    def __init__(self):
        folder = BASE / "预处理数据"
        self.source_paths = [
            folder / "主题树文件_preprocessed.json",
            folder / "论文库文件_preprocessed.json",
        ]
        (self.tree, self.papers) = [
            json.loads(p.read_text(encoding="utf-8")) for p in self.source_paths
        ]
        universe = set().union(*(set(n["all_paper_pmid"]) for n in self.tree.values()))
        self.pmids = sorted(
            (
                int(k)
                for (k, v) in self.papers.items()
                if int(k) in universe
                and (START is None or int(v.get("year") or 0) >= START)
                and (END is None or int(v.get("year") or 0) <= END)
            )
        )
        self._pmid_set = frozenset(self.pmids)
        self.pi = {p: i for (i, p) in enumerate(self.pmids)}
        self.years = np.array([self.papers[str(p)]["year"] for p in self.pmids], int)
        dated = self.years[self.years > 0]
        self.year_range = [int(dated.min()), int(dated.max())] if len(dated) else [None, None]
        self.texts = [
            str(self.papers[str(p)].get("TandA") or self.papers[str(p)].get("Title") or "").strip()
            for p in self.pmids
        ]
        self.ids = sorted(self.tree, key=lambda k: (self.tree[k]["level"], k))
        self.ni = {k: i for (i, k) in enumerate(self.ids)}
        self.parent = {c: p for (p, n) in self.tree.items() for c in n["children_ids"]}
        self.paths = {}
        for k in self.ids:
            self.paths[k] = self.paths.get(self.parent.get(k), []) + [k]
        self.ix = {
            k: np.array(
                sorted((self.pi[int(p)] for p in set(n["all_paper_pmid"]) if int(p) in self.pi)),
                dtype=np.int32,
            )
            for (k, n) in self.tree.items()
        }
        self.counts = {k: len(v) for (k, v) in self.ix.items()}
        self.eligible = [k for k in self.ids if self.counts[k] >= 3]
        self.ei = {k: i for (i, k) in enumerate(self.eligible)}
        self.fingerprint = hashlib.sha256(
            "\n".join((f"{p}\t{t}" for (p, t) in zip(self.pmids, self.texts))).encode()
        ).hexdigest()

    def incidence(self, ids):
        cols = np.concatenate([self.ix[k] for k in ids])
        rows = np.repeat(np.arange(len(ids)), [self.counts[k] for k in ids])
        return sparse.csr_matrix(
            (np.ones(len(cols), np.float32), (rows, cols)), shape=(len(ids), len(self.pmids))
        )

    def context(self, k, level=4):
        path = self.paths[k]
        return path[level - 1] if len(path) >= level else None

    def meta(self, k):
        n = self.tree[k]
        return dict(
            node_id=k,
            name=n["name"],
            level=n["level"],
            total_papers=self.counts[k],
            unique_papers=len(set(n.get("unique_pmids", [])) & self._pmid_set),
            parent_id=self.parent.get(k, ""),
        )
