from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def pair_nodes(pubmedbert, tfidf):
    if pubmedbert.empty or tfidf.empty:
        raise ValueError("Embedding comparison requires nonempty node tables")
    if pubmedbert.node_id.duplicated().any() or tfidf.node_id.duplicated().any():
        raise ValueError("Embedding comparison contains duplicate node IDs")
    a = pubmedbert[["node_id", "W_real"]].rename(columns={"W_real": "w_bar_PubMedBERT"})
    b = tfidf[["node_id", "W_real"]].rename(columns={"W_real": "w_bar_TFIDF"})
    paired = a.merge(b, on="node_id", how="outer", validate="one_to_one", indicator=True)
    if not paired["_merge"].eq("both").all():
        raise ValueError("Embedding comparison node sets differ")
    paired = paired.drop(columns="_merge")
    if not np.isfinite(paired[["w_bar_PubMedBERT", "w_bar_TFIDF"]].to_numpy(float)).all():
        raise ValueError("Embedding comparison contains missing/nonfinite raw values")
    return paired


def rank_correlation(paired):
    rho = float(spearmanr(paired.w_bar_PubMedBERT, paired.w_bar_TFIDF).statistic)
    if not np.isfinite(rho):
        raise ValueError("Spearman correlation cannot be estimated from constant values")
    return rho
