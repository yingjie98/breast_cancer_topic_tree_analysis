from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from project_config import PROFILE
from rq13_common import (
    ANALYSIS_SCOPE,
    END,
    OUT1,
    SEED,
    START,
    Data,
    dump,
    hashlib,
    json,
    normalize,
    np,
    save_table,
    sparse,
)


def main():
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    d = Data()
    out = OUT1 / "语义向量"
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "向量元数据.json"
    old = {}
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old["cohort_fingerprint"] != d.fingerprint:
            raise ValueError("Cached cohort differs; choose a new cache directory.")
    model_path = Path(PROFILE["model_dir"])
    meta = {
        "cohort_fingerprint": d.fingerprint,
        "n_papers": len(d.pmids),
        "year_range": d.year_range,
        "requested_year_range": [START, END],
        "analysis_scope": ANALYSIS_SCOPE,
        "pmid_order": d.pmids,
        "max_tokens": 512,
        "pooling": "last_hidden_state[:,0] (CLS), then L2 normalization",
        "model": "local PubMedBERT; no sentence-embedding fine-tuning inferred",
        "model_sha256": hashlib.sha256((model_path / "model.safetensors").read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "seed": SEED,
    }
    if old.get("model_sha256", meta["model_sha256"]) != meta["model_sha256"]:
        raise ValueError("Local model differs from the cached embeddings.")
    meta = {**old, **meta}
    dump(meta, meta_path)
    if not (out / "PubMedBERT.npy").exists():
        torch.manual_seed(SEED)
        torch.set_num_threads(8)
        tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        print("Tokenizer loaded", flush=True)
        tokens = tokenizer(d.texts, truncation=True, max_length=512, padding=False)
        lengths = [len(x) for x in tokenizer(d.texts, truncation=False, verbose=False)["input_ids"]]
        save_table(
            pd.DataFrame(
                {
                    "pmid": d.pmids,
                    "tokens_before_truncation": lengths,
                    "truncated": np.array(lengths) > 512,
                }
            ),
            out,
            "文本截断审计",
        )
        meta["truncated_papers"] = int(sum(np.array(lengths) > 512))
        meta["missing_texts"] = sum((not t for t in d.texts))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = (
            AutoModel.from_pretrained(
                str(model_path), local_files_only=True, attn_implementation="sdpa"
            )
            .to(device)
            .eval()
        )
        meta["device"] = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
        result = np.zeros((len(d.pmids), 768), np.float32)
        mean_result = np.zeros_like(result)
        order = np.argsort([len(x) for x in tokens["input_ids"]])
        started = time.time()
        batch_size = 32
        with torch.inference_mode():
            for a in range(0, len(order), batch_size):
                ix = order[a : a + batch_size]
                batch = tokenizer.pad(
                    [{k: v[int(i)] for (k, v) in tokens.items()} for i in ix],
                    padding=True,
                    return_tensors="pt",
                ).to(device)
                with torch.autocast(
                    device_type=device, dtype=torch.float16, enabled=device == "cuda"
                ):
                    z = model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1)
                result[ix] = z[:, 0].float().cpu().numpy()
                mean_result[ix] = ((z.float() * mask).sum(1) / mask.sum(1)).cpu().numpy()
                if a % (batch_size * 20) == 0:
                    print(
                        f"BERT {min(a + batch_size, len(order))}/{len(order)}; {time.time() - started:.0f}s",
                        flush=True,
                    )
        np.save(out / "PubMedBERT.npy", normalize(result))
        np.save(out / "PubMedBERT_mean_sensitivity.npy", normalize(mean_result))
        dump(meta, meta_path)
        del model
        torch.cuda.empty_cache()
    if not (out / "TFIDF_SVD.npy").exists():
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from threadpoolctl import threadpool_limits

        print("TF-IDF + SVD starting", flush=True)
        vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            stop_words="english",
            min_df=2,
            max_df=0.98,
            max_features=60000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            dtype=np.float32,
        )
        with threadpool_limits(limits=8):
            X = vectorizer.fit_transform(d.texts)
            svd = TruncatedSVD(
                n_components=min(768, X.shape[1] - 1, len(d.pmids) - 1), n_iter=7, random_state=SEED
            )
            z = normalize(svd.fit_transform(X))
        np.save(out / "TFIDF_SVD.npy", z)
        sparse.save_npz(out / "TFIDF_sparse.npz", X)
        dump(
            {
                "shape": X.shape,
                "components": z.shape[1],
                "explained_variance_sum": float(svd.explained_variance_ratio_.sum()),
                "max_features": 60000,
                "min_df": 2,
                "max_df": 0.98,
                "ngram_range": [1, 2],
                "sublinear_tf": True,
                "stop_words": "sklearn english",
                "cohort_fingerprint": d.fingerprint,
            },
            out / "TFIDF参数.json",
        )
    print("Both embedding tracks complete", flush=True)
