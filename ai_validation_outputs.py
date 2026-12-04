from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from ai_validation_sampling import filehash, load_json


def read_preprocessed(args, include_papers=False):
    import preprocess as pre

    staging = args.output
    staging.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tmp_preprocess_", dir=staging) as temp:
        folder = Path(temp)
        tree_path = folder / "主题树文件_preprocessed.json"
        pre.preprocess_tree(args.tree, args.papers, tree_path)
        tree = load_json(tree_path)
        papers = None
        if include_papers:
            pre.preprocess_paper_library(args.papers, folder / "论文库文件_preprocessed.json")
            papers = load_json(folder / "论文库文件_preprocessed.json")
        hashes = {p.name: filehash(p) for p in folder.glob("*.json")}
    return (tree, papers, hashes)
