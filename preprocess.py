from __future__ import annotations

import json
from pathlib import Path


def prune_tree_pmids(tree, paper_library):
    valid_pmids = {str(pmid).strip() for pmid in paper_library}
    removed_pmids = 0
    for node in tree.values():
        original_pmids = node.get("all_paper_pmid") or []
        filtered_pmids = [pmid for pmid in original_pmids if str(pmid).strip() in valid_pmids]
        removed_pmids += len(original_pmids) - len(filtered_pmids)
        node["all_paper_pmid"] = filtered_pmids
        if "total_papers" in node:
            node["total_papers"] = len(filtered_pmids)
    empty_node_ids = {node_id for (node_id, node) in tree.items() if not node["all_paper_pmid"]}
    for node_id in empty_node_ids:
        del tree[node_id]
    for node in tree.values():
        node["children_ids"] = [
            child_id for child_id in node.get("children_ids", []) if child_id in tree
        ]
    print(
        f"主题树 PMID 清理完成：移除 {removed_pmids} 条不存在于论文库的 PMID，删除 {len(empty_node_ids)} 个 all_paper_pmid 为空的节点。"
    )


def compute_exclusive_pmids(tree):
    def dfs(node_id):
        node = tree[node_id]
        own = set(node["all_paper_pmid"])
        descendants = set().union(*(dfs(child) for child in node["children_ids"]))
        node["unique_pmids"] = sorted(own - descendants, key=str)
        return own | descendants

    children = {child for node in tree.values() for child in node["children_ids"]}
    for root in tree.keys() - children:
        dfs(root)


def preprocess_tree(input_path, paper_library_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f:
        tree = json.load(f)
    tree = {
        key: {
            "name": node["name"],
            "level": node["level"],
            "children_ids": node.get("children_ids", []),
            "all_paper_pmid": node.get("all_paper_pmid", []),
        }
        for key, node in tree.items()
    }
    with open(paper_library_path, "r", encoding="utf-8") as f:
        paper_library = json.load(f)
    prune_tree_pmids(tree, paper_library)
    compute_exclusive_pmids(tree)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(tree, f, indent=2, ensure_ascii=False)
    print(f"主题树预处理完成，输出到 {output_path}")


def preprocess_paper_library(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f:
        paper_library = json.load(f)
    fields = ("year", "Title", "Abstract", "TandA")
    paper_library = {
        key: {field: paper[field] for field in fields if field in paper}
        for key, paper in paper_library.items()
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(paper_library, f, indent=2, ensure_ascii=False)
    print(f"论文库预处理完成，输出到 {output_path}")
