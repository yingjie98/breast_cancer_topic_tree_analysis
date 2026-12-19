from __future__ import annotations

import argparse
from pathlib import Path

STAGES = ("description", "reliability", "validation", "formal", "subsets", "history", "model", "analysis", "tables")


def description(tree: Path, papers: Path, output: Path) -> None:
    from project_config import analysis_year_bounds
    from publication_tables import write_book
    from topic_tree_analysis import TopicTreeDataset
    from tree_structure_descriptive import build_statistics

    start, end = analysis_year_bounds("tree_structure")
    data = TopicTreeDataset(tree, papers, start, end)
    frames, _ = build_statistics(data)
    write_book(
        output / "Tree descriptive statistics.xlsx",
        {key: frames[key] for key in ("levels", "children", "paths", "bins", "annual")},
    )


def reliability(tree: Path, papers: Path, root: Path) -> None:
    import rq13_common as common
    from preprocess import preprocess_paper_library, preprocess_tree

    common.BASE = root / "02_reliability"
    common.OUT1 = common.BASE / "tables"
    prep = common.BASE / "预处理数据"
    preprocess_tree(tree, papers, prep / "主题树文件_preprocessed.json")
    preprocess_paper_library(papers, prep / "论文库文件_preprocessed.json")

    import pandas as pd
    from publication_tables import write_book
    from reliability_embedding_consistency import pair_nodes, rank_correlation
    from reliability_level_similarity import calculate as level_comparisons
    from reliability_semantic_overview import calculate as semantic_overview
    from reliability_sibling_distance import calculate as sibling_distance
    from reliability_vertical_refinement import calculate as vertical_refinement
    from semantic_embeddings import main as embed
    from semantic_statistics import main as statistics

    embed()
    statistics()
    overview, _ = semantic_overview(common)
    pairs = pair_nodes(
        *(
            pd.read_csv(common.OUT1 / f"{label}_节点内聚度.csv")
            for label in ("PubMedBERT", "TFIDF_SVD")
        )
    )
    correlations = rank_correlation(pairs)
    levels, contrasts, intervals, _ = level_comparisons(common)
    refinement, _ = vertical_refinement(common)
    sibling_means, sibling_tests, _ = sibling_distance(common)
    frames = dict(
        zip(
            ("Coverage", "Node dispersion", "Dispersion distribution", "Sibling distances"),
            overview.values(),
            strict=True,
        )
    )
    frames.update(
        {
            "Embedding consistency": pd.DataFrame([{"Spearman rho": correlations}]),
            "Levels": levels,
            "Adjacent levels": contrasts,
            "Level intervals": intervals,
            "Vertical refinement": refinement,
            "Sibling means": pd.concat(
                [frame.assign(embedding=model) for model, frame in sibling_means.items()],
                ignore_index=True,
            ),
            "Sibling tests": sibling_tests,
        }
    )
    for key, frame in frames.items():
        common.save_table(frame, common.OUT1, key)
    summary = {key: frame for key, frame in frames.items() if key != "Node dispersion"}
    write_book(root / "publication_tables" / "Reliability statistics.xlsx", summary)


def formal(tree: Path, papers: Path, root: Path) -> None:
    from project_config import TIME
    from topic_tree_analysis import (
        SEED,
        Output,
        TopicTreeDataset,
        build_pmid_hypergraph,
        formal_community_bibliometrics,
        formal_community_nesting,
        run_significance_calibrated_pmid_layer,
    )

    data = TopicTreeDataset(tree, papers, TIME.structure_start, TIME.structure_end)
    out = Output(root / "03_hypergraph")
    graph = build_pmid_hypergraph(data)
    run_significance_calibrated_pmid_layer(data, out, graph, SEED)
    formal_community_bibliometrics(data, out)
    formal_community_nesting(data, out)


def subsets(tree: Path, papers: Path, root: Path) -> None:
    from project_config import TIME
    from topic_tree_analysis import (
        SEED,
        Output,
        TopicTreeDataset,
        compute_if_weighted_structure_time_trends,
        compute_jcr_weighted_structure_time_trends,
        run_quality_weighted_exploration,
    )

    data = TopicTreeDataset(tree, papers, TIME.structure_start, TIME.structure_end)
    out = Output(root / "03_hypergraph")
    run_quality_weighted_exploration(data, out, SEED)
    compute_jcr_weighted_structure_time_trends(out, data)
    compute_if_weighted_structure_time_trends(out, data)


def history(tree: Path, papers: Path, root: Path) -> None:
    """Rebuild historical S snapshots and cross-source structure identities."""
    from pmid_hypergraph_pipeline import run_historical_structures

    run_historical_structures(tree, papers, root / "06_structure_identity")


def model(tree: Path, papers: Path, root: Path) -> None:
    """Train the all-year main/holdout P2 and the three historical-width cutoff models."""
    import hashlib
    import json
    import shutil
    import subprocess
    import sys

    import numpy as np
    import torch

    package = Path(__file__).resolve().parent
    trainer = package / "p2_model" / "training" / "train_p2.py"
    target = root / "06_final_figure6" / "model"
    target.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    chain_cap = json.loads(
        (package / "p2_model" / "training" / "chain_cap.json").read_text(encoding="utf-8")
    )["threshold"]
    jobs = (
        ("full", None, "P2_full_all.npz", 258768,
         "all-year 1881-2027; all clean multi-chain papers; automatic chain cap (current 4)"),
        ("holdout", None, "P2_full_all_holdout.npz", 256768,
         "same all-year cap recipe with fixed 2,000-paper holdout excluded"),
        ("hist", 2010, "P2_cutoff_2010.npz", 82090,
         "historical-width cutoff; same fixed all-year chain cap"),
        ("hist", 2015, "P2_cutoff_2015.npz", 121044,
         "historical-width cutoff; same fixed all-year chain cap"),
        ("hist", 2020, "P2_cutoff_2020.npz", 172692,
         "historical-width cutoff; same fixed all-year chain cap"),
    )
    for mode, cutoff, name, n_papers, recipe in jobs:
        cmd = [sys.executable, "-B", str(trainer), "--mode", mode]
        if cutoff is not None:
            cmd += ["--cutoff", str(cutoff)]
        cmd += ["--output", str(target / name), "--device", device, "--loaders", "4"]
        subprocess.run(cmd, cwd=str(trainer.parent), check=True)
    manifest = {}
    for mode, cutoff, name, n_papers, recipe in jobs:
        with np.load(target / name) as model_file:
            coef = np.asarray(model_file["coef"])
            manifest[name[:-4]] = {
                "cutoff": cutoff,
                "train_papers": n_papers,
                "recipe": recipe,
                "coef_shape": list(coef.shape),
                "coef_sha256": hashlib.sha256(coef.tobytes()).hexdigest(),
                "saved_names": [str(value) for value in model_file["names"]],
                "chain_cap": int(chain_cap),
            }
    (target / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copy2(package / "p2_model" / "training" / "chain_cap.json",
                 target / "chain_cap.json")
    print(f"[model] P2 models written to {target}")


def analysis(tree: Path, papers: Path, root: Path) -> None:
    """Recompute the current P2 holdout/cutoff analysis and export its workbook."""
    import shutil
    import subprocess
    import sys

    package = Path(__file__).resolve().parent
    fig_dir = root / "06_final_figure6"
    data_dir = fig_dir / "data"
    fig_dir.mkdir(parents=True, exist_ok=True)
    # Seed immutable reference data and the current frozen tables, then run
    # the same holdout/cutoff analysis logic used by the formal project.
    shutil.copytree(package / "p2_model" / "analysis" / "data", data_dir,
                    dirs_exist_ok=True)
    script_dir = package / "p2_model" / "analysis"
    subprocess.run(
        [sys.executable, "-B", str(script_dir / "main_holdout_eval.py"),
         "--data", str(data_dir), "--tree", str(tree)],
        check=True, cwd=str(package),
    )
    subprocess.run(
        [sys.executable, "-B", str(script_dir / "recompute_cutoff_eval.py"),
         "--data", str(data_dir)],
        check=True, cwd=str(package),
    )
    from p2_model.analysis.workbook import export

    export(root, data_dir=data_dir)


def tables(tree: Path, papers: Path, root: Path) -> None:
    from project_config import TIME
    from publication_tables import supplement_frames, write_book
    from topic_tree_analysis import TopicTreeDataset

    data = TopicTreeDataset(tree, papers, TIME.observation_start, TIME.observation_end)
    frames = supplement_frames(root, tree, papers, data)
    path = root / "publication_tables" / "Supplementary Tables.xlsx"
    write_book(path, frames)
    print(path)


def run(stage: str, args: argparse.Namespace) -> None:
    tree, papers, output = args.tree, args.papers, args.output
    if stage == "description":
        description(tree, papers, output / "publication_tables")
    elif stage == "reliability":
        reliability(tree, papers, output)
    elif stage == "validation":
        from content_validation import run as content_validation

        content_validation(tree, papers, output / "content_validation", allow_api=args.score_model)
    elif stage == "formal":
        formal(tree, papers, output)
    elif stage == "subsets":
        subsets(tree, papers, output)
    elif stage == "history":
        history(tree, papers, output)
    elif stage == "model":
        model(tree, papers, output)
    elif stage == "analysis":
        analysis(tree, papers, output)
    elif stage == "tables":
        tables(tree, papers, output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Breast cancer topic-tree analysis and publication table export."
    )
    parser.add_argument(
        "--tree", type=Path, required=True, help="Topic-tree JSON keyed by node ID."
    )
    parser.add_argument(
        "--papers", type=Path, required=True, help="Publication library JSON keyed by PMID."
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Analysis output directory outside this source package.",
    )
    parser.add_argument(
        "--model-dir", type=Path, help="Local PubMedBERT snapshot for the reliability stage."
    )
    parser.add_argument(
        "--config", type=Path, help="Optional JSON with time and analysis_scopes overrides."
    )
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument(
        "--score-model",
        action="store_true",
        help="Allow the validation stage to use OPENAI_API_KEY.",
    )
    args = parser.parse_args()
    stages = STAGES if args.stage == "all" else (args.stage,)
    args.tree, args.papers, args.output = (
        path.resolve() for path in (args.tree, args.papers, args.output)
    )
    package = Path(__file__).resolve().parent
    if args.output == package or package in args.output.parents:
        parser.error("--output must be outside the source package")
    if not args.tree.is_file() or not args.papers.is_file():
        parser.error("Both input JSON files must exist")
    if "reliability" in stages and (args.model_dir is None or not args.model_dir.is_dir()):
        parser.error("Reliability requires an existing --model-dir")
    from project_config import configure

    configure(args.config, args.model_dir)
    for stage in stages:
        print(f"[{stage}]", flush=True)
        run(stage, args)


if __name__ == "__main__":
    main()
