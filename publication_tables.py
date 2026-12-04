from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from historical_structure_evolution import (
    build_u_lineages,
    pmids_for_nodes,
    structure_uid,
)
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter
from prediction_structure_comparison import (
    Paths,
    _frozen_summary,
    _module_simulation_statistics,
    _unified_identities,
    forecast_module_time_trajectory,
)
from project_config import TIME
from topic_tree_analysis import parse_year

TREND = {
    "增长": "Growth",
    "稳定": "Stable",
    "消退": "Decline",
    "爆发": "Burst growth",
    "爆发性消退": "Burst decline",
    "预测增长": "Projected increase",
    "预测稳定": "Projected stable",
    "预测消退": "Projected decline",
    "预测爆发增长": "Projected burst increase",
    "预测爆发性消退": "Projected burst decline",
}
TRAJECTORY = {
    "持续扩展": "Persistent",
    "持续并重组": "Persistent, reconfigured",
    "后期新近可识别": "Late-emergent",
    "间断持续结构": "Intermittently observed",
    "未延续结构": "Discontinued",
    "重组后未延续": "Reconfigured, discontinued",
}
SLOT = "正式s结构块编号"
IDENTITY = "整合结构块编号"
PAPERS = "all_node_unique_all_paper_pmid_count_recomputed"


def read_csv(root: Path, section: str, stem: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(
        root / section / "tables" / f"{stem}.csv", float_precision="round_trip", **kwargs
    )


def five_year(values: pd.Series) -> pd.Series:
    effect = pd.to_numeric(values, errors="coerce").pow(5)
    return effect.where(effect.gt(0) & np.isfinite(effect))


def indexed(frame: pd.DataFrame) -> pd.DataFrame:
    if frame["U ID"].isna().any() or frame["U ID"].duplicated().any():
        raise ValueError("Each structure must have a unique U identity in its table.")
    return frame.sort_values("U ID", key=lambda values: values.str.removeprefix("U").astype(int))


def make_formal(root: Path, compact: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    source = read_csv(root, "03_hypergraph", "19_S正式社群_时间趋势与文献计量汇总")
    source = source.loc[source.structure.eq("S")].copy()
    levels = read_csv(root, "03_hypergraph", "20_S正式社群_嵌套层级")
    if set(source.community_id) != set(levels.community_id):
        raise ValueError("Formal trend and nesting results differ in their structure coverage.")
    source = source.merge(
        levels[["community_id", "nesting_level", "direct_parent_community_id"]],
        on="community_id",
        validate="one_to_one",
    )
    identities = compact.loc[compact[SLOT].ne("")].set_index(SLOT, verify_integrity=True)
    ids = identities[IDENTITY]
    if set(ids.index) != set(source.community_id):
        raise ValueError("Formal trend and alignment results differ in their structure coverage.")
    effects = five_year(source.trend_odds_ratio_per_year)
    uid = source.community_id.map(ids)
    parent = source.direct_parent_community_id.map(ids)
    if (parent.isna() & source.direct_parent_community_id.notna()).any():
        raise ValueError("A recorded parent is absent from the alignment.")
    aligned = identities.reindex(source.community_id).reset_index(drop=True)
    jcr = aligned["JCR加权结构编号"].ne("")
    impact = aligned["IF加权结构编号"].ne("")
    body = pd.DataFrame(
        {
            "U ID": uid,
            "Formal S ID": source.community_id,
            "Nesting level": source.nesting_level,
            "Parent U ID": parent,
            "Deduplicated papers": source[PAPERS],
            "Trend": source.time_trend_classification.map(TREND),
            "Five-year OR": effects,
            "95% CI lower": five_year(source.trend_or_ci95_low).where(effects.notna()),
            "95% CI upper": five_year(source.trend_or_ci95_high).where(effects.notna()),
            "BY q for annual trend": source.q_BY_publication_trend.where(effects.notna()),
            "Journal comparison": np.select(
                [jcr & impact, jcr, impact], ["Both", "JCR only", "IF only"], default="Neither"
            ),
        }
    )
    return indexed(body), pd.Series(effects.to_numpy(), index=source.community_id)


def make_subset(
    root: Path, compact: pd.DataFrame, audit: pd.DataFrame, reference_or: pd.Series, kind: str
) -> pd.DataFrame:
    token, stem = {
        "JCR": ("JCR加权", "26_JCR加权正式结构_重算时间趋势汇总"),
        "IF": ("IF加权", "27_影响因子加权正式结构_重算时间趋势汇总"),
    }[kind]
    source = read_csv(root, "04_weighted", stem)
    slot = f"{token}结构编号"
    aligned = compact.loc[compact[slot].ne(""), [IDENTITY, SLOT, slot]].rename(
        columns={slot: "source_structure_id"}
    )
    member_ids = audit.loc[
        audit.source_type.eq(f"full_{kind}"), ["source_structure_id", "source_community_id"]
    ]
    aligned = aligned.merge(member_ids, on="source_structure_id", validate="one_to_one")
    if set(source.community_id) != set(aligned.source_community_id):
        raise ValueError(f"{kind} trend and alignment results differ in their structure coverage.")
    source = source.merge(
        aligned, left_on="community_id", right_on="source_community_id", validate="one_to_one"
    )
    effects = five_year(source.trend_odds_ratio_per_year)
    return indexed(
        pd.DataFrame(
            {
                "U ID": source[IDENTITY],
                "Subset ID": source.source_structure_id,
                "Correspondence": np.where(
                    source[SLOT].ne(""), "Shared with full corpus", "Subset only"
                ),
                "Deduplicated papers": source[PAPERS],
                "Trend": source.time_trend_classification.map(TREND),
                "Five-year OR": effects,
                "Full-corpus five-year OR": source[SLOT].map(reference_or).where(effects.notna()),
            }
        )
    )


def make_history(root: Path, compact: pd.DataFrame, full_data) -> pd.DataFrame:
    blocks = read_csv(root, "06_predict", "09_历史累积S结构块")
    members = read_csv(
        root,
        "06_predict",
        "09_历史累积S结构块节点",
        usecols=[
            "snapshot_end",
            "significance_block_id",
            "node_id",
        ],
    )
    blocks["structure_uid"] = [
        structure_uid(end, cid) for end, cid in zip(blocks.snapshot_end, blocks.community_id)
    ]
    node_sets = {
        structure_uid(end, cid): set(frame.node_id.astype(str))
        for (end, cid), frame in members.groupby(
            ["snapshot_end", "significance_block_id"], sort=False
        )
    }
    paper_year = {
        key: year
        for key, paper in full_data.papers.items()
        if (year := parse_year(paper)) is not None
    }
    if set(blocks.structure_uid) != set(node_sets):
        raise ValueError("Historical membership and snapshot inventories differ.")
    blocks["unique_pmid_count"] = [
        len(
            pmids_for_nodes(
                node_sets[row.structure_uid], full_data.tree, paper_year, row.snapshot_end
            )
        )
        for row in blocks.itertuples(index=False)
    ]
    states, _, _ = build_u_lineages(blocks, node_sets, compact)
    counts = states.pivot(index="unified_id", columns="snapshot_end", values="unique_pmid_count")
    counts = counts.reindex(columns=TIME.snapshot_ends)
    counts.columns = [f"{TIME.snapshot_labels[end]} papers" for end in counts]
    last = (
        states.sort_values("snapshot_end")
        .drop_duplicates("unified_id", keep="last")
        .set_index("unified_id")
    )
    counts["Trajectory"] = last.lineage_state.map(TRAJECTORY)
    counts["Final cumulative change"] = last.cumulative_structural_change_to_snapshot
    return indexed(counts.reset_index(names="U ID"))


def make_forecast(paths: Paths, data) -> tuple[pd.DataFrame, pd.Series]:
    summary = _frozen_summary(paths)
    ids = set(summary.future_module_id)
    nodes, edges, _ = _module_simulation_statistics(
        pd.read_csv(paths.frozen_node_rows),
        pd.read_csv(paths.frozen_edge_rows),
        ids,
    )
    sets = {
        key: set(group.node_id.astype(str))
        for key, group in nodes.groupby("future_module_id", sort=False)
    }
    if set(sets) != ids or any(
        len(sets[row.future_module_id]) != int(row.all_predicted_node_count)
        for row in summary.itertuples(index=False)
    ):
        raise ValueError("Forecast memberships do not match the selected module inventory.")
    exposure = pd.read_csv(paths.node_exposure_forecast)
    annual, trends = forecast_module_time_trajectory(data, edges, sets, exposure)
    matches = _unified_identities(paths, ids)
    matches = matches.loc[matches.future_module_id.ne("")]
    rows = (
        summary[["future_module_id", "simulation_recurrence_rate"]]
        .merge(
            trends,
            on="future_module_id",
            validate="one_to_one",
        )
        .merge(
            matches[["future_module_id", "unified_id", "comparison_status"]],
            on="future_module_id",
            validate="one_to_one",
        )
    )
    body = pd.DataFrame(
        {
            "U ID": rows.unified_id,
            "Forecast ID": rows.future_module_id,
            "Correspondence": np.where(
                rows.comparison_status.eq("prediction-matched"),
                "Matched to formal S",
                "Prediction only",
            ),
            "Simulation recurrence": rows.simulation_recurrence_rate,
            f"{TIME.recent_start}–{TIME.observation_end} observed evidence papers": rows[
                TIME.key("observed_chord_evidence_paper_count_2021_2025")
            ],
            f"{TIME.forecast_start}–{TIME.forecast_end} projected paper equivalents": rows[
                TIME.key("projected_chord_evidence_paper_equivalent_count_2026_2030")
            ],
            "Forecast five-year OR": rows.forecast_window_OR_per_5_years,
            "Trend": rows.forecast_window_time_classification.map(TREND),
        }
    )
    denominators = (
        annual[["year", "annual_library_paper_exposure"]]
        .drop_duplicates()
        .set_index("year", verify_integrity=True)
    )
    return indexed(body), denominators.annual_library_paper_exposure


def make_corpus(root: Path, forecast: pd.Series) -> pd.DataFrame:
    annual = read_csv(
        root,
        "03_hypergraph",
        "19_S正式社群_年度论文与文献计量",
        usecols=["structure", "year", "library_pmids"],
    )
    fits = read_csv(
        root,
        "03_hypergraph",
        "19_S正式社群_时间趋势与文献计量汇总",
        usecols=["time_trend_analysis_start_year", "time_trend_analysis_end_year"],
    ).drop_duplicates()
    ((fit_start, fit_end),) = fits.itertuples(index=False, name=None)
    library = (
        annual.loc[annual.structure.eq("S"), ["year", "library_pmids"]]
        .drop_duplicates()
        .set_index(
            "year",
            verify_integrity=True,
        )
        .library_pmids
    )
    quality = read_csv(root, "04_weighted", "22a_探索性质量加权_PMID权重审计")
    if (
        quality.pmid.duplicated().any()
        or quality.groupby("publication_year").size().to_dict() != library[library.gt(0)].to_dict()
    ):
        raise ValueError("Journal and full-corpus denominators differ.")
    total = int(library.sum())
    window = f"{library.index.min()}–{library.index.max()}"
    rows = [
        ("Formal S discovery", window, total, None, total),
        (
            "Formal S trend fit",
            f"{fit_start}–{fit_end}",
            total,
            None,
            int(library.loc[fit_start:fit_end].sum()),
        ),
        (
            "JCR Q1",
            window,
            total,
            int(quality.JCR_quartile.isin(["Q1", "Q2", "Q3", "Q4"]).sum()),
            int(quality.eligible_JCR_Q.sum()),
        ),
        (
            "Annual IF top 10%",
            window,
            total,
            int(np.isfinite(quality.impact_factor_raw).sum()),
            int(quality.eligible_IF_year.sum()),
        ),
    ]
    for end in TIME.snapshot_ends:
        count = int(library.loc[TIME.snapshot_start(end) : end].sum())
        rows.append(
            ("Historical structure discovery", TIME.snapshot_labels[end], count, None, count)
        )
    observed = int(forecast.loc[TIME.recent_start : TIME.observation_end].sum())
    projected = float(forecast.loc[TIME.forecast_start : TIME.forecast_end].sum())
    rows += [
        (
            "Forecast observed reference",
            f"{TIME.recent_start}–{TIME.observation_end}",
            observed,
            None,
            observed,
        ),
        (
            "Forecast projection (paper equivalents)",
            f"{TIME.forecast_start}–{TIME.forecast_end}",
            None,
            None,
            projected,
        ),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "Analysis",
            "Publication years",
            "Reference papers",
            "Usable journal metric",
            "Included papers or equivalents",
        ],
    )


def supplement_frames(root: Path, tree: Path, papers: Path, data) -> dict[str, pd.DataFrame]:
    compact = read_csv(
        root, "06_predict", "21_所有年度与全量S_JCR_IF_未来结构块统一对齐", dtype=str
    ).fillna("")
    audit = read_csv(
        root,
        "06_predict",
        "21_统一对齐明细审计",
        usecols=[
            "source_type",
            "source_structure_id",
            "source_community_id",
        ],
    )
    formal, reference_or = make_formal(root, compact)
    forecast, exposure = make_forecast(Paths(root / "06_predict", tree, papers), data)
    return {
        "S1 Formal S": formal,
        "S2A JCR Q1": make_subset(root, compact, audit, reference_or, "JCR"),
        "S2B IF top 10 percent": make_subset(root, compact, audit, reference_or, "IF"),
        "S3 History": make_history(root, compact, data),
        "S4 Forecast": forecast,
        "S5 Corpus": make_corpus(root, exposure),
    }


def write_book(path: Path, frames: dict[str, pd.DataFrame]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    book = Workbook()
    book.remove(book.active)
    for name, frame in frames.items():
        sheet = book.create_sheet(name)
        columns = list(frame.columns)
        sheet.append([str(heading) for heading in columns])
        sheet.freeze_panes = "A2"
        for cell in sheet[1]:
            cell.font = Font(bold=True)
            cell.alignment = Alignment(wrap_text=True)
        sheet.row_dimensions[1].height = 30
        for index, heading in enumerate(columns, 1):
            sheet.column_dimensions[get_column_letter(index)].width = min(
                53, max(13, len(str(heading)) + 2)
            )
        for row in frame.itertuples(index=False, name=None):
            sheet.append(
                [
                    value if pd.notna(value) and value not in (np.inf, -np.inf) else None
                    for value in row
                ]
            )
        sheet.auto_filter.ref = sheet.dimensions
        for index, heading in enumerate(columns, 1):
            if any(term in str(heading) for term in (" OR", "CI ", " q ")):
                for column in sheet.iter_cols(min_col=index, max_col=index, min_row=2):
                    for cell in column:
                        cell.number_format = "[<0.001]0.00E+00;0.000"
            if heading == "Simulation recurrence":
                for column in sheet.iter_cols(min_col=index, max_col=index, min_row=2):
                    for cell in column:
                        cell.number_format = "0.0%"
    temporary = path.with_name(f".{path.stem}.tmp.xlsx")
    book.save(temporary)
    temporary.replace(path)
