from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from project_config import TIME

PIPELINE = Path(__file__).resolve().parent

OBSERVATION_END = TIME.observation_end

FORECAST_START = TIME.forecast_start

FORECAST_END = TIME.forecast_end

FROZEN_RECURRENCE_MIN = 0.25

FORECAST_TREND_OBSERVED_START = TIME.recent_start

FORECAST_TREND_OBSERVED_END = TIME.observation_end

FORECAST_TREND_FORECAST_START = TIME.forecast_start

FORECAST_TREND_FORECAST_END = TIME.forecast_end

FORECAST_TREND_GROWTH_OR = 1.25

FORECAST_TREND_DECLINE_OR = 0.8


@dataclass(frozen=True)
class Paths:
    output: Path
    tree: Path
    papers: Path

    @property
    def tables(self) -> Path:
        return self.output / "tables"

    @property
    def prediction_tables(self) -> Path:
        return self.output / "tables"

    @property
    def frozen_summary(self) -> Path:
        return self.prediction_tables / "08_未来概率网络模拟_重复率25%结构块_筛选后正式结果.csv"

    @property
    def frozen_node_rows(self) -> Path:
        return self.prediction_tables / "08_未来概率网络模拟_结构块节点.csv"

    @property
    def frozen_edge_rows(self) -> Path:
        return self.prediction_tables / "08_未来概率网络模拟_结构块弦.csv"

    @property
    def frozen_merged_edges(self) -> Path:
        return self.prediction_tables / "08_未来概率网络模拟_归并后结构块弦_筛选后正式结果.csv"

    @property
    def frozen_core_nodes(self) -> Path:
        return self.prediction_tables / "08_未来概率网络模拟_归并后结构块核心节点.csv"

    @property
    def node_exposure_forecast(self) -> Path:
        return self.prediction_tables / "07_节点年度论文量基线预测.csv.gz"

    @property
    def unified_alignment(self) -> Path:
        return self.prediction_tables / "21_所有年度与全量S_JCR_IF_未来结构块统一对齐.csv"


def _read(path: Path, **kwargs: Any) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"缺少预测结构比较所需输入文件：{path}")
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False, **kwargs)


def _normalise_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null"} else text


def _as_bool(value: Any) -> bool:
    return _normalise_text(value).lower() in {"1", "true", "yes", "y", "是"}


def _natural_key(value: Any) -> list[Any]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split("(\\d+)", _normalise_text(value))
    ]


def _numeric(frame: pd.DataFrame, column: str, fallback: float = 0.0) -> pd.Series:
    if column not in frame:
        return pd.Series(fallback, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").fillna(fallback).astype(float)


def _edge_key(relation: Any, start: Any, end: Any, level: Any) -> tuple[str, str, str, str]:
    kind = _normalise_text(relation)
    (a, b) = (_normalise_text(start), _normalise_text(end))
    if kind == "horizontal" and a > b:
        (a, b) = (b, a)
    return (kind, a, b, _normalise_text(level))


def _validate_columns(frame: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{label} 缺少必要字段：{sorted(missing)}")


def _forecast_library_exposure(data, years: np.ndarray) -> dict[int, float]:
    observed_years = np.asarray(sorted(set((int(year) for year in data.years))), dtype=int)
    observed = np.asarray(
        [(np.asarray(data.years, dtype=int) == year).sum() for year in observed_years], dtype=float
    )
    recent_n = min(3, len(observed))
    recent_mean = float(observed[-recent_n:].mean()) if recent_n else 1.0
    if len(observed) >= 4:
        coordinate = np.arange(len(observed), dtype=float)
        centered = coordinate - coordinate.mean()
        slope = float(
            (observed - observed.mean()) @ centered / max(float(np.sum(centered**2)), 1.0)
        )
    else:
        slope = 0.0
    output: dict[int, float] = {}
    lookup = {
        int(year): float(value) for (year, value) in zip(observed_years, observed, strict=True)
    }
    for year in years:
        year = int(year)
        output[year] = (
            lookup[year]
            if year in lookup
            else max(1.0, recent_mean + slope * (year - OBSERVATION_END))
        )
    return output


def _historical_active_sources(data) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    if str(PIPELINE) not in sys.path:
        sys.path.insert(0, str(PIPELINE))
    from topic_tree_analysis import build_pmid_hypergraph, levelwise_pmid_significance

    graph_data = build_pmid_hypergraph(data, include_catalogue=False)
    calibration = levelwise_pmid_significance(data, graph_data)
    index = {str(node_id): position for (position, node_id) in enumerate(graph_data.ids)}
    node_pmids = {
        str(node_id): set(np.asarray(indices, dtype=int).tolist())
        for (node_id, indices) in data.node_papers.items()
    }
    active_sources = {
        str(node_id): set(calibration["active_sources"][index[str(node_id)]])
        for node_id in graph_data.ids
    }
    return (node_pmids, active_sources)


def forecast_module_time_trajectory(
    data, future_edges: pd.DataFrame, future_sets: dict[str, set[str]], forecast: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required_edges = {"future_module_id", "node_1_id", "node_2_id", "conditional_edge_evidence"}
    _validate_columns(future_edges, required_edges, "预测模块归并边")
    forecast_columns = [
        "node_id",
        "forecast_year",
        "predicted_node_pmid_count_baseline",
        "recent_3_year_mean_pmid",
    ]
    _validate_columns(forecast, set(forecast_columns), "节点年度论文量基线预测")
    forecast_ids = (
        forecast.node_id
        if pd.api.types.is_string_dtype(forecast.node_id)
        else forecast.node_id.astype(str)
    )
    selected_nodes = set().union(*future_sets.values())
    selected_rows = forecast_ids.str.strip().isin(selected_nodes)
    forecast = forecast.loc[selected_rows, forecast_columns].copy()
    forecast["node_id"] = forecast.node_id.map(_normalise_text)
    forecast["forecast_year"] = pd.to_numeric(forecast.forecast_year, errors="raise").astype(int)
    forecast["predicted_node_pmid_count_baseline"] = _numeric(
        forecast, "predicted_node_pmid_count_baseline"
    )
    forecast["recent_3_year_mean_pmid"] = _numeric(forecast, "recent_3_year_mean_pmid")
    forecast = forecast.loc[forecast.forecast_year.between(FORECAST_START, FORECAST_END)].copy()
    forecast_lookup = forecast.set_index(["node_id", "forecast_year"])[
        ["predicted_node_pmid_count_baseline", "recent_3_year_mean_pmid"]
    ].to_dict("index")
    annual_years = np.arange(TIME.history_start, FORECAST_END + 1, dtype=int)
    library_exposure = _forecast_library_exposure(data, annual_years)
    (paper_indices, active_sources) = _historical_active_sources(data)
    year_by_index = np.asarray(data.years, dtype=int)
    evidence_cache: dict[tuple[str, str, str], set[int]] = {}

    def _edge_evidence_indices(relation: str, left: str, right: str) -> set[int]:
        if relation == "horizontal":
            (first, second) = sorted((left, right))
            cache_key = (relation, first, second)
            if cache_key not in evidence_cache:
                if int(data.tree[first]["level"]) != int(data.tree[second]["level"]):
                    raise ValueError(f"预测横向弦跨层：{first}、{second}")
                evidence_cache[cache_key] = paper_indices.get(first, set()) & paper_indices.get(
                    second, set()
                )
            return evidence_cache[cache_key]
        if relation != "vertical_direct_parent_child":
            raise ValueError(f"未知预测弦类型：{relation}")
        if data.parent.get(right) == left:
            (parent, child) = (left, right)
        elif data.parent.get(left) == right:
            (parent, child) = (right, left)
        else:
            raise ValueError(f"预测纵向弦不是主题树直接父子边：{left}、{right}")
        cache_key = (relation, parent, child)
        if cache_key not in evidence_cache:
            evidence_cache[cache_key] = (
                active_sources.get(parent, set())
                & active_sources.get(child, set())
                & paper_indices.get(parent, set())
            )
        return evidence_cache[cache_key]

    annual_rows: list[dict[str, Any]] = []
    edges_by_module = future_edges.groupby("future_module_id", sort=False).indices
    for module, module_nodes in future_sets.items():
        edge_part = future_edges.iloc[edges_by_module.get(module, [])]
        evidence_indices: set[int] = set()
        node_weights = {str(node): 0.0 for node in module_nodes}
        for edge in edge_part.itertuples(index=False):
            (left, right) = (str(edge.node_1_id), str(edge.node_2_id))
            evidence_indices.update(_edge_evidence_indices(str(edge.relation_type), left, right))
            weight = max(float(getattr(edge, "conditional_edge_evidence", 0.0)), 0.0)
            node_weights[left] = node_weights.get(left, 0.0) + weight
            node_weights[right] = node_weights.get(right, 0.0) + weight
        observed_counts = {
            int(year): int(np.sum(year_by_index[list(evidence_indices)] == year))
            if evidence_indices
            else 0
            for year in range(TIME.history_start, OBSERVATION_END + 1)
        }
        anchor_years = list(range(TIME.recent_start, OBSERVATION_END + 1))
        anchor = float(np.mean([observed_counts[year] for year in anchor_years]))
        if not node_weights or sum(node_weights.values()) <= 0:
            node_weights = {str(node): 1.0 for node in module_nodes}
        weight_total = max(sum(node_weights.values()), 1e-12)
        projected_counts: dict[int, float] = {}
        raw_projected_counts: dict[int, float] = {}
        feasibility_bound: dict[int, bool] = {}
        for year in range(FORECAST_START, FORECAST_END + 1):
            multiplier = 0.0
            for node, weight in node_weights.items():
                values = forecast_lookup.get((str(node), int(year)))
                if values is None:
                    continue
                denominator = max(float(values["recent_3_year_mean_pmid"]), 1.0)
                multiplier += (
                    float(weight)
                    / weight_total
                    * (float(values["predicted_node_pmid_count_baseline"]) / denominator)
                )
            raw_count = max(anchor * multiplier, 0.0)
            raw_projected_counts[year] = raw_count
            projected_counts[year] = min(raw_count, library_exposure[year])
            feasibility_bound[year] = raw_count > library_exposure[year]
        for year in annual_years:
            year = int(year)
            observed = year <= OBSERVATION_END
            count = float(observed_counts[year]) if observed else float(projected_counts[year])
            annual_rows.append(
                {
                    "future_module_id": str(module),
                    "year": year,
                    "chord_evidence_paper_count": count,
                    "annual_library_paper_exposure": float(library_exposure[year]),
                    "raw_projected_chord_evidence_paper_equivalent": float(
                        raw_projected_counts[year]
                    )
                    if not observed
                    else np.nan,
                    "projected_feasibility_bound_applied": bool(feasibility_bound.get(year, False)),
                    "data_status": "observed_chord_evidence_pmid"
                    if observed
                    else "projected_chord_evidence_paper_equivalent",
                    "forecast_construction": "observed, PMID-deduplicated horizontal or active-source-restricted vertical chord support"
                    if observed
                    else TIME.text(
                        "2021–2025 observed chord-evidence anchor × prediction-edge-weighted frozen node-exposure multiplier"
                    ),
                }
            )
    annual = pd.DataFrame(annual_rows)
    if annual.future_module_id.nunique() != len(future_sets):
        raise AssertionError("预测模块年度弦证据轨迹未覆盖全部冻结模块。")
    return (annual, _forecast_window_summary(annual))


def _forecast_window_summary(annual: pd.DataFrame) -> pd.DataFrame:
    required = {
        "future_module_id",
        "year",
        "chord_evidence_paper_count",
        "annual_library_paper_exposure",
        "raw_projected_chord_evidence_paper_equivalent",
        "projected_feasibility_bound_applied",
    }
    _validate_columns(annual, required, "预测模块年度弦证据论文趋势")
    if str(PIPELINE) not in sys.path:
        sys.path.insert(0, str(PIPELINE))
    from topic_tree_analysis import fit_annual_binomial_trend

    rows: list[dict[str, Any]] = []
    required_years = set(range(FORECAST_TREND_OBSERVED_START, FORECAST_TREND_FORECAST_END + 1))
    for module_id, part in annual.groupby("future_module_id", sort=False):
        part = part.copy()
        part["year"] = pd.to_numeric(part.year, errors="raise").astype(int)
        part["chord_evidence_paper_count"] = _numeric(part, "chord_evidence_paper_count")
        part["annual_library_paper_exposure"] = _numeric(part, "annual_library_paper_exposure")
        window = part.loc[
            part.year.between(FORECAST_TREND_OBSERVED_START, FORECAST_TREND_FORECAST_END)
        ].sort_values("year")
        if set(window.year) != required_years:
            raise ValueError(f"{module_id}{TIME.text(' 缺少图34所需的2021–2030年度轨迹。')}")
        observed = window.loc[
            window.year.between(FORECAST_TREND_OBSERVED_START, FORECAST_TREND_OBSERVED_END)
        ]
        forecast = window.loc[
            window.year.between(FORECAST_TREND_FORECAST_START, FORECAST_TREND_FORECAST_END)
        ]
        observed_count = float(observed.chord_evidence_paper_count.sum())
        forecast_count = float(forecast.chord_evidence_paper_count.sum())
        observed_total = float(observed.annual_library_paper_exposure.sum())
        forecast_total = float(forecast.annual_library_paper_exposure.sum())
        observed_share = observed_count / observed_total if observed_total > 0 else np.nan
        forecast_share = forecast_count / forecast_total if forecast_total > 0 else np.nan
        share_ratio = forecast_share / observed_share if observed_share > 0 else np.nan
        paper_ratio = forecast_count / observed_count if observed_count > 0 else np.nan
        counts = window.chord_evidence_paper_count.to_numpy(float)
        totals = window.annual_library_paper_exposure.to_numpy(float)
        boundary_mask = (counts <= 0.0) | (counts >= totals)
        adjusted_counts = np.minimum(np.maximum(counts, 0.5), np.maximum(totals - 0.5, 0.5))
        trend = fit_annual_binomial_trend(window.year.to_numpy(float), adjusted_counts, totals)
        annual_or = float(trend.get("trend_odds_ratio_per_year", np.nan))
        five_year_or = (
            float(np.power(annual_or, 5)) if np.isfinite(annual_or) and annual_or > 0 else np.nan
        )
        if not np.isfinite(five_year_or) or five_year_or <= 0:
            change_class = "无法估计"
            estimate_status = "annual_binomial_logistic_not_estimable"
        elif five_year_or >= FORECAST_TREND_GROWTH_OR:
            change_class = "预测增长"
            estimate_status = (
                "annual_binomial_logistic_boundary_corrected"
                if boundary_mask.any()
                else "annual_binomial_logistic"
            )
        elif five_year_or <= FORECAST_TREND_DECLINE_OR:
            change_class = "预测消退"
            estimate_status = (
                "annual_binomial_logistic_boundary_corrected"
                if boundary_mask.any()
                else "annual_binomial_logistic"
            )
        else:
            change_class = "预测稳定"
            estimate_status = (
                "annual_binomial_logistic_boundary_corrected"
                if boundary_mask.any()
                else "annual_binomial_logistic"
            )
        rows.append(
            {
                "future_module_id": str(module_id),
                TIME.key("observed_chord_evidence_paper_count_2021_2025"): observed_count,
                TIME.key(
                    "projected_chord_evidence_paper_equivalent_count_2026_2030"
                ): forecast_count,
                TIME.key("observed_library_paper_count_2021_2025"): observed_total,
                TIME.key("projected_library_paper_exposure_2026_2030"): forecast_total,
                TIME.key("observed_chord_evidence_share_2021_2025"): observed_share,
                TIME.key("projected_chord_evidence_share_2026_2030"): forecast_share,
                TIME.key("forecast_window_paper_ratio_2026_2030_vs_2021_2025"): paper_ratio,
                TIME.key("forecast_window_paper_percent_change_2026_2030_vs_2021_2025"): (
                    paper_ratio - 1.0
                )
                * 100.0
                if np.isfinite(paper_ratio)
                else np.nan,
                TIME.key("forecast_window_share_ratio_2026_2030_vs_2021_2025"): share_ratio,
                "forecast_window_OR_per_5_years": five_year_or,
                "forecast_window_OR_per_5_years_definition": TIME.text(
                    "exp(5 * beta) from annual binomial-logistic share trend over 2021–2030; 2021–2025 observed chord evidence and 2026–2030 frozen predicted paper equivalents"
                ),
                "forecast_window_time_classification": change_class,
                "forecast_window_time_classification_rule": f"predicted increase OR≥{FORECAST_TREND_GROWTH_OR:g}; projected stable {FORECAST_TREND_DECLINE_OR:g}<OR<{FORECAST_TREND_GROWTH_OR:g}; predicted decline OR≤{FORECAST_TREND_DECLINE_OR:g}",
                "forecast_window_estimate_status": estimate_status,
                "forecast_window_boundary_corrected_year_count": int(boundary_mask.sum()),
                "forecast_window_prediction_bound_year_count": int(
                    forecast.projected_feasibility_bound_applied.map(_as_bool).sum()
                ),
                "forecast_window_is_point_forecast_description": TIME.text(
                    "2026–2030 values are frozen prediction-derived chord-evidence paper equivalents; the class is descriptive and is not a future hypothesis test"
                ),
            }
        )
    summary = pd.DataFrame(rows)
    if summary.future_module_id.duplicated().any():
        raise AssertionError("图34预测窗口摘要不能含重复模块。")
    return summary


def _canonical_u_id(value: Any) -> str:
    value = _normalise_text(value)
    if not value:
        return ""
    return value


def _module_simulation_statistics(
    raw_nodes: pd.DataFrame, raw_edges: pd.DataFrame, frozen_ids: set[str]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, set[str]]]:
    _validate_columns(
        raw_nodes,
        {"simulation_id", "future_module_id", "node_id", "internal_evidence_score"},
        "预测模块节点明细",
    )
    _validate_columns(
        raw_edges,
        {
            "simulation_id",
            "future_module_id",
            "relation_type",
            "node_1_id",
            "node_2_id",
            "level",
            "evidence_z",
        },
        "预测模块弦明细",
    )
    nodes = raw_nodes.loc[raw_nodes.future_module_id.astype(str).isin(frozen_ids)].copy()
    edges = raw_edges.loc[raw_edges.future_module_id.astype(str).isin(frozen_ids)].copy()
    nodes["future_module_id"] = nodes.future_module_id.astype(str)
    edges["future_module_id"] = edges.future_module_id.astype(str)
    nodes["node_id"] = nodes.node_id.map(_normalise_text)
    edges["edge_key"] = [
        _edge_key(kind, left, right, level)
        for (kind, left, right, level) in zip(
            edges.relation_type, edges.node_1_id, edges.node_2_id, edges.level
        )
    ]
    module_simulations = {
        module: set(part.simulation_id.astype(int))
        for (module, part) in nodes.groupby("future_module_id", sort=False)
    }
    if set(module_simulations) != frozen_ids:
        missing = sorted(frozen_ids - set(module_simulations), key=_natural_key)
        raise ValueError(f"冻结预测模块缺少模拟节点明细：{missing[:8]}")
    node_rows: list[dict[str, Any]] = []
    for (module, node), part in nodes.groupby(["future_module_id", "node_id"], sort=False):
        denominator = len(module_simulations[str(module)])
        support = int(part.simulation_id.nunique())
        node_rows.append(
            {
                "future_module_id": str(module),
                "node_id": str(node),
                "node_name": _normalise_text(part.node_name.iloc[0]),
                "level": int(pd.to_numeric(part.level, errors="coerce").dropna().iloc[0]),
                "module_simulation_count": denominator,
                "node_simulation_count": support,
                "node_conditional_recurrence": support / max(denominator, 1),
                "mean_internal_evidence_score": float(
                    _numeric(part, "internal_evidence_score").mean()
                ),
                "mean_internal_horizontal_degree": float(
                    _numeric(part, "internal_horizontal_degree").mean()
                ),
                "mean_internal_vertical_degree": float(
                    _numeric(part, "internal_vertical_degree").mean()
                ),
            }
        )
    edge_rows: list[dict[str, Any]] = []
    for (module, key), part in edges.groupby(["future_module_id", "edge_key"], sort=False):
        denominator = len(module_simulations[str(module)])
        support = int(part.simulation_id.nunique())
        (relation, left, right, level) = key
        mean_z = float(_numeric(part, "evidence_z").mean())
        recurrence = support / max(denominator, 1)
        edge_rows.append(
            {
                "future_module_id": str(module),
                "relation_type": relation,
                "node_1_id": left,
                "node_2_id": right,
                "level": level,
                "module_simulation_count": denominator,
                "edge_simulation_count": support,
                "edge_conditional_recurrence": recurrence,
                "mean_predicted_evidence_z": mean_z,
                "conditional_edge_evidence": mean_z * recurrence,
            }
        )
    return (pd.DataFrame(node_rows), pd.DataFrame(edge_rows), module_simulations)


def _frozen_summary(paths: Paths) -> pd.DataFrame:
    summary = _read(paths.frozen_summary)
    _validate_columns(
        summary,
        {
            "future_module_id",
            "simulation_recurrence_rate",
            "passes_merged_structure_screen",
            "all_predicted_node_count",
            "all_predicted_edge_count",
        },
        "冻结预测模块总表",
    )
    work = summary.copy()
    work["future_module_id"] = work.future_module_id.map(_normalise_text)
    if work.future_module_id.duplicated().any():
        raise ValueError("冻结预测模块总表中的 future_module_id 必须唯一。")
    eligible = work.passes_merged_structure_screen.map(_as_bool) & (
        _numeric(work, "simulation_recurrence_rate") >= FROZEN_RECURRENCE_MIN - 1e-12
    )
    work = work.loc[eligible].copy()
    if work.empty:
        raise ValueError("No frozen prediction modules passed the existing scientific thresholds")
    return work.sort_values(
        "future_module_id", key=lambda s: s.map(_natural_key), kind="stable"
    ).reset_index(drop=True)


def _unified_identities(paths: Paths, frozen_ids: set[str]) -> pd.DataFrame:
    alignment = _read(paths.unified_alignment).copy()
    required = {"整合结构块编号", "正式s结构块编号", TIME.key("26-30预测结构编号")}
    _validate_columns(alignment, required, "统一U身份对齐表")
    for column in required:
        alignment[column] = alignment[column].map(_canonical_u_id)
    work = alignment.loc[
        alignment["正式s结构块编号"].ne("") | alignment[TIME.key("26-30预测结构编号")].ne("")
    ].copy()
    work = work.rename(
        columns={
            "整合结构块编号": "unified_id",
            "正式s结构块编号": "formal_s_id",
            TIME.key("26-30预测结构编号"): "future_module_id",
        }
    )
    work = work.loc[work.future_module_id.eq("") | work.future_module_id.isin(frozen_ids)].copy()
    if work.unified_id.duplicated().any():
        raise ValueError("统一U身份对齐表的 U 标识必须唯一。")
    if work.loc[work.formal_s_id.ne(""), "formal_s_id"].duplicated().any():
        raise ValueError("正式S在统一U身份表中不能出现多个归属。")
    if work.loc[work.future_module_id.ne(""), "future_module_id"].duplicated().any():
        raise ValueError("冻结预测模块在统一U身份表中不能出现多个归属。")
    found_forecast = set(work.future_module_id) - {""}
    if found_forecast != frozen_ids:
        missing = sorted(frozen_ids - found_forecast, key=_natural_key)
        extra = sorted(found_forecast - frozen_ids, key=_natural_key)
        raise ValueError(f"U身份表与冻结预测模块不一致；缺少={missing[:8]}，多余={extra[:8]}。")
    work["comparison_status"] = np.select(
        [work.formal_s_id.ne("") & work.future_module_id.ne(""), work.formal_s_id.ne("")],
        ["prediction-matched", "reference-only"],
        default="prediction-only",
    )
    return work.sort_values(
        "unified_id", key=lambda s: s.map(_natural_key), kind="stable"
    ).reset_index(drop=True)
