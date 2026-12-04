from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Calendar:
    observation_start: int = 2001
    observation_end: int = 2025
    cohort_start: int = 2007
    history_start: int = 2007
    snapshot_ends: tuple[int, ...] = (2010, 2015, 2020, 2025)
    history_disjoint: bool = False
    forecast_start: int = 2026
    forecast_end: int = 2030
    training_cutoffs: tuple[int, ...] = (2010, 2015, 2020)
    emerging_years: int = 3
    recent_years: int = 5
    structure_start: int | None = None
    structure_end: int | None = None

    @property
    def forecast_years(self):
        return self.forecast_end - self.forecast_start + 1

    @property
    def recent_start(self):
        return self.observation_end - self.recent_years + 1

    @property
    def forecast_slot(self):
        return f"{self.forecast_start % 100:02d}-{self.forecast_end % 100:02d}预测"

    @property
    def history_period_starts(self):
        starts = (self.history_start, *(y + 1 for y in self.snapshot_ends[:-1]))
        return dict(zip(self.snapshot_ends, starts))

    def snapshot_start(self, end: int) -> int:
        return self.history_period_starts[end] if self.history_disjoint else self.history_start

    @property
    def history_slots(self):
        return {
            end: f"{start % 100:02d}-{end % 100:02d}区间"
            for (end, start) in self.history_period_starts.items()
        }

    @property
    def snapshot_labels(self):
        return {end: f"{self.snapshot_start(end)}–{end}" for end in self.snapshot_ends}

    @property
    def primary_label(self):
        return f"primary_{self.forecast_years}y"

    @property
    def emerging_label(self):
        return f"emerging_{self.emerging_years}y"

    def validate(self):
        if (
            self.structure_start is not None
            and self.structure_end is not None
            and (self.structure_start > self.structure_end)
        ):
            raise ValueError("structure_start must not exceed structure_end")
        if not self.observation_start <= self.cohort_start <= self.observation_end:
            raise ValueError("observation_start <= cohort_start <= observation_end is required")
        if not self.observation_start <= self.history_start <= self.observation_end:
            raise ValueError("history_start must lie in the observed period")
        if (
            self.forecast_start != self.observation_end + 1
            or self.forecast_end < self.forecast_start
        ):
            raise ValueError(
                "Forecast must start immediately after the last complete observed year"
            )
        if not self.snapshot_ends or tuple(sorted(set(self.snapshot_ends))) != self.snapshot_ends:
            raise ValueError("snapshot_ends must be nonempty, unique, and increasing")
        if (
            self.snapshot_ends[0] < self.history_start
            or self.snapshot_ends[-1] != self.observation_end
        ):
            raise ValueError(
                "Snapshots must cover history_start through observation_end; the final snapshot equals observation_end"
            )
        if (
            not self.training_cutoffs
            or tuple(sorted(set(self.training_cutoffs))) != self.training_cutoffs
        ):
            raise ValueError("training_cutoffs must be nonempty, unique, and increasing")
        if (
            min(self.emerging_years, self.recent_years) < 1
            or self.emerging_years > self.forecast_years
        ):
            raise ValueError(
                "Positive emerging/recent windows are required; emerging_years <= forecast_years"
            )
        if self.recent_start < self.observation_start:
            raise ValueError("The recent comparison window extends before observation_start")
        for cutoff in self.training_cutoffs:
            if (
                cutoff < self.observation_start
                or cutoff + max(self.forecast_years, self.emerging_years) > self.observation_end
            ):
                raise ValueError(
                    f"Training fold {cutoff} has observations or future labels outside the observed period"
                )

    def key(self, template: str) -> str:
        replacements = {
            "2001_2025": f"{self.observation_start}_{self.observation_end}",
            "2007_2025": f"{self.history_start}_{self.observation_end}",
            "2021_2025": f"{self.recent_start}_{self.observation_end}",
            "2026_2030": f"{self.forecast_start}_{self.forecast_end}",
            "current_2025": f"current_{self.observation_end}",
            "reaches_2025": f"reaches_{self.observation_end}",
            "to_2025": f"to_{self.observation_end}",
            "before_2025_cutoff": f"before_{self.observation_end}_cutoff",
            "26-30预测": self.forecast_slot,
        }
        return re.sub(
            "|".join((re.escape(key) for key in sorted(replacements, key=len, reverse=True))),
            lambda match: replacements[match[0]],
            template,
        )

    def text(self, template: str) -> str:
        replacements = {
            "2001": str(self.observation_start),
            "2007": str(self.history_start),
            "2010": str(self.snapshot_ends[0]),
            "2015": str(self.snapshot_ends[min(1, len(self.snapshot_ends) - 1)]),
            "2020": str(self.snapshot_ends[min(2, len(self.snapshot_ends) - 1)]),
            "2021": str(self.recent_start),
            "2025": str(self.observation_end),
            "2026": str(self.forecast_start),
            "2030": str(self.forecast_end),
        }
        value = re.sub(
            "(?<!\\d)(?:2001|2007|2010|2015|2020|2021|2025|2026|2030)(?!\\d)",
            lambda m: replacements[m[0]],
            template,
        )
        return (
            value.replace("26-30预测", self.forecast_slot)
            .replace("未来五年", f"未来{self.forecast_years}年")
            .replace("最近五个完整观测年", f"最近{self.recent_years}个完整观测年")
            .replace("这十个年度点", f"这{self.recent_years + self.forecast_years}个年度点")
            .replace("3 年窗口", f"{self.emerging_years} 年窗口")
            .replace("3 年新兴信号", f"{self.emerging_years} 年新兴信号")
            .replace("3 年窗口", f"{self.emerging_years} 年窗口")
        )


def calendar_from(profile: dict) -> Calendar:
    values = dict(profile.get("time", {}))
    if "history_disjoint" in values and type(values["history_disjoint"]) is not bool:
        raise ValueError("history_disjoint must be a boolean")
    for key in ("snapshot_ends", "training_cutoffs"):
        if key in values:
            values[key] = tuple(values[key])
    if any(
        (
            type(v) is not int and (not (k in ("structure_start", "structure_end") and v is None))
            for (k, v) in values.items()
            if k not in ("snapshot_ends", "training_cutoffs", "history_disjoint")
        )
    ):
        raise ValueError("Calendar values must be integer years/window lengths")
    if any(
        (
            type(v) is not int
            for key in ("snapshot_ends", "training_cutoffs")
            for v in values.get(key, ())
        )
    ):
        raise ValueError("Snapshot/training cutoffs must be integer years")
    return Calendar(**values)


def _validate_analysis_scopes(profile: dict) -> None:
    scopes = profile.get("analysis_scopes", {})
    if not isinstance(scopes, dict):
        raise ValueError("analysis_scopes must be an object")
    if scopes.keys() - {"tree_structure", "reliability"}:
        raise ValueError("Analysis scopes only configure tree_structure and reliability")
    if any((value not in ("all_papers", "complete_years") for value in scopes.values())):
        raise ValueError("Analysis scope must be all_papers or complete_years")


PROFILE = {
    "infomap_module_depth": 2,
    "analysis_scopes": {"tree_structure": "all_papers", "reliability": "all_papers"},
    "time": {"history_start": 2006, "history_disjoint": True, "structure_end": 2025},
}
TIME = calendar_from(PROFILE)


def configure(path: Path | None, model_dir: Path | None) -> None:
    global TIME
    if path is not None:
        supplied = json.loads(path.read_text(encoding="utf-8"))
        unknown = supplied.keys() - {"time", "analysis_scopes"}
        if unknown:
            raise ValueError(f"Unknown settings: {sorted(unknown)}")
        for key, value in supplied.items():
            PROFILE[key] = {**PROFILE[key], **value}
    if model_dir is not None:
        PROFILE["model_dir"] = str(model_dir.resolve())
    _validate_analysis_scopes(PROFILE)
    TIME = calendar_from(PROFILE)
    TIME.validate()


def analysis_scope(part: str, profile: dict | None = None) -> str:
    return (PROFILE if profile is None else profile)["analysis_scopes"][part]


def analysis_year_bounds(part: str, profile: dict | None = None) -> tuple[int | None, int | None]:
    if analysis_scope(part, profile) == "all_papers":
        return None, None
    calendar = TIME if profile is None else calendar_from(profile)
    return calendar.cohort_start, calendar.observation_end
