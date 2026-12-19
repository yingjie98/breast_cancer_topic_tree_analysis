"""Export the final P2 analysis tables to one Excel workbook (no plotting)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from publication_tables import write_book

DATA = Path(__file__).resolve().parent / "data"

CSV_SHEETS = {
    "Thresholds": "thresholds.csv",
    "Comparison": "comparison.csv",
    "Fields": "fields.csv",
    "Annual": "annual.csv",
    "Time": "time.csv",
    "Rank": "rank.csv",
    "Trend": "trend.csv",
    "Coverage steps": "coverage_steps.csv",
    "Reduction steps": "reduction_steps.csv",
    "Records": "records.csv",
    "Exchange inputs": "exchange_inputs.csv",
    "Exchange records": "exchange_records.csv",
}


def export(root: Path, data_dir: Path | None = None) -> Path:
    """Write the P2 analysis workbook inside the version's 06 result folder."""
    root = Path(root).resolve()
    source = Path(data_dir).resolve() if data_dir is not None else DATA
    frames = {
        name: pd.read_csv(source / filename, float_precision="round_trip")
        for name, filename in CSV_SHEETS.items()
    }
    manifest = root / "06_final_figure6" / "model" / "manifest.json"
    if manifest.is_file():
        records = json.loads(manifest.read_text(encoding="utf-8"))
        frames["Model manifest"] = pd.DataFrame(
            [
                {
                    "Model": name,
                    **{
                        key: (json.dumps(value, ensure_ascii=False)
                              if isinstance(value, (list, dict)) else value)
                        for key, value in values.items()
                    },
                }
                for name, values in records.items()
            ]
        )
    destination = root / "06_final_figure6" / "P2 model analysis.xlsx"
    write_book(destination, frames)
    print(destination)
    return destination
