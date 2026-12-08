"""Surgery-level inputs shared by training and evaluation."""
import json
from pathlib import Path

import pandas as pd


CONFIG = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())


def model_columns(figure2=False):
    stats = CONFIG["summary_statistics"]
    baseline = (CONFIG["demographics"] + ["lab_last_" + lab for lab in CONFIG["labs"]]
                + [f"ward_vital_{item}_{stat}" for item in CONFIG["ward_signals"] for stat in stats])
    physiology = [f"op_vital_{item}_{stat}_middle" for item in CONFIG["signals"]
                  for stat in stats + CONFIG["signal_statistics"]]
    if figure2:
        return {"baseline": baseline, "physiology_only": physiology,
                "baseline_physiology": baseline + physiology}
    return {
        "baseline": baseline,
        "baseline_duration": baseline + ["or_duration"],
        "baseline_physiology": baseline + physiology,
        "integrated": baseline + physiology + ["or_duration"],
    }


def table_columns():
    labels = ["label_" + outcome + suffix for outcome in CONFIG["outcomes"] for suffix in ("", "_cohort")]
    return ["op_id", "subject_id"] + model_columns()["integrated"] + labels


def read_operations(path):
    frame = pd.read_csv(path, usecols=table_columns(), dtype={"op_id": str, "subject_id": str},
                        low_memory=False)
    if frame.op_id.duplicated().any() or frame[["op_id", "subject_id"]].isna().any().any():
        raise ValueError("Each operation needs a unique op_id and a subject_id.")
    return frame


def eligible(frame, outcome):
    return frame.loc[frame["label_" + outcome + "_cohort"]].reset_index(drop=True)
