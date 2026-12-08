"""Measurement windows and perioperative feature summaries."""
import numpy as np
import pandas as pd

from pipeline.data_loader import CONFIG


def bound_measurements(frame, bounds):
    for item, (low, high) in bounds.items():
        mask = frame.item_name.eq(item)
        frame.loc[mask, "value"] = frame.loc[mask, "value"].clip(low, high)
    return frame


def ward_measurements(frame):
    frame = clean_ward_vitals(frame)
    other = frame.loc[frame.item_name.ne("nibp_mbp")]
    pivot = other.pivot_table(index=["subject_id", "chart_time"], columns="item_name", values="value")
    pivot["nibp_mbp"] = (pivot.get("nibp_sbp", np.nan) + 2 * pivot.get("nibp_dbp", np.nan)) / 3
    # Preserve the ordering of derived pressures and the original readings.
    mean_bp = pivot["nibp_mbp"].dropna().rename("value").reset_index().assign(item_name="nibp_mbp")
    selected = pd.concat([mean_bp, other], ignore_index=True)
    items = ["bt", "hr", "nibp_dbp", "nibp_mbp", "nibp_sbp", "rr", "spo2"]
    return selected.loc[selected.item_name.isin(items)].drop_duplicates().reset_index(drop=True)


def before_surgery(ops, measurements, days):
    keys = ops[["subject_id", "op_id", "surgery_start_time", "prediction_time"]]
    frame = measurements.merge(keys, on="subject_id")
    time = frame.chart_time
    mask = time.gt(frame.surgery_start_time - days * 1440) & time.lt(frame.surgery_start_time)
    return frame.loc[mask & time.le(frame.prediction_time)]


def last_labs(frame):
    last = frame.sort_values(["op_id", "item_name", "chart_time"]).groupby(["op_id", "item_name"]).tail(1)
    return last.pivot(index="op_id", columns="item_name", values="value").add_prefix("lab_last_")


def entropy(values):
    values = values.dropna()
    if values.empty:
        return np.nan
    counts, _ = np.histogram(values, bins=10)
    prob = counts / counts.sum()
    return -np.sum(prob * np.log2(prob + np.finfo(float).eps))


def summarize_values(frame, intraoperative=False):
    aggregations = dict(min="min", max="max", mean="mean", median="median", std="std",
                        qtile10=lambda v: v.quantile(0.1), qtile90=lambda v: v.quantile(0.9))
    if intraoperative:
        aggregations["entropy"] = entropy
    summary = frame.groupby(["op_id", "item_name"]).value.agg(**aggregations).unstack("item_name")
    if intraoperative:
        summary.columns = [f"op_vital_{item}_{stat}_middle" for stat, item in summary.columns]
    else:
        summary.columns = [f"ward_vital_{item.removeprefix('nibp_')}_{stat}" for stat, item in summary.columns]
    return summary


def operating_room(ops, vitals):
    fields = ["op_id", "surgery_start_time", "surgery_end_time", "prediction_time",
              "opstart_time", "opend_time", "cpbon_time", "cpboff_time", "icd10_pcs"]
    frame = vitals.merge(ops[fields], on="op_id")
    time = frame.chart_time
    frame = frame.loc[time.gt(frame.surgery_start_time) & time.lt(frame.surgery_end_time)
                      & time.le(frame.prediction_time)].copy()
    on = frame.cpbon_time.clip(lower=frame.surgery_start_time)
    off = frame.cpboff_time.clip(upper=frame.surgery_end_time)
    cardiac = frame.icd10_pcs.astype(str).str.startswith("02")
    frame = apply_despike_op_vital(frame.loc[~(cardiac & frame.chart_time.between(on, off))])
    middle = frame.loc[frame.chart_time.gt(frame.opstart_time) & frame.chart_time.lt(frame.opend_time)]
    return summarize_values(middle, intraoperative=True).join(time_features(frame).set_index("op_id"), how="outer")


def clean_ward_vitals(data: pd.DataFrame) -> pd.DataFrame:
    """Mask invalid ward readings before clipping or deriving mean BP."""
    cleaned = data.copy()
    values = pd.to_numeric(cleaned["value"], errors="coerce")
    items = cleaned["item_name"]
    keys = ["op_id", "chart_time"] if "op_id" in cleaned else ["subject_id", "chart_time"]

    # Use original independent measurements for the RR=0 rule.
    companions = ["hr", "bt", "spo2", "nibp_sbp", "nibp_dbp", "art_sbp", "art_dbp"]
    counts = (
        cleaned.loc[items.isin(companions) & values.le(0)]
        .groupby(keys, dropna=False)["item_name"]
        .nunique()
    )
    count_by_row = counts.reindex(pd.MultiIndex.from_frame(cleaned[keys])).fillna(0).to_numpy()
    blood_pressure = items.isin(
        ["nibp_sbp", "nibp_dbp", "nibp_mbp", "art_sbp", "art_dbp", "art_mbp"]
    )
    invalid = (
        (items.eq("spo2") & (values.le(0) | values.gt(100)))
        | (items.eq("bt") & (values.lt(25) | values.gt(45)))
        | ((items.eq("hr") | blood_pressure) & values.le(0))
        | (items.eq("rr") & (values.lt(0) | (values.eq(0) & (count_by_row >= 2))))
    )
    cleaned["value"] = values.mask(invalid)
    return cleaned


def apply_despike_op_vital(data: pd.DataFrame) -> pd.DataFrame:
    """Mask readings at least three within-case standard deviations from their signal mean."""
    z_thresh = 3.0
    min_count = 5

    DESPIKE_ITEMS = {
        "hr", "nibp_dbp", "nibp_mbp", "nibp_sbp",
        "art_dbp", "art_mbp", "art_sbp",
        "bt", "spo2", "etco2", "etsevo"
    }

    group_stats = (
        data.loc[data["item_name"].isin(DESPIKE_ITEMS), ["op_id", "item_name", "value"]]
        .groupby(["op_id", "item_name"], as_index=False)
        .agg(count=("value", "count"),
             mean=("value", "mean"),
             std=("value", "std"))
    )

    merged = data.merge(
        group_stats,
        on=["op_id", "item_name"],
        how="left"
    )

    is_target_item   = merged["item_name"].isin(DESPIKE_ITEMS)
    has_min_count    = merged["count"] >= min_count
    non_zero_std     = merged["std"] > 0
    z_scores         = (merged["value"] - merged["mean"]) / merged["std"]
    is_value_outlier = is_target_item & has_min_count & non_zero_std & (z_scores.abs() >= z_thresh)

    # Set outliers to NaN
    merged.loc[is_value_outlier, "value"] = np.nan
    cleaned_data = merged.drop(columns=["count", "mean", "std"])

    return cleaned_data


def time_features(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize cleaned measurements inside the original, open incision/closure window.

    Input timestamps are minutes. Each finite observation carries unit weight,
    including distinct values at a common timestamp retained by the site loader.
    """
    operations = pd.Index(data["op_id"].unique(), name="op_id")
    stats = ["energy_norm", "trend_per_min"]
    columns = pd.MultiIndex.from_product([stats, CONFIG["signals"]])
    use = (
        data["item_name"].isin(CONFIG["signals"])
        & data["chart_time"].gt(data["opstart_time"])
        & data["chart_time"].lt(data["opend_time"])
        & np.isfinite(data["chart_time"])
        & np.isfinite(data["value"])
    )
    fields = ["op_id", "item_name", "chart_time", "opstart_time", "value"]
    frame = data.loc[use, fields].copy()
    if frame.empty:
        wide = pd.DataFrame(index=operations, columns=columns, dtype=float)
    else:
        frame["minutes"] = frame["chart_time"] - frame["opstart_time"]
        frame["value"] = frame["value"].astype("float64")
        keys = ["op_id", "item_name"]
        groups = frame.groupby(keys, sort=False, observed=True)
        dt = frame["minutes"] - groups["minutes"].transform("mean")
        dx = frame["value"] - groups["value"].transform("mean")
        frame["square"] = frame["value"] ** 2
        frame["time_square"] = dt ** 2
        frame["cross_product"] = dt * dx
        summary = groups.agg(
            mean_square=("square", "mean"), time_ss=("time_square", "sum"),
            cross_ss=("cross_product", "sum"), value_sd=("value", "std"),
            first_minute=("minutes", "min"), last_minute=("minutes", "max"),
        )
        summary["energy_norm"] = np.log1p(summary["mean_square"])
        valid_slope = summary["last_minute"].gt(summary["first_minute"]) & summary["value_sd"].gt(1e-8)
        summary["trend_per_min"] = summary["cross_ss"] / summary["time_ss"].where(valid_slope)
        wide = summary[stats].unstack("item_name").reindex(index=operations, columns=columns)
    wide.columns = [f"op_vital_{signal}_{stat}_middle" for stat, signal in columns]
    return wide.reset_index()


LAB_BOUNDS = {
    "albumin": (0, 60),
    "alp": (0, 4000),
    "alt": (0, 11000),
    "aptt": (0, 180),
    "ast": (0, 20700),
    "bun": (0, 275),
    "be": (-15.47, 45),
    "calcium": (6.4, 11.7),
    "chloride": (0, 200),
    "creatinine": (0, 66),
    "crp": (0.03, 32.22),
    "glucose": (0, 2200),
    "hb": (0, 30),
    "hco3": (0, 66),
    "hct": (0, 100),
    "lymphocyte": (1.4, 80.4),
    "paco2": (0, 220),
    "pao2": (0, 770),
    "ph": (6.3, 10),
    "platelet": (0, 2200),
    "potassium": (0, 15),
    "ptinr": (0.82, 2.95),
    "sao2": (0, 150),
    "seg": (10, 96.1),
    "sodium": (0, 250),
    "total_bilirubin": (0, 66),
    "total_protein": (3.1, 8.7),
    "wbc": (0, 1100),
    "ck": (9, 13354.95),
    "ckmb": (0.2, 383.51),
    "fibrinogen": (29, 923.65),
    "lactate": (0.29, 15.1),
    "troponin_i": (0, 394.48),
}


VITAL_BOUNDS = {
    "bt": (25, 45),
    "hr": (5, 300),
    "rr": (0, 330),
    "spo2": (0, 100),
    "nibp_dbp": (5, 225),
    "nibp_mbp": (10, 250),
    "nibp_sbp": (20, 300),
    "art_dbp": (5, 225),
    "art_mbp": (10, 250),
    "art_sbp": (20, 300),
    "etco2": (5, 150),
    "etsevo": (0, 5.3),
    "fio2": (0, 110.0),
    "peep": (0, 30),
    "pip": (0, 40),
    "uo": (0, 2445),
    "vt": (12, 2823),
}


DEMOGRAPHIC_BOUNDS = {
    "bmi": (5, 100),
    "height": (80, 250),
    "weight": (20, 300),
    "rel_orin_time": (0, 14400),
}
