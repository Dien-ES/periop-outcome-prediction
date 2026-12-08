"""Build the INSPIRE operation table from the five raw CSV files."""
import argparse
from pathlib import Path

import pandas as pd

import features
from outcomes import make_outcomes
from pipeline.data_loader import CONFIG, table_columns


def read_raw(folder, name):
    path = folder / (name + ".csv")
    return pd.read_csv(path if path.exists() else folder / (name + ".csv.gz"))


def prepare(raw, out):
    ops = read_raw(raw, "operations")
    ops["bmi"] = ops.weight / (ops.height / 100) ** 2
    ops["or_duration"] = ops.orout_time - ops.orin_time
    ops["rel_orin_time"] = ops.orin_time - ops.admission_time
    ops["surgery_start_time"] = ops.anstart_time.fillna(ops.orin_time)
    ops["surgery_end_time"] = ops.anend_time.fillna(ops.orout_time)
    ops["antype"] = ops.antype.map({"General": "General", "Regional": "Regional", "MAC": "MAC", "Neuraxial": "Regional"})
    for col, bounds in features.DEMOGRAPHIC_BOUNDS.items():
        ops[col] = ops[col].clip(*bounds)

    vitals = read_raw(raw, "vitals")
    vitals = vitals.loc[vitals.item_name.isin(CONFIG["signals"])].drop_duplicates().reset_index(drop=True)
    vitals.loc[vitals.item_name.eq("fio2") & ~vitals.value.between(0, 100), "value"] = float("nan")
    features.bound_measurements(vitals, features.VITAL_BOUNDS)

    keep = (~ops.asa.eq(6) & ~((ops.age < 18) | (ops.age > 100)) & ops.antype.eq("General")
            & ops.anstart_time.notna() & ops.anend_time.notna() & ops.op_id.isin(vitals.op_id.unique()))
    ops = ops.loc[keep].copy().reset_index(drop=True)
    ops["opstart_time"] = ops.opstart_time.fillna(ops.surgery_start_time + 30)
    ops["opend_time"] = ops.opend_time.fillna(ops.surgery_end_time - 9)

    labs = read_raw(raw, "labs")
    labs["item_name"] = labs.item_name.replace({"lacate": "lactate"})
    labs.loc[labs.item_name.eq("sao2") & ~labs.value.between(0, 100), "value"] = float("nan")
    features.bound_measurements(labs, features.LAB_BOUNDS)
    outcomes = make_outcomes(ops, labs, read_raw(raw, "diagnosis")).set_index("op_id")

    ops["prediction_time"] = ops.orout_time.fillna(ops.anend_time)
    reversed_start = ops.surgery_start_time.gt(ops.prediction_time) & ops.orin_time.le(ops.orout_time)
    ops.loc[reversed_start, "surgery_start_time"] = ops.loc[reversed_start, "orin_time"]
    ops.loc[reversed_start, "surgery_end_time"] = ops.loc[reversed_start, "orout_time"]
    lab_summary = features.last_labs(features.before_surgery(ops, labs, 90))
    ward = features.ward_measurements(read_raw(raw, "ward_vitals"))
    features.bound_measurements(ward, features.VITAL_BOUNDS)
    ward_summary = features.summarize_values(features.before_surgery(ops, ward, 7))
    print(f"Summarizing intraoperative measurements for {len(ops):,} operations", flush=True)
    signal_summary = features.operating_room(ops, vitals)
    table = ops.set_index("op_id").join([lab_summary, ward_summary, signal_summary, outcomes]).reset_index()
    table = table.loc[:, table_columns()]
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"{out}: {len(table):,} operations, {len(table.columns)} columns")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.raw, args.out)
