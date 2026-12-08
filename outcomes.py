"""Postoperative outcomes and their eligible cohorts in INSPIRE."""
import pandas as pd


DAY = 1440


def early_death(operations, days):
    elapsed = operations.inhosp_death_time - operations.surgery_end_time
    return elapsed.between(0, days * DAY)


def aki_outcome(operations, labs):
    samples = labs.loc[labs.item_name.eq("creatinine"), ["subject_id", "chart_time", "value"]]
    values = operations[["op_id", "subject_id", "surgery_start_time", "surgery_end_time"]].merge(
        samples, on="subject_id", how="left"
    ).sort_values(["op_id", "chart_time"])
    before = values.chart_time.ge(values.surgery_start_time - 180 * DAY) & values.chart_time.lt(values.surgery_start_time)
    baseline = values.loc[before].groupby("op_id").last()["value"]
    elapsed = values.chart_time - values.surgery_end_time
    postop = values.loc[elapsed.gt(0) & elapsed.le(7 * DAY)].copy()
    peak_7 = postop.groupby("op_id").value.max()
    peak_2 = postop.loc[postop.chart_time.le(postop.surgery_end_time + 2 * DAY)].groupby("op_id").value.max()
    baseline_cr = operations.op_id.map(baseline)
    positive = (operations.op_id.map(peak_2) - baseline_cr).ge(0.3) | operations.op_id.map(peak_7).ge(1.5 * baseline_cr)
    tested = operations.op_id.isin(baseline.index) & operations.op_id.isin(peak_7.index)
    return positive, tested


def make_outcomes(ops, labs, diagnoses):
    result = pd.DataFrame({"op_id": ops.op_id})
    end = ops.surgery_end_time
    result["label_mort_30"] = (ops.inhosp_death_time // DAY - end // DAY).le(30)
    result["label_mort_30_cohort"] = True

    codes = ops[["op_id", "subject_id", "orout_time"]].merge(diagnoses, on="subject_id")
    codes = codes.loc[codes.chart_time.lt(codes.orout_time)]
    renal_codes = {"N18", "I12", "I13", "Z49", "N00", "N01", "N02", "N03", "N05", "N06", "N07", "N26", "N27"}
    aki, tested = aki_outcome(ops, labs)
    renal = ops.op_id.isin(codes.loc[codes.icd10_cm.isin(renal_codes), "op_id"])
    result["label_aki"] = aki
    result["label_aki_cohort"] = tested & ~renal & ~(early_death(ops, 7) & ~aki)

    troponin = labs.loc[labs.item_name.eq("troponin_i"), ["subject_id", "chart_time", "value"]]
    troponin = ops[["op_id", "subject_id", "surgery_end_time"]].merge(troponin, on="subject_id")
    elapsed = troponin.chart_time - troponin.surgery_end_time
    positive = elapsed.gt(0) & elapsed.le(30 * DAY) & troponin.value.gt(0.028)
    mins = ops.op_id.isin(troponin.loc[positive, "op_id"])
    excluded_codes = {"A40", "A41", "P36", "R65", "I26", "I40", "I41"}
    excluded = ops.op_id.isin(codes.loc[codes.icd10_cm.isin(excluded_codes), "op_id"])
    cardiac = ops.icd10_pcs.astype(str).str.startswith("02")
    result["label_mins"] = mins
    result["label_mins_cohort"] = ~cardiac & ~excluded & ~(early_death(ops, 30) & ~mins)

    postop = ops.icuin_time.ge(end)
    spanning = ops.icuin_time.le(ops.surgery_start_time) & ops.surgery_start_time.le(end) & end.le(ops.icuout_time)
    care = ops.icuin_time.le(end + 2 * DAY) & (postop | spanning)
    result["label_icu_care"] = care
    result["label_icu_care_cohort"] = ~(early_death(ops, 2) & ~care)
    # The length-of-stay definition uses an open 48-hour admission window.
    within = ops.icuin_time.lt(end + 2 * DAY)
    duration = (ops.icuout_time - ops.icuin_time).where(within & postop)
    duration = duration.mask(within & spanning, ops.icuout_time - end)
    prolonged = (duration // DAY).ge(3)
    result["label_icu_los_3"] = prolonged
    result["label_icu_los_3_cohort"] = ~(early_death(ops, 3) & ~prolonged)
    return result
