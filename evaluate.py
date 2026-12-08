"""Evaluate fitted models on the INSPIRE operation table."""
import argparse
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import brentq, root
from scipy.special import expit, logit

from pipeline.data_loader import CONFIG, eligible, model_columns, read_operations


MODELS = ("baseline", "baseline_duration", "baseline_physiology", "integrated")
COMPARISONS = (("baseline_physiology", "baseline"), ("integrated", "baseline_duration"))


@njit(nogil=True)
def weighted_areas(patient, outcome, last_at_score, weight):
    """ROC and trapezoidal PR area from descending scores with patient weights."""
    tp = fp = positive = negative = roc = pr = 0.0
    previous_precision = 1.0
    for i in range(len(outcome)):
        if outcome[i]:
            positive += weight[patient[i]]
        else:
            negative += weight[patient[i]]
        if last_at_score[i] and positive + negative > 0:
            roc += negative * (tp + 0.5 * positive)
            tp += positive
            fp += negative
            precision = tp / (tp + fp)
            pr += 0.5 * positive * (previous_precision + precision)
            previous_precision = precision
            positive = negative = 0.0
    if tp == 0 or fp == 0:
        return np.nan, np.nan
    return roc / (tp * fp), pr / tp


def ranked_inputs(patient, outcome, scores):
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    return patient[order], outcome[order], np.r_[ranked[1:] != ranked[:-1], True]


def interval_fields(point, draws):
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    return dict(auroc=point[0], auroc_lo=lower[0], auroc_hi=upper[0],
                auprc=point[1], auprc_lo=lower[1], auprc_hi=upper[1])


def _ece(y_true, y_prob, bins: np.ndarray) -> float:
    """Expected Calibration Error with fixed bin edges."""
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    if y_true.size == 0:
        return np.nan
    total = y_true.size
    ece = 0.0
    for i in range(len(bins) - 1):
        if i == len(bins) - 2:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if np.any(mask):
            conf = np.mean(y_prob[mask])
            acc = np.mean(y_true[mask])
            ece += np.abs(acc - conf) * (np.sum(mask) / total)
    return float(ece)


def calibration(y, p):
    logits = logit(np.clip(p, 1e-12, 1 - 1e-12))
    citl = brentq(lambda intercept: np.mean(expit(logits + intercept) - y), -50, 50)

    def equations(params):
        residual = expit(params[0] + params[1] * logits) - y
        return [residual.mean(), (logits * residual).mean()]

    fit = root(equations, [0.0, 1.0], tol=1e-10)
    if not fit.success or np.max(np.abs(equations(fit.x))) >= 1e-8:
        raise ValueError("Calibration slope did not converge")
    return dict(citl=citl, slope=fit.x[1], ece=_ece(y, p, np.linspace(0, 1, 11)))


def summarize(scores, site, outcome, replicates, seed, figure2=False):
    models = tuple(model_columns(figure2=True)) if figure2 else MODELS
    comparisons = (("baseline_physiology", "baseline"),) if figure2 else COMPARISONS
    y = scores["y_label"].to_numpy(dtype=int)
    patient, keys = pd.factorize(scores["subject_id"], sort=True)
    n = len(keys)
    arrays = [ranked_inputs(patient, y, scores[m].to_numpy()) for m in models]
    point = np.array([weighted_areas(*a, np.ones(n, dtype=np.int64)) for a in arrays])
    if not np.isfinite(point).all():
        raise ValueError(f"{site}/{outcome}: both outcome classes are required")
    rng = np.random.default_rng(seed)
    draws = np.empty((replicates, len(models), 2))
    for i in range(replicates):
        weight = np.bincount(rng.integers(0, n, n), minlength=n)
        draws[i] = [weighted_areas(*a, weight) for a in arrays]
    valid = draws[np.isfinite(draws).all(axis=(1, 2))]
    if not len(valid):
        raise ValueError("No evaluable bootstrap samples")
    population = dict(site=site, outcome=outcome, surgeries=len(y), patients=n,
                      events=int(y.sum()), bootstrap_replicates=len(valid))
    metrics = [dict(population, model=m, **interval_fields(point[j], valid[:, j]),
                    **calibration(y, scores[m].to_numpy())) for j, m in enumerate(models)]
    diffs = []
    for model, comparator in comparisons:
        a, b = models.index(model), models.index(comparator)
        delta = valid[:, a] - valid[:, b]
        row = dict(population, model=model, comparator=comparator,
                   **interval_fields(point[a] - point[b], delta))
        if figure2:
            tails = np.minimum((delta <= 0).sum(axis=0), (delta >= 0).sum(axis=0))
            p = np.minimum(1.0, 2 * (tails + 1) / (len(delta) + 1))
            row.update(auroc_p_exploratory=p[0], auprc_p_exploratory=p[1])
        diffs.append(row)
    return metrics, diffs


def predict(operations, outcome, models, figure2=False):
    scores = operations[["op_id", "subject_id", "label_" + outcome]].rename(
        columns={"label_" + outcome: "y_label"}
    ).copy()
    for name, columns in model_columns(figure2=figure2).items():
        X = operations[columns]
        fold_scores = []
        for fold in range(CONFIG["folds"]):
            with (models / outcome / name / f"fold_{fold}.ckp").open("rb") as handle:
                fitted = pickle.load(handle)
            if list(fitted.named_steps["preprocessor"].features) != columns:
                raise ValueError(f"Feature order differs for {outcome}/{name}")
            fold_scores.append(np.concatenate([
                fitted.predict_proba(X.iloc[start:start + 20000])[:, 1]
                for start in range(0, len(X), 20000)
            ]))
        scores[name] = np.asarray(fold_scores, dtype=np.float64).mean(axis=0)
    return scores


def evaluate(frame, models, out, save_predictions=False, figure2=False):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    holdout_path = models / "holdout.csv"
    if figure2 and holdout_path.is_file():
        raise ValueError("Figure 2 requires the external-validation model bundle.")
    holdout = (pd.read_csv(holdout_path, dtype={"subject_id": str}) if holdout_path.is_file() else None)
    site = "inspire" if holdout is None else "inspire_holdout"
    with TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp) / "results"
        work.mkdir()
        metrics, differences = [], []
        for outcome in CONFIG["outcomes"]:
            cases = eligible(frame, outcome)
            if holdout is not None:
                ids = holdout.loc[holdout.outcome.eq(outcome), "subject_id"]
                cases = cases.loc[cases.subject_id.isin(ids)]
            scores = predict(cases, outcome, models, figure2)
            absolute, paired = summarize(scores, site, outcome, CONFIG["bootstrap_replicates"], CONFIG["seed"], figure2)
            metrics.extend(absolute)
            differences.extend(paired)
            if save_predictions:
                scores.to_csv(work / f"{outcome}_predictions.csv.gz", index=False)
            print(f"{outcome}: {len(scores):,} eligible operations", flush=True)
        pd.DataFrame(metrics).to_csv(work / "performance.csv", index=False)
        pd.DataFrame(differences).to_csv(work / "performance_differences.csv", index=False)
        work.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--figure2", action="store_true", help="Evaluate the three Figure 2 models on INSPIRE.")
    args = parser.parse_args()
    evaluate(read_operations(args.data), args.models, args.out, args.save_predictions, args.figure2)
