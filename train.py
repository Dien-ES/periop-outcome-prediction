"""Train the four models on INSPIRE and evaluate them on held-out patients."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from evaluate import evaluate
from pipeline.data_loader import CONFIG, eligible, model_columns, read_operations
from pipeline.trainer import fit_models


def split_patients(cases):
    groups = cases.subject_id
    split = GroupShuffleSplit(n_splits=1, test_size=CONFIG["test_fraction"], random_state=CONFIG["seed"])
    development, test = next(split.split(cases, groups=groups))
    cv = GroupKFold(n_splits=CONFIG["folds"])
    folds = [(development[train], development[valid])
             for train, valid in cv.split(development, groups=groups.iloc[development])]
    return folds, groups.iloc[test].drop_duplicates()


def fit_outcome(data, models, outcome):
    cases = eligible(read_operations(data), outcome)
    folds, test_patients = split_patients(cases)
    for name, columns in model_columns().items():
        print(f"Training {outcome}/{name}", flush=True)
        fit_models(cases[columns], cases["label_" + outcome], folds, models / outcome / name, CONFIG)
    return pd.DataFrame({"outcome": outcome, "subject_id": test_patients})


def train(data, out, workers=1):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        models = work / "models"
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(fit_outcome, data, models, outcome) for outcome in CONFIG["outcomes"]]
            holdout = [job.result() for job in jobs]
        pd.concat(holdout, ignore_index=True).to_csv(models / "holdout.csv", index=False)
        results = work / "results"
        evaluate(read_operations(data), models, results)
        models.rename(results / "models")
        results.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1, help="Number of outcomes to train concurrently.")
    args = parser.parse_args()
    train(args.data, args.out, args.workers)
