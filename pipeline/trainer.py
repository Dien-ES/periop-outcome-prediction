"""Five-fold LightGBM fitting and calibration."""
import json
import pickle

import numpy as np
import optuna
from betacal import BetaCalibration
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier

from pipeline.preprocessor import PreprocessingPipeline


class BetaCalibratedClassifier(BaseEstimator, ClassifierMixin):
    """
    Wraps a prefit estimator with a Beta calibration model.

    The base estimator must already be fitted and support predict_proba.
    This wrapper keeps the estimator frozen and applies Beta calibration
    to the positive-class probability during inference.
    """

    def __init__(self, base_estimator, calibrator: BetaCalibration) -> None:
        self.base_estimator = base_estimator
        self.calibrator = calibrator
        self.classes_ = getattr(base_estimator, "classes_", np.array([0, 1]))

    def fit(self, X, y):
        # No-op: base_estimator and calibrator are assumed prefit.
        return self

    def predict_proba(self, X):
        prob_pos = self.base_estimator.predict_proba(X)[:, 1]
        calibrated_prob = self.calibrator.predict(prob_pos)
        calibrated_prob = np.clip(calibrated_prob, 0.0, 1.0)
        return np.column_stack([1 - calibrated_prob, calibrated_prob])

    def predict(self, X):
        proba = self.predict_proba(X)[:, 1]
        return (proba >= 0.5).astype(int)


def search_space(trial):
    return {
        "num_leaves": trial.suggest_int("num_leaves", 20, 150),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 0.1, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 50, 1000),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "subsample": trial.suggest_float("subsample", 0.4, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
    }


def fit_models(X, y, folds, folder, config):
    folder.mkdir(parents=True)
    prepared = []
    for train, valid in folds:
        transformer = PreprocessingPipeline(list(X.columns), categorical_features=["antype", "sex"])
        X_train = transformer.fit_transform(X.iloc[train], y.iloc[train])
        X_valid = transformer.transform(X.iloc[valid])
        prepared.append((transformer, X_train, y.iloc[train], X_valid, y.iloc[valid]))

    def estimator(params):
        return LGBMClassifier(device=config["device"], n_jobs=config["model_threads"],
                              random_state=config["seed"], verbosity=-1, **params)

    def objective(trial):
        params = search_space(trial)
        aucs = []
        for _, X_train, y_train, X_valid, y_valid in prepared:
            model = estimator(params)
            model.fit(X_train, y_train)
            aucs.append(roc_auc_score(y_valid, model.predict_proba(X_valid)[:, 1]))
        return float(np.mean(aucs))

    study = optuna.create_study(study_name=folder.parent.name + "_" + folder.name,
                                direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=config["seed"]))
    study.optimize(objective, n_trials=config["trials"], n_jobs=1)
    (folder / "parameters.json").write_text(json.dumps(study.best_params, indent=2) + "\n")
    for number, (transformer, X_train, y_train, X_valid, y_valid) in enumerate(prepared):
        model = estimator(study.best_params)
        model.fit(X_train, y_train)
        scores = model.predict_proba(X_valid)[:, 1]
        calibration = BetaCalibration(parameters="abm").fit(scores, y_valid)
        calibrated = BetaCalibratedClassifier(model, calibration)
        fitted = Pipeline([("preprocessor", transformer), ("model", calibrated)])
        with (folder / f"fold_{number}.ckp").open("wb") as handle:
            pickle.dump(fitted, handle)
