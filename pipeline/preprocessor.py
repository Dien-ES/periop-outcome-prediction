import pandas as pd
import numpy as np
from typing import List, Optional

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer


class CustomOneHotEncoder(BaseEstimator, TransformerMixin):
    """
    Custom one-hot encoder that drops the least frequent category for each feature.

    Parameters
    ----------
    columns : list of str, optional
        List of column names. Required if input X is not a pandas DataFrame.
    onehot_kwargs : dict
        Additional keyword arguments to pass to OneHotEncoder.
    """
    def __init__(self, columns: Optional[List[str]] = None, **onehot_kwargs):
        self.columns = columns
        self.onehot_kwargs = onehot_kwargs

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            if self.columns is None:
                raise ValueError("If X is not a DataFrame, 'columns' must be provided.")
            X = pd.DataFrame(X, columns=self.columns)
        self.drop_list_ = []
        for col in X.columns:
            counts = X[col].value_counts()
            drop_val = counts.idxmin()
            self.drop_list_.append(drop_val)
        onehot_params = self.onehot_kwargs.copy()
        onehot_params['drop'] = self.drop_list_
        onehot_params.setdefault('sparse_output', False)
        if 'sparse' in onehot_params:
            del onehot_params['sparse']
        self.ohe_ = OneHotEncoder(**onehot_params)
        self.ohe_.fit(X)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            if self.columns is None:
                raise ValueError("If X is not a DataFrame, 'columns' must be provided.")
            X = pd.DataFrame(X, columns=self.columns)
        return self.ohe_.transform(X)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return self.ohe_.get_feature_names_out(input_features)


class PreprocessingPipeline:
    """Encode categorical predictors and scale continuous predictors inside each fold."""

    def __init__(self, features, categorical_features):
        self.features = features
        self.categorical_features = [c for c in categorical_features if c in features]
        self.continuous_features = [c for c in features if c not in self.categorical_features]
        categorical = Pipeline([
            ("cat_imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", CustomOneHotEncoder(columns=self.categorical_features, handle_unknown="ignore")),
        ])
        continuous = Pipeline([
            ("scaler", RobustScaler()),
            ("imputer", SimpleImputer(strategy="mean")),
        ])
        columns = ColumnTransformer([
            ("cat", categorical, self.categorical_features),
            ("cont", continuous, self.continuous_features),
        ])
        self.pipeline = Pipeline([("preprocessor", columns)])

    def fit(self, X, y=None):
        self.pipeline.fit(X)
        return self

    def transform(self, X):
        return self.pipeline.transform(X)

    def fit_transform(self, X, y=None):
        return self.pipeline.fit_transform(X)
