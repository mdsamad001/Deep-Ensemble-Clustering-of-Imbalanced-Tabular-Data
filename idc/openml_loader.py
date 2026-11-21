import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import LabelEncoder

import dataset


def load_openml_xy(openml_id, scaler_name="MinMaxScaler", max_samples=None):
    openml_dataset = fetch_openml(data_id=openml_id, as_frame=True, parser="auto")

    data_df = openml_dataset.data.copy()
    numeric_df = data_df.select_dtypes(include=[np.number])
    numeric_df = numeric_df.apply(pd.to_numeric, errors="coerce")
    numeric_df = numeric_df.fillna(numeric_df.median(numeric_only=True)).fillna(0)

    categorical_df = data_df.drop(columns=numeric_df.columns)
    if not categorical_df.empty:
        categorical_df = categorical_df.astype("string").fillna("__missing__")
        categorical_df = pd.get_dummies(categorical_df)

    feature_df = pd.concat([numeric_df, categorical_df], axis=1)
    if feature_df.shape[1] == 0:
        raise ValueError(f"OpenML dataset {openml_id} has 0 usable features after preprocessing")

    X = feature_df.to_numpy(dtype=np.float32)
    scaler = getattr(preprocessing, scaler_name)()
    X = scaler.fit_transform(X)

    y = LabelEncoder().fit_transform(
        pd.Series(openml_dataset.target).astype("string").fillna("__missing__")
    )

    if max_samples:
        X = X[:max_samples]
        y = y[:max_samples]

    return X, y


class InMemoryDataset:
    current_X = None
    current_y = None

    @classmethod
    def set_data(cls, X, y):
        cls.current_X = X
        cls.current_y = y

    @classmethod
    def setup(cls, cfg):
        if cls.current_X is None or cls.current_y is None:
            raise ValueError("InMemoryDataset data not set. Call InMemoryDataset.set_data(X, y) first.")
        return dataset.ClusteringDataset(cls.current_X, cls.current_y)
