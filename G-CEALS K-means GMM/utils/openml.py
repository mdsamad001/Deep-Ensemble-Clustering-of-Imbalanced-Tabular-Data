import openml
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler, LabelBinarizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from urllib.error import URLError


def do_nothing(*args, **kwargs):
    return None
# monkey patch so that it does not use pq cache files
openml.datasets.functions._get_dataset_parquet = do_nothing


def get_data(id=31, tries=5):
    '''return OHEncoded df'''
    dataset = 0
    err = 0
    
    while(tries>0):
        try:
            dataset = openml.datasets.get_dataset(id)
            break
        except URLError as e:
            tries =- 1
            err = e
            
    if tries<=0:
        raise err

    X, y, categorical_indicator, attribute_names = dataset.get_data(
        dataset_format="array", target=dataset.default_target_attribute
    )
    
    df = pd.DataFrame(X, columns=attribute_names)
    cat_mask = np.array(categorical_indicator)

    numeric_features = df.columns[~cat_mask]
    categorical_features = df.columns[cat_mask]

    # numeric_transformer = Pipeline(
    #     steps=[
    #         ("scaler", StandardScaler())
    #     ]
    # )

    categorical_transformer = Pipeline(
        steps=[
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            # ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder='passthrough'
    )

    X_ohe = preprocessor.fit_transform(df)

    return X_ohe, y


def get_data1(id=31, tries=5):
    '''return df with categories are label encoded'''
    dataset = 0
    err = 0
    
    while(tries>0):
        try:
            dataset = openml.datasets.get_dataset(id)
            break
        except URLError as e:
            tries =- 1
            err = e
            
    if tries<=0:
        raise err

    X, y, categorical_indicator, attribute_names = dataset.get_data(
        dataset_format="array", target=dataset.default_target_attribute
    )
    df = pd.DataFrame(X, columns=attribute_names)
    cat_mask = np.array(categorical_indicator)

    numeric_features = df.columns[~cat_mask]
    categorical_features = df.columns[cat_mask]

    df_copy = df.copy(deep=0)

    for i in categorical_features:
        le = LabelEncoder()
        df_copy[i] = le.fit_transform(df[i].values)
        # df_copy[i] = df_copy[i].astype('int32')

    return df_copy, y, cat_mask


def get_data2(id=31, tries=5):
    '''return df with categories are label encoded'''
    dataset = 0
    err = 0
    
    while(tries>0):
        try:
            dataset = openml.datasets.get_dataset(id)
            break
        except URLError as e:
            tries =- 1
            err = e
            
    if tries<=0:
        raise err

    X, y, categorical_indicator, attribute_names = dataset.get_data(
        dataset_format="array", target=dataset.default_target_attribute
    )
    df = pd.DataFrame(X, columns=attribute_names)
    cat_mask = np.array(categorical_indicator)

    numeric_features = df.columns[~cat_mask]
    categorical_features = df.columns[cat_mask]

    df_copy = df.copy(deep=0)

    for i in categorical_features:
        le = LabelEncoder()
        df_copy[i] = le.fit_transform(df[i].values)
        # df_copy[i] = df_copy[i].astype('int32')

    return df_copy, y, cat_mask, dataset


# pulock
def make_synthetic_ratio(X, y, a, b, random_state=None):
    """
    Subsample a binary dataset so the minority:majority class ratio becomes a:b.

    Parameters
    ----------
    X            : array-like (n_samples, n_features)
    y            : array-like (n_samples,) – binary labels
    a            : numeric – desired ratio for the minority class
    b            : numeric – desired ratio for the majority class
                   If a > b they are swapped automatically.
    random_state : int or None

    Returns
    -------
    X_new : np.ndarray
    y_new : np.ndarray
        Shuffled subset with the requested class ratio.
    """
    if a > b:
        a, b = b, a

    X = np.asarray(X)
    y = np.asarray(y)

    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2:
        raise ValueError(f"Expected a binary dataset, got {len(classes)} classes.")

    min_cls = classes[np.argmin(counts)]
    maj_cls = classes[np.argmax(counts)]

    min_idx = np.where(y == min_cls)[0]
    maj_idx = np.where(y == maj_cls)[0]
    p, q = len(min_idx), len(maj_idx)   # natural counts: p <= q

    # Prefer keeping all minority samples and downsampling majority.
    n_maj_target = int(round(p * b / a))

    if n_maj_target <= q:
        n_min_new, n_maj_new = p, n_maj_target
    else:
        # Desired ratio requires more majority than available → keep all majority
        # and downsample minority to match.
        n_maj_new = q
        n_min_new = min(int(round(q * a / b)), p)

    rng = np.random.default_rng(random_state)
    # Same draw as imbalanced_func.py (TabClustPFN, IDC, QGRL, DCSS), so every
    # method gets the same samples in the same order for a given seed.
    sel_min = rng.choice(min_idx, size=n_min_new, replace=False)
    sel_maj = rng.choice(maj_idx, size=n_maj_new, replace=False)

    sel = np.concatenate([sel_min, sel_maj])
    rng.shuffle(sel)

    return X[sel], y[sel]


def get_data_raw(id=31, tries=5):
    '''return df with categories are label encoded'''
    dataset = 0
    err = 0
    
    while(tries>0):
        try:
            dataset = openml.datasets.get_dataset(id)
            break
        except URLError as e:
            tries =- 1
            err = e
            
    if tries<=0:
        raise err

    X, y, categorical_indicator, attribute_names = dataset.get_data(
        dataset_format="array", target=dataset.default_target_attribute
    )
    df = pd.DataFrame(X, columns=attribute_names)
    cat_mask = np.array(categorical_indicator)

    numeric_features = df.columns[~cat_mask]
    categorical_features = df.columns[cat_mask]

    df_copy = df.copy(deep=0)

    return df_copy, y, cat_mask
