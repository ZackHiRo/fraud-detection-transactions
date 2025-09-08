import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # If Kaggle credit-card data: rename 'Class' -> 'is_fraud'
    if "Class" in df.columns and "is_fraud" not in df.columns:
        df = df.rename(columns={"Class": "is_fraud"})
    return df


def split_xy(df, target):
    X = df.drop(columns=[target])
    y = df[target].astype(int)
    return X, y


def train_test_split_stratified(df, target, test_size=0.2, random_state=42):
    X, y = split_xy(df, target)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_tr, X_te, y_tr, y_te
