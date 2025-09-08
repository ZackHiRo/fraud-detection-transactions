import os
import joblib
import pandas as pd


MODELS_DIR = "models"


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_model(model, name: str) -> str:
    ensure_dir(MODELS_DIR)
    path = os.path.join(MODELS_DIR, f"{name}.joblib")
    joblib.dump(model, path)
    return path


def load_model(path: str):
    return joblib.load(path)


def save_dataframe_csv(df: pd.DataFrame, path: str) -> None:
    ensure_dir(os.path.dirname(path))
    df.to_csv(path, index=False)
