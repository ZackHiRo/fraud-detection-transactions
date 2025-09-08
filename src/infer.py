import pandas as pd
from src.utils_io import load_model


def score_batch(model_path: str, df: pd.DataFrame) -> pd.Series:
    model = load_model(model_path)
    probs = model.predict_proba(df)[:, 1]
    return pd.Series(probs, index=df.index, name="fraud_risk")
