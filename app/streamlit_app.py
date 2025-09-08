import streamlit as st
import pandas as pd
import joblib

st.title("Transaction Fraud Risk Scoring")

clf = joblib.load("models/xgb_model.joblib")
st.write("Upload a CSV of transactions to score:")
file = st.file_uploader("transactions.csv", type=["csv"])

if file:
    df = pd.read_csv(file)
    # Drop label columns if present
    for col in ["Class", "is_fraud"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    # Align columns/order to model's expected features
    expected = getattr(clf, "feature_names_in_", None)
    if expected is None:
        try:
            expected = clf.get_booster().feature_names
        except Exception:
            expected = None

    if expected is not None:
        expected = list(expected)
        # Add any missing expected columns as zeros
        missing = [c for c in expected if c not in df.columns]
        for c in missing:
            df[c] = 0
        # Warn if there are extra columns not seen in training
        extra = [c for c in df.columns if c not in expected]
        if len(extra) > 0:
            st.warning(f"Dropping unseen columns: {extra}")
        # Keep only expected and in the right order
        df = df[expected]

    probs = clf.predict_proba(df)[:,1]
    out = df.copy()
    out["fraud_risk"] = probs
    st.dataframe(out.sort_values("fraud_risk", ascending=False).head(50))
    st.download_button("Download scored file", out.to_csv(index=False), "scored.csv")
