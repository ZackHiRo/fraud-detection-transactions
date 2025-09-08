import pandas as pd
from src.config import TrainConfig
from src.data_prep import load_raw, train_test_split_stratified
from src.models import make_logreg, make_xgb
from src.evaluate import eval_probs, find_threshold
from src.utils_io import save_model


def main():
    cfg = TrainConfig()
    df = load_raw("data/raw/creditcard.csv")
    X_tr, X_te, y_tr, y_te = train_test_split_stratified(df, cfg.target, cfg.test_size, cfg.random_state)

    # Logistic Regression: scale + class_weight on full train, no under-sampling
    logreg = make_logreg(class_weight=cfg.class_weight_pos)
    logreg.fit(X_tr, y_tr)
    pr_log = logreg.predict_proba(X_te)[:, 1]

    # scale_pos_weight  (#neg/#pos) in train
    scale_pos_weight = (y_tr==0).sum() / max(1,(y_tr==1).sum())
    xgb = make_xgb(scale_pos_weight=scale_pos_weight)
    xgb.fit(X_tr, y_tr)
    pr_xgb = xgb.predict_proba(X_te)[:, 1]
    # persist XGB model for Streamlit app
    save_model(xgb, "xgb_model")

    for name, yprob in [("logreg", pr_log), ("xgb", pr_xgb)]:
        metrics_default = eval_probs(y_te, yprob)
        th = find_threshold(y_te, yprob)
        metrics_best = eval_probs(y_te, yprob, threshold=th["best_threshold"]) if th["best_threshold"] is not None else metrics_default
        print(name, {"default": metrics_default, "best": metrics_best}, th)


if __name__ == "__main__":
    main()
