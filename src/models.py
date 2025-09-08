from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


def make_logreg(class_weight):
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    solver="lbfgs",
                    max_iter=5000,
                    class_weight={0: 1.0, 1: class_weight},
                ),
            ),
        ]
    )


def make_xgb(scale_pos_weight):
    return XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        eval_metric="aucpr",
        tree_method="hist",
        scale_pos_weight=scale_pos_weight
    )
