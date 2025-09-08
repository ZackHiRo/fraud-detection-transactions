import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_recall_curve, confusion_matrix, roc_curve
)


def eval_probs(y_true, y_prob, threshold=0.5):
    ap = average_precision_score(y_true, y_prob)  # PR-AUC (primary for imbalance)
    roc = roc_auc_score(y_true, y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {"pr_auc": ap, "roc_auc": roc, "tp": int(tp), "fp": int(fp),
            "tn": int(tn), "fn": int(fn)}


def find_threshold(y_true, y_prob, cost_fp=1, cost_fn=25):
    # choose threshold minimizing expected business cost
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    best = (None, float("inf"))
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        cost = cost_fp*fp + cost_fn*fn
        if cost < best[1]:
            best = (float(t), float(cost))
    return {"best_threshold": best[0], "min_cost": best[1]}


def plot_pr_curve(y_true, y_prob, title="Precision-Recall", save_path=None):
    precisions, recalls, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(recalls, precisions, label=f"PR-AUC = {ap:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower left")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
    else:
        plt.show()


def plot_roc_curve(y_true, y_prob, title="ROC", save_path=None):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {roc:.3f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
    else:
        plt.show()
