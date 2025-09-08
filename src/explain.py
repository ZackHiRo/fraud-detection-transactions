import shap
import numpy as np
import matplotlib.pyplot as plt


def shap_summary(model, X, save_path=None):
    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)
    shap.summary_plot(shap_values, X, show=False)
    if save_path:
        plt.gcf().savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
    return shap_values
