"""Steps 9 and 11 - fit/predict per fold, metrics, times, aggregation and figures."""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support)

KEYS = ["validation_strategy", "model_name", "preprocessing_config"]
SCORES = ["accuracy", "macro_f1", "weighted_f1", "balanced_accuracy"]


def evaluate_fold(pipe, X_tr, y_tr, X_va, y_va, labels):
    """Fits on train, predicts validation. Returns (metrics dict, predictions DataFrame)."""
    assert set(X_tr.index).isdisjoint(X_va.index), "a row_id is in both train and validation"
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    t1 = time.perf_counter()
    proba = pipe.predict_proba(X_va)
    t2 = time.perf_counter()
    classes = pipe.classes_
    y_pred = classes[np.argmax(proba, axis=1)]       # consistent with the saved probabilities

    m = {"n_train": len(X_tr), "n_validation": len(X_va),
         "accuracy": accuracy_score(y_va, y_pred),
         "macro_f1": f1_score(y_va, y_pred, average="macro", zero_division=0),
         "weighted_f1": f1_score(y_va, y_pred, average="weighted", zero_division=0),
         "balanced_accuracy": balanced_accuracy_score(y_va, y_pred),
         "train_time_s": t1 - t0, "inference_time_s": t2 - t1}
    p, r, f, s = precision_recall_fscore_support(y_va, y_pred, labels=labels, zero_division=0)
    for i, c in enumerate(labels):
        m.update({f"precision_{c}": p[i], f"recall_{c}": r[i], f"f1_{c}": f[i], f"support_{c}": s[i]})

    preds = pd.DataFrame({"row_id": X_va.index, "y_true": y_va.values, "y_pred": y_pred})
    for c in labels:
        hit = np.where(classes == c)[0]
        preds[f"proba_{c}"] = proba[:, hit[0]] if len(hit) else 0.0
    return m, preds


def aggregate(fold_metrics):
    """Mean and standard deviation over the folds for each strategy / model / configuration."""
    per_class = [c for c in fold_metrics.columns if c.startswith(("precision_", "recall_", "f1_"))]
    cols = SCORES + ["train_time_s", "inference_time_s"] + per_class
    g = fold_metrics.groupby(KEYS)
    out = g[cols].agg(["mean", "std"])
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    out["macro_f1_min"] = g["macro_f1"].min()
    out["macro_f1_max"] = g["macro_f1"].max()
    out["n_folds"] = g.size()
    return out.reset_index()


def best_per_strategy(compare):
    return compare.loc[compare.groupby("validation_strategy")["macro_f1_mean"].idxmax()]


def plot_confusion(preds, compare, labels, path):
    """Aggregated confusion matrix (all folds) of the best experiment of each strategy."""
    best = best_per_strategy(compare)
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, b) in zip(axes.flat, best.iterrows()):
        ax.axis("on")
        sel = preds[(preds[KEYS] == b[KEYS].values).all(axis=1)]
        cm = confusion_matrix(sel["y_true"], sel["y_pred"], labels=labels)
        share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        disp = ConfusionMatrixDisplay(share, display_labels=labels)
        disp.plot(ax=ax, cmap="Blues", colorbar=False, include_values=False, xticks_rotation=30)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{share[i, j]:.0%}\n({cm[i, j]})", ha="center", va="center",
                        color="white" if share[i, j] > 0.5 else "black", fontsize=9)
        ax.set_title(f"{b.validation_strategy}\n{b.model_name} | {b.preprocessing_config}")
    fig.suptitle("Confusion matrices, all folds pooled (% of each true class)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(compare, path):
    """Macro-F1 and balanced accuracy of every model/configuration, one row per strategy."""
    strategies = list(compare["validation_strategy"].unique())
    fig, axes = plt.subplots(len(strategies), 2, figsize=(16, 4 * len(strategies)),
                             squeeze=False, sharey=True)
    for row, s in zip(axes, strategies):
        sub = compare[compare["validation_strategy"] == s]
        for ax, metric in zip(row, ["macro_f1", "balanced_accuracy"]):
            mean = sub.pivot(index="preprocessing_config", columns="model_name", values=f"{metric}_mean")
            std = sub.pivot(index="preprocessing_config", columns="model_name", values=f"{metric}_std")
            mean.plot.bar(ax=ax, yerr=std, capsize=2, rot=25, legend=False)
            ax.set_title(f"{s} - {metric}")
            ax.set_xlabel("")
            ax.set_ylim(0, 1.05)
            ax.grid(axis="y", alpha=0.3)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(names))
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_summary(compare, preds, labels, path):
    """Numbers needed for the written discussion, taken from the results."""
    lines = ["# Step 11 - automatic summary", ""]
    for _, b in best_per_strategy(compare).iterrows():
        sel = preds[(preds[KEYS] == b[KEYS].values).all(axis=1)]
        cm = confusion_matrix(sel["y_true"], sel["y_pred"], labels=labels)
        share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        np.fill_diagonal(share, -1)
        i, j = np.unravel_index(share.argmax(), share.shape)
        lines += [f"## {b.validation_strategy}",
                  f"- Best: {b.model_name} with {b.preprocessing_config}",
                  f"- Macro-F1: {b.macro_f1_mean:.3f} +/- {b.macro_f1_std:.3f} "
                  f"(folds from {b.macro_f1_min:.3f} to {b.macro_f1_max:.3f})",
                  f"- Balanced accuracy: {b.balanced_accuracy_mean:.3f}",
                  f"- Main confusion: true '{labels[i]}' predicted '{labels[j]}' ({max(share[i, j], 0):.0%})",
                  ""]
    lines += ["## Effect of each configuration (macro-F1 minus C1, same model and folds)", ""]
    ref = compare[compare.preprocessing_config == "C1_basic"].set_index(KEYS[:2])["macro_f1_mean"]
    for _, r in compare[compare.preprocessing_config != "C1_basic"].iterrows():
        key = (r.validation_strategy, r.model_name)
        if key in ref.index:
            lines.append(f"- {r.validation_strategy} | {r.model_name} | {r.preprocessing_config}: "
                         f"{r.macro_f1_mean - ref[key]:+.3f}")
    path.write_text("\n".join(lines), encoding="utf-8")
