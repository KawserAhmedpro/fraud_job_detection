"""Phase 4: Leakage-free 5-fold StratifiedGroupKFold model training and CV comparison."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from ml.config import (
    CV_COMPARISON_CSV_PATH,
    CV_COMPARISON_JSON_PATH,
    CV_N_SPLITS,
    CV_OOF_PATH,
    DEV_CV_FOLDS_PATH,
    PLOTS_DIR,
    RANDOM_SEED,
    SPLIT_MANIFEST_PATH,
    TARGET_COLUMN,
)
from ml.features import build_feature_transformer
from ml.preprocessing import load_raw_dataset, preprocess_dataframe
from ml.splitting import load_split_manifest

sns.set_theme(style="whitegrid", context="notebook")


def load_development_dataframe(manifest_path: Path = SPLIT_MANIFEST_PATH) -> pd.DataFrame:
    """Load and clean strictly the development subset defined in split_manifest.json."""
    manifest = load_split_manifest(manifest_path)
    dev_ids = set(manifest["dev_job_ids"])
    test_ids = set(manifest["test_job_ids"])
    if dev_ids.intersection(test_ids):
        raise RuntimeError("Split manifest contains overlapping dev and test job_ids.")

    raw_df = load_raw_dataset()
    raw_dev = raw_df[raw_df["job_id"].isin(dev_ids)].copy()
    if len(raw_dev) != len(dev_ids):
        raise RuntimeError(f"Expected {len(dev_ids)} dev rows, loaded {len(raw_dev)}.")

    return preprocess_dataframe(raw_dev).reset_index(drop=True)


def build_candidate_estimators(random_state: int = RANDOM_SEED) -> dict[str, Callable[[], Any]]:
    """Return factory functions for baseline and candidate classifiers."""
    return {
        "DummyClassifier": lambda: DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": lambda: LogisticRegression(
            class_weight="balanced",
            solver="lbfgs",
            max_iter=1000,
            random_state=random_state,
        ),
        "MultinomialNB": lambda: MultinomialNB(alpha=1.0),
        "LinearSVC": lambda: LinearSVC(
            class_weight="balanced",
            max_iter=3000,
            random_state=random_state,
        ),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=120,
            max_depth=25,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=2,
            random_state=random_state,
        ),
        "VotingClassifier": lambda: VotingClassifier(
            estimators=[
                (
                    "lr",
                    LogisticRegression(
                        class_weight="balanced",
                        solver="lbfgs",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
                ("nb", MultinomialNB(alpha=1.0)),
                (
                    "svc",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(
                            class_weight="balanced",
                            max_iter=3000,
                            random_state=random_state,
                        ),
                        cv=3,
                        method="sigmoid",
                    ),
                ),
            ],
            voting="soft",
            weights=[2, 1, 2],
        ),
    }


def _get_continuous_score(estimator: Any, X_val: Any) -> np.ndarray:
    """Extract continuous positive-class score (probability or decision function)."""
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X_val)
        if proba.shape[1] == 2:
            return proba[:, 1]
        return np.zeros(X_val.shape[0], dtype=float)
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X_val)
    return estimator.predict(X_val).astype(float)


def get_dev_cv_splits(
    dev_df: pd.DataFrame,
    n_splits: int = CV_N_SPLITS,
    random_state: int = RANDOM_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create and verify leakage-free 5-fold StratifiedGroupKFold splits on dev data."""
    y = dev_df[TARGET_COLUMN].to_numpy()
    groups = dev_df["content_group_id"].to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    splits = []
    for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(dev_df, y, groups)):
        tr_groups = set(groups[tr_idx])
        va_groups = set(groups[va_idx])
        overlap = tr_groups.intersection(va_groups)
        if overlap:
            raise RuntimeError(f"Group leakage in CV fold {fold_idx}: {len(overlap)} overlapping groups.")
        splits.append((tr_idx, va_idx))
    return splits


def _plot_cv_comparison(
    rows: list[dict[str, Any]],
    mode: str,
    out_path: Path,
) -> str:
    """Create horizontal bar comparison plot of PR-AUC, ROC-AUC, and F1 for a mode."""
    df_plot = pd.DataFrame([r for r in rows if r["mode"] == mode]).sort_values(
        "average_precision_mean", ascending=True
    )
    fig, ax = plt.subplots(figsize=(10, 5.2))
    y_pos = np.arange(len(df_plot))
    height = 0.25

    ax.barh(y_pos + height, df_plot["average_precision_mean"], height=height,
            xerr=df_plot["average_precision_std"], label="Avg Precision (PR-AUC)", color="#0f766e")
    ax.barh(y_pos, df_plot["roc_auc_mean"], height=height,
            xerr=df_plot["roc_auc_std"], label="ROC-AUC", color="#0284c7")
    ax.barh(y_pos - height, df_plot["fraud_f1_mean"], height=height,
            xerr=df_plot["fraud_f1_std"], label="Fraud F1", color="#f59e0b")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["model"])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("5-Fold StratifiedGroupKFold Score (Mean ± Std)")
    ax.set_title(f"CV Model Comparison — {mode.title()} Scan Mode", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path.name


def _plot_oof_curves(
    oof_df: pd.DataFrame,
    ranked_rows: list[dict[str, Any]],
    out_path: Path,
) -> str:
    """Plot OOF Precision-Recall and ROC curves for Detailed and Quick modes."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    y_true = oof_df["y_true"].to_numpy()
    palette = {
        "LogisticRegression": "#0f766e",
        "LinearSVC": "#0284c7",
        "MultinomialNB": "#7c3aed",
        "RandomForest": "#d97706",
        "VotingClassifier": "#dc2626",
        "DummyClassifier": "#64748b",
    }

    for row_idx, mode in enumerate(["detailed", "quick"]):
        ax_pr = axes[row_idx, 0]
        ax_roc = axes[row_idx, 1]
        mode_models = [r["model"] for r in ranked_rows if r["mode"] == mode]

        for model_name in mode_models:
            col = f"{mode}__{model_name}_score"
            scores = oof_df[col].to_numpy()
            ap = average_precision_score(y_true, scores)
            roc = roc_auc_score(y_true, scores)
            prec, rec, _ = precision_recall_curve(y_true, scores)
            fpr, tpr, _ = roc_curve(y_true, scores)
            color = palette.get(model_name, "#334155")
            ls = "--" if model_name == "DummyClassifier" else "-"

            ax_pr.plot(rec, prec, label=f"{model_name} (AP={ap:.3f})", color=color, linestyle=ls, lw=1.8)
            ax_roc.plot(fpr, tpr, label=f"{model_name} (AUC={roc:.3f})", color=color, linestyle=ls, lw=1.8)

        ax_pr.set_title(f"{mode.title()} Scan — OOF Precision-Recall Curve", fontweight="bold")
        ax_pr.set_xlabel("Recall (Fraudulent Class)")
        ax_pr.set_ylabel("Precision (Fraudulent Class)")
        ax_pr.legend(loc="lower left", fontsize=8.5)

        ax_roc.set_title(f"{mode.title()} Scan — OOF ROC Curve", fontweight="bold")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path.name


def run_cv_benchmark(
    modes: tuple[str, ...] = ("detailed", "quick"),
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run 5-fold StratifiedGroupKFold training and evaluation on development data only.

    Fits the ColumnTransformer strictly on each training fold once per fold and
    evaluates all candidate classifiers on the resulting sparse fold matrices.
    """
    t_start = time.perf_counter()
    dev_df = load_development_dataframe()
    splits = get_dev_cv_splits(dev_df, n_splits=CV_N_SPLITS, random_state=RANDOM_SEED)
    y_all = dev_df[TARGET_COLUMN].to_numpy()

    fold_assignments = np.full(len(dev_df), -1, dtype=int)
    for fold_idx, (_, va_idx) in enumerate(splits):
        fold_assignments[va_idx] = fold_idx

    oof_df = pd.DataFrame({
        "job_id": dev_df["job_id"].to_numpy(),
        "content_group_id": dev_df["content_group_id"].to_numpy(),
        "fold": fold_assignments,
        "y_true": y_all,
    })

    estimators_factory = build_candidate_estimators(random_state=RANDOM_SEED)
    comparison_rows: list[dict[str, Any]] = []

    for mode in modes:
        per_model_folds: dict[str, list[dict[str, float]]] = {m: [] for m in estimators_factory}
        per_model_oof: dict[str, np.ndarray] = {
            m: np.zeros(len(dev_df), dtype=float) for m in estimators_factory
        }

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            X_tr_df = dev_df.iloc[tr_idx]
            y_tr = y_all[tr_idx]
            X_va_df = dev_df.iloc[va_idx]
            y_va = y_all[va_idx]

            # Fit feature pipeline strictly inside training fold (never touching val/test)
            t_feat = time.perf_counter()
            feat_tf = build_feature_transformer(mode=mode)
            X_tr_mat = feat_tf.fit_transform(X_tr_df, y_tr)
            X_va_mat = feat_tf.transform(X_va_df)
            feat_fit_sec = time.perf_counter() - t_feat

            for model_name, make_clf in estimators_factory.items():
                clf = make_clf()
                t0 = time.perf_counter()
                clf.fit(X_tr_mat, y_tr)
                fit_sec = (time.perf_counter() - t0) + feat_fit_sec

                t1 = time.perf_counter()
                y_pred = clf.predict(X_va_mat)
                y_score = _get_continuous_score(clf, X_va_mat)
                pred_sec = time.perf_counter() - t1

                per_model_oof[model_name][va_idx] = y_score
                per_model_folds[model_name].append({
                    "accuracy": accuracy_score(y_va, y_pred),
                    "fraud_precision": precision_score(y_va, y_pred, pos_label=1, zero_division=0),
                    "fraud_recall": recall_score(y_va, y_pred, pos_label=1, zero_division=0),
                    "fraud_f1": f1_score(y_va, y_pred, pos_label=1, zero_division=0),
                    "roc_auc": roc_auc_score(y_va, y_score),
                    "average_precision": average_precision_score(y_va, y_score),
                    "fit_time_sec": fit_sec,
                    "predict_time_sec": pred_sec,
                })

            print(f"[{mode}] fold {fold_idx + 1}/{len(splits)} completed ({time.perf_counter() - t_feat:.1f}s)", flush=True)

        for model_name in estimators_factory:
            oof_scores = per_model_oof[model_name]
            oof_df[f"{mode}__{model_name}_score"] = oof_scores
            fm_df = pd.DataFrame(per_model_folds[model_name])

            row: dict[str, Any] = {
                "mode": mode,
                "model": model_name,
                "oof_average_precision": round(float(average_precision_score(y_all, oof_scores)), 4),
                "oof_roc_auc": round(float(roc_auc_score(y_all, oof_scores)), 4),
            }
            for metric_col in [
                "accuracy", "fraud_precision", "fraud_recall", "fraud_f1",
                "roc_auc", "average_precision", "fit_time_sec", "predict_time_sec",
            ]:
                row[f"{metric_col}_mean"] = round(float(fm_df[metric_col].mean()), 4)
                row[f"{metric_col}_std"] = round(float(fm_df[metric_col].std(ddof=1)), 4)

            comparison_rows.append(row)

    ranked_rows: list[dict[str, Any]] = []
    best_by_mode: dict[str, dict[str, Any]] = {}
    for mode in modes:
        mode_rows = [r for r in comparison_rows if r["mode"] == mode]
        mode_rows.sort(
            key=lambda r: (
                r["average_precision_mean"],
                r["fraud_f1_mean"],
                r["fraud_recall_mean"],
            ),
            reverse=True,
        )
        for rank_idx, r in enumerate(mode_rows, start=1):
            r["rank_in_mode"] = rank_idx
            ranked_rows.append(r)
        best_by_mode[mode] = mode_rows[0]

    total_runtime_sec = round(time.perf_counter() - t_start, 2)

    plots_generated: list[str] = []
    if save_artifacts:
        DEV_CV_FOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(DEV_CV_FOLDS_PATH, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "n_splits": CV_N_SPLITS,
                    "random_state": RANDOM_SEED,
                    "dev_rows": int(len(dev_df)),
                    "fold_counts": {str(k): int(v) for k, v in pd.Series(fold_assignments).value_counts().sort_index().items()},
                    "group_overlap_verified": 0,
                },
                f,
                indent=2,
            )

        oof_df.to_csv(CV_OOF_PATH, index=False)
        pd.DataFrame(ranked_rows).to_csv(CV_COMPARISON_CSV_PATH, index=False)

        for idx, mode in enumerate(modes):
            plot_name = _plot_cv_comparison(
                ranked_rows,
                mode=mode,
                out_path=PLOTS_DIR / f"{7 + idx:02d}_cv_model_comparison_{mode}.png",
            )
            plots_generated.append(plot_name)

        if set(modes) == {"detailed", "quick"}:
            plots_generated.append(
                _plot_oof_curves(
                    oof_df=oof_df,
                    ranked_rows=ranked_rows,
                    out_path=PLOTS_DIR / "09_cv_oof_pr_roc_curves.png",
                )
            )

        payload = {
            "cv_strategy": f"{CV_N_SPLITS}-fold StratifiedGroupKFold",
            "random_state": RANDOM_SEED,
            "dev_rows": int(len(dev_df)),
            "dev_fraud_count": int(y_all.sum()),
            "total_runtime_sec": total_runtime_sec,
            "best_by_mode": best_by_mode,
            "results": ranked_rows,
            "plots": plots_generated,
        }
        with open(CV_COMPARISON_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    else:
        payload = {
            "cv_strategy": f"{CV_N_SPLITS}-fold StratifiedGroupKFold",
            "random_state": RANDOM_SEED,
            "dev_rows": int(len(dev_df)),
            "dev_fraud_count": int(y_all.sum()),
            "total_runtime_sec": total_runtime_sec,
            "best_by_mode": best_by_mode,
            "results": ranked_rows,
            "plots": plots_generated,
        }

    return payload


if __name__ == "__main__":
    result = run_cv_benchmark()
    print(json.dumps({
        "total_runtime_sec": result["total_runtime_sec"],
        "best_by_mode": {
            m: {
                "model": v["model"],
                "ap": v["average_precision_mean"],
                "roc_auc": v["roc_auc_mean"],
                "f1": v["fraud_f1_mean"],
                "recall": v["fraud_recall_mean"],
            }
            for m, v in result["best_by_mode"].items()
        },
    }, indent=2))
