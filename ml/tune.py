"""Phase 5: Hyperparameter tuning, group-disjoint sigmoid calibration, and threshold optimization."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

from ml.config import (
    CALIBRATION_OOF_PATH,
    CV_N_SPLITS,
    PLOTS_DIR,
    RANDOM_SEED,
    TARGET_COLUMN,
    TUNING_RESULTS_CSV_PATH,
    TUNING_SUMMARY_PATH,
)
from ml.features import build_feature_transformer
from ml.train import get_dev_cv_splits, load_development_dataframe

sns.set_theme(style="whitegrid", context="notebook")

C_GRID = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
CLASS_WEIGHT_GRID = [None, "balanced"]
TUNED_MODEL_FAMILIES = ("LinearSVC", "LogisticRegression")


def make_base_estimator(
    model_name: str,
    c_val: float,
    class_weight: str | None,
    random_state: int = RANDOM_SEED,
):
    """Instantiate a linear classifier with the specified configuration."""
    if model_name == "LinearSVC":
        return LinearSVC(
            C=c_val,
            class_weight=class_weight,
            max_iter=4000,
            random_state=random_state,
        )
    if model_name == "LogisticRegression":
        return LogisticRegression(
            C=c_val,
            class_weight=class_weight,
            solver="lbfgs",
            max_iter=1500,
            random_state=random_state,
        )
    raise ValueError(f"Unsupported model family for tuning: {model_name!r}")


def _continuous_score(clf: Any, X_mat: Any) -> np.ndarray:
    if hasattr(clf, "decision_function"):
        return clf.decision_function(X_mat)
    return clf.predict_proba(X_mat)[:, 1]


def _evaluate_at_threshold(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (probs >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "fraud_precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "fraud_recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "fraud_f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "predicted_positives": int(y_pred.sum()),
    }


def analyze_thresholds(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Compare default (0.5), max-F1, and max-recall with precision >= 0.85 on OOF probabilities."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    # precision_recall_curve returns len(thresholds) = len(precisions) - 1
    p_arr = precisions[:-1]
    r_arr = recalls[:-1]
    t_arr = thresholds

    f1_arr = np.where((p_arr + r_arr) > 0, 2.0 * p_arr * r_arr / (p_arr + r_arr), 0.0)
    best_f1_idx = int(np.argmax(f1_arr))
    max_f1_thr = float(t_arr[best_f1_idx])

    feasible_mask = p_arr >= 0.85
    feasible = bool(np.any(feasible_mask))
    if feasible:
        cand_indices = np.where(feasible_mask)[0]
        # Maximize recall, break ties by F1
        best_prec_idx = int(cand_indices[np.argmax(r_arr[cand_indices] + 1e-6 * f1_arr[cand_indices])])
        prec_085_thr = float(t_arr[best_prec_idx])
        prec_085_eval = _evaluate_at_threshold(y_true, probs, prec_085_thr)
    else:
        prec_085_eval = None

    default_eval = _evaluate_at_threshold(y_true, probs, 0.50)
    max_f1_eval = _evaluate_at_threshold(y_true, probs, max_f1_thr)

    # Justified selection: choose max_f1 if precision >= 0.85 or if precision@0.85 drops F1 heavily;
    # otherwise prefer max_recall_prec_085 when it preserves high F1 (>= max_f1 - 0.02) and boosts precision >= 0.85.
    if prec_085_eval is not None and prec_085_eval["fraud_f1"] >= (max_f1_eval["fraud_f1"] - 0.02):
        selected_strategy = "max_recall_prec_085"
        selected_eval = prec_085_eval
        rationale = (
            f"Maximizes fraud recall ({prec_085_eval['fraud_recall']:.4f}) while maintaining "
            f"precision >= 0.85 ({prec_085_eval['fraud_precision']:.4f}) and near-peak F1 ({prec_085_eval['fraud_f1']:.4f})."
        )
    else:
        selected_strategy = "max_f1"
        selected_eval = max_f1_eval
        rationale = (
            f"Maximizes out-of-fold fraudulent-class F1 ({max_f1_eval['fraud_f1']:.4f}) with "
            f"precision={max_f1_eval['fraud_precision']:.4f} and recall={max_f1_eval['fraud_recall']:.4f}."
        )

    # Dense grid for frontend threshold tradeoff visualization
    curve_grid = []
    for thr in np.linspace(0.05, 0.95, 37):
        curve_grid.append(_evaluate_at_threshold(y_true, probs, float(thr)))

    return {
        "default_050": default_eval,
        "max_f1": max_f1_eval,
        "max_recall_prec_085": prec_085_eval,
        "prec_085_feasible": feasible,
        "selected_strategy": selected_strategy,
        "selected_threshold": selected_eval["threshold"],
        "selected_metrics": selected_eval,
        "rationale": rationale,
        "threshold_tradeoff_curve": curve_grid,
    }


def _plot_calibration_curves(
    cal_data: dict[str, dict[str, Any]],
    out_path: Path,
) -> str:
    """Plot reliability curves for calibrated OOF probabilities (Detailed & Quick)."""
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    colors = {"detailed": "#0f766e", "quick": "#0284c7"}
    for mode, info in cal_data.items():
        prob_true = info["reliability_curve"]["prob_true"]
        prob_pred = info["reliability_curve"]["prob_pred"]
        brier = info["brier_score"]
        ax.plot(
            prob_pred,
            prob_true,
            marker="o",
            lw=2,
            color=colors.get(mode, "#334155"),
            label=f"{mode.title()} ({info['model']}, Brier={brier:.4f})",
        )
    ax.set_title("OOF Sigmoid Calibration Reliability Curves (Dev Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Mean Predicted Fraud Probability")
    ax.set_ylabel("Observed Fraction of Positives")
    ax.legend(loc="upper left")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path.name


def _plot_threshold_tradeoffs(
    cal_data: dict[str, dict[str, Any]],
    out_path: Path,
) -> str:
    """Plot Precision, Recall, and F1 vs. decision threshold on calibrated OOF scores."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (mode, info) in zip(axes, cal_data.items()):
        df_c = pd.DataFrame(info["threshold_analysis"]["threshold_tradeoff_curve"])
        sel_thr = info["threshold_analysis"]["selected_threshold"]

        ax.plot(df_c["threshold"], df_c["fraud_precision"], label="Precision", color="#0284c7", lw=2)
        ax.plot(df_c["threshold"], df_c["fraud_recall"], label="Recall", color="#dc2626", lw=2)
        ax.plot(df_c["threshold"], df_c["fraud_f1"], label="F1-Score", color="#0f766e", lw=2.2)
        ax.axvline(sel_thr, color="#f59e0b", linestyle="--", lw=1.8, label=f"Selected ({sel_thr:.3f})")
        ax.axvline(0.50, color="#64748b", linestyle=":", lw=1.3, label="Default (0.500)")

        ax.set_title(f"{mode.title()} Scan — Threshold Tradeoff (OOF Dev)", fontweight="bold")
        ax.set_xlabel("Decision Threshold (Calibrated Probability)")
        ax.set_ylabel("Score (Fraudulent Class)")
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path.name


def run_phase5_tuning(save_artifacts: bool = True) -> dict[str, Any]:
    """Run leakage-free hyperparameter tuning, inner-grouped sigmoid calibration, and threshold optimization."""
    t_start = time.perf_counter()
    dev_df = load_development_dataframe()
    outer_splits = get_dev_cv_splits(dev_df, n_splits=CV_N_SPLITS, random_state=RANDOM_SEED)
    y_all = dev_df[TARGET_COLUMN].to_numpy()
    groups_all = dev_df["content_group_id"].to_numpy()

    fold_assignments = np.full(len(dev_df), -1, dtype=int)
    for fold_idx, (_, va_idx) in enumerate(outer_splits):
        fold_assignments[va_idx] = fold_idx

    all_tuning_rows: list[dict[str, Any]] = []
    best_per_mode: dict[str, dict[str, Any]] = {}
    before_after: dict[str, dict[str, Any]] = {}
    calibrated_summary: dict[str, dict[str, Any]] = {}

    oof_cal_df = pd.DataFrame({
        "job_id": dev_df["job_id"].to_numpy(),
        "content_group_id": groups_all,
        "fold": fold_assignments,
        "y_true": y_all,
    })

    for mode in ("detailed", "quick"):
        print(f"[Phase 5] Caching fold-specific sparse features for mode={mode}...", flush=True)
        cached_folds: list[dict[str, Any]] = []
        for fold_idx, (tr_idx, va_idx) in enumerate(outer_splits):
            tf = build_feature_transformer(mode=mode)
            X_tr_mat = tf.fit_transform(dev_df.iloc[tr_idx], y_all[tr_idx])
            X_va_mat = tf.transform(dev_df.iloc[va_idx])
            cached_folds.append({
                "fold_idx": fold_idx,
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "X_tr": X_tr_mat,
                "y_tr": y_all[tr_idx],
                "g_tr": groups_all[tr_idx],
                "X_va": X_va_mat,
                "y_va": y_all[va_idx],
            })

        mode_rows: list[dict[str, Any]] = []
        for model_name in TUNED_MODEL_FAMILIES:
            for c_val in C_GRID:
                for cw in CLASS_WEIGHT_GRID:
                    fold_stats = []
                    for fc in cached_folds:
                        clf = make_base_estimator(model_name, c_val=c_val, class_weight=cw)
                        t0 = time.perf_counter()
                        clf.fit(fc["X_tr"], fc["y_tr"])
                        fit_sec = time.perf_counter() - t0

                        y_pred = clf.predict(fc["X_va"])
                        y_score = _continuous_score(clf, fc["X_va"])
                        fold_stats.append({
                            "accuracy": accuracy_score(fc["y_va"], y_pred),
                            "fraud_precision": precision_score(fc["y_va"], y_pred, pos_label=1, zero_division=0),
                            "fraud_recall": recall_score(fc["y_va"], y_pred, pos_label=1, zero_division=0),
                            "fraud_f1": f1_score(fc["y_va"], y_pred, pos_label=1, zero_division=0),
                            "roc_auc": roc_auc_score(fc["y_va"], y_score),
                            "average_precision": average_precision_score(fc["y_va"], y_score),
                            "fit_time_sec": fit_sec,
                        })

                    fs_df = pd.DataFrame(fold_stats)
                    is_baseline = (c_val == 1.0 and cw == "balanced")
                    row = {
                        "mode": mode,
                        "model": model_name,
                        "C": c_val,
                        "class_weight": cw if cw is not None else "none",
                        "is_phase4_baseline": is_baseline,
                        "average_precision_mean": round(float(fs_df["average_precision"].mean()), 4),
                        "average_precision_std": round(float(fs_df["average_precision"].std(ddof=1)), 4),
                        "roc_auc_mean": round(float(fs_df["roc_auc"].mean()), 4),
                        "roc_auc_std": round(float(fs_df["roc_auc"].std(ddof=1)), 4),
                        "fraud_f1_mean": round(float(fs_df["fraud_f1"].mean()), 4),
                        "fraud_f1_std": round(float(fs_df["fraud_f1"].std(ddof=1)), 4),
                        "fraud_precision_mean": round(float(fs_df["fraud_precision"].mean()), 4),
                        "fraud_recall_mean": round(float(fs_df["fraud_recall"].mean()), 4),
                        "accuracy_mean": round(float(fs_df["accuracy"].mean()), 4),
                        "fit_time_sec_mean": round(float(fs_df["fit_time_sec"].mean()), 4),
                    }
                    mode_rows.append(row)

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
        all_tuning_rows.extend(mode_rows)

        winner = mode_rows[0]
        best_per_mode[mode] = winner

        # Baseline before/after comparison for winning family + Phase 4 #1 LinearSVC baseline
        phase4_baseline_row = next(
            r for r in mode_rows
            if r["model"] == "LinearSVC" and r["is_phase4_baseline"]
        )
        before_after[mode] = {
            "before_phase4_default": phase4_baseline_row,
            "after_phase5_tuned": winner,
        }

        # Honest outer OOF sigmoid calibration using inner group-disjoint 3-fold splits
        winner_cw = None if winner["class_weight"] == "none" else winner["class_weight"]
        oof_cal_probs = np.zeros(len(dev_df), dtype=float)
        inner_sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)

        for fc in cached_folds:
            inner_splits = list(inner_sgkf.split(fc["X_tr"], fc["y_tr"], fc["g_tr"]))
            # Verify zero inner group overlap
            for in_tr, in_va in inner_splits:
                if set(fc["g_tr"][in_tr]).intersection(set(fc["g_tr"][in_va])):
                    raise RuntimeError("Group overlap detected in inner calibration fold.")

            base_est = make_base_estimator(winner["model"], c_val=winner["C"], class_weight=winner_cw)
            cal_clf = CalibratedClassifierCV(
                estimator=base_est,
                method="sigmoid",
                cv=inner_splits,
            )
            cal_clf.fit(fc["X_tr"], fc["y_tr"])
            oof_cal_probs[fc["va_idx"]] = cal_clf.predict_proba(fc["X_va"])[:, 1]

        oof_cal_df[f"{mode}__calibrated_prob"] = oof_cal_probs

        brier = float(brier_score_loss(y_all, oof_cal_probs))
        prob_true, prob_pred = calibration_curve(y_all, oof_cal_probs, n_bins=10, strategy="uniform")
        thr_analysis = analyze_thresholds(y_all, oof_cal_probs)

        calibrated_summary[mode] = {
            "model": winner["model"],
            "C": winner["C"],
            "class_weight": winner["class_weight"],
            "oof_average_precision": round(float(average_precision_score(y_all, oof_cal_probs)), 4),
            "oof_roc_auc": round(float(roc_auc_score(y_all, oof_cal_probs)), 4),
            "brier_score": round(brier, 5),
            "reliability_curve": {
                "prob_true": [round(float(v), 4) for v in prob_true],
                "prob_pred": [round(float(v), 4) for v in prob_pred],
            },
            "threshold_analysis": thr_analysis,
        }
        print(
            f"[Phase 5] {mode}: best={winner['model']} C={winner['C']} cw={winner['class_weight']} "
            f"CV_AP={winner['average_precision_mean']:.4f} Brier={brier:.5f} "
            f"SelectedThr={thr_analysis['selected_threshold']:.4f}",
            flush=True,
        )

    runtime_sec = round(time.perf_counter() - t_start, 2)
    plots_generated: list[str] = []

    if save_artifacts:
        plots_generated.append(
            _plot_calibration_curves(
                calibrated_summary,
                out_path=PLOTS_DIR / "10_calibration_reliability_curves.png",
            )
        )
        plots_generated.append(
            _plot_threshold_tradeoffs(
                calibrated_summary,
                out_path=PLOTS_DIR / "11_threshold_tradeoff_curves.png",
            )
        )
        oof_cal_df.to_csv(CALIBRATION_OOF_PATH, index=False)
        pd.DataFrame(all_tuning_rows).to_csv(TUNING_RESULTS_CSV_PATH, index=False)

        payload = {
            "cv_strategy": f"{CV_N_SPLITS}-fold StratifiedGroupKFold (outer) + 3-fold StratifiedGroupKFold (inner sigmoid calibration)",
            "random_state": RANDOM_SEED,
            "runtime_sec": runtime_sec,
            "grid": {"models": list(TUNED_MODEL_FAMILIES), "C": C_GRID, "class_weight": ["none", "balanced"]},
            "before_after_validation": before_after,
            "best_per_mode": best_per_mode,
            "calibrated_oof_summary": calibrated_summary,
            "plots": plots_generated,
        }
        TUNING_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(TUNING_SUMMARY_PATH, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    else:
        payload = {
            "runtime_sec": runtime_sec,
            "before_after_validation": before_after,
            "best_per_mode": best_per_mode,
            "calibrated_oof_summary": calibrated_summary,
            "plots": plots_generated,
        }

    return payload


if __name__ == "__main__":
    res = run_phase5_tuning()
    print("Phase 5 runtime_sec:", res["runtime_sec"])
