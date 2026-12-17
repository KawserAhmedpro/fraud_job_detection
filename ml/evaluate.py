"""Phase 6: Final model fitting on full dev set, single-shot held-out test evaluation, and artifact persistence."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from ml.config import (
    CV_COMPARISON_JSON_PATH,
    DETAILED_MODEL_PATH,
    EDA_STATS_PATH,
    METRICS_SUMMARY_PATH,
    MODEL_METADATA_PATH,
    MODEL_VERSION,
    PLOTS_DIR,
    QUICK_MODEL_PATH,
    RANDOM_SEED,
    SPLIT_MANIFEST_PATH,
    TARGET_COLUMN,
    TUNING_SUMMARY_PATH,
)
from ml.explain import explain_prediction
from ml.features import build_feature_transformer
from ml.preprocessing import load_raw_dataset, preprocess_dataframe
from ml.splitting import load_split_manifest
from ml.train import load_development_dataframe
from ml.tune import make_base_estimator
from ml.warnings import detect_warning_indicators

sns.set_theme(style="whitegrid", context="notebook")


def load_held_out_test_dataframe(manifest_path: Path = SPLIT_MANIFEST_PATH) -> pd.DataFrame:
    """Load and clean strictly the untouched held-out test subset defined in split_manifest.json."""
    manifest = load_split_manifest(manifest_path)
    dev_ids = set(manifest["dev_job_ids"])
    test_ids = set(manifest["test_job_ids"])
    if dev_ids.intersection(test_ids):
        raise RuntimeError("Split manifest contains overlapping dev and test job_ids.")

    raw_df = load_raw_dataset()
    raw_test = raw_df[raw_df["job_id"].isin(test_ids)].copy()
    if len(raw_test) != len(test_ids):
        raise RuntimeError(f"Expected {len(test_ids)} test rows, loaded {len(raw_test)}.")

    return preprocess_dataframe(raw_test).reset_index(drop=True)


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 80) -> list[dict[str, float]]:
    if len(x) <= max_points:
        idx = np.arange(len(x))
    else:
        idx = np.unique(np.linspace(0, len(x) - 1, max_points, dtype=int))
    return [{"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)} for i in idx]


def _plot_test_roc_pr(test_evals: dict[str, dict[str, Any]], y_test: np.ndarray, out_path: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    colors = {"detailed": "#0f766e", "quick": "#0284c7"}

    for mode, info in test_evals.items():
        probs = info["_probs"]
        fpr, tpr, _ = roc_curve(y_test, probs)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        axes[0].plot(
            fpr, tpr, lw=2.2, color=colors[mode],
            label=f"{mode.title()} ({info['model']}, AUC={info['roc_auc']:.4f})",
        )
        axes[1].plot(
            rec, prec, lw=2.2, color=colors[mode],
            label=f"{mode.title()} ({info['model']}, AP={info['average_precision']:.4f})",
        )

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.5000)")
    axes[0].set_title("Held-Out Test ROC Curve", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    pos_rate = float(y_test.mean())
    axes[1].axhline(pos_rate, color="#64748b", linestyle="--", lw=1, label=f"Prevalence ({pos_rate:.4f})")
    axes[1].set_title("Held-Out Test Precision-Recall Curve", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Recall (Fraudulent Class)")
    axes[1].set_ylabel("Precision (Fraudulent Class)")
    axes[1].legend(loc="lower left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path.name


def _plot_test_confusion_matrices(test_evals: dict[str, dict[str, Any]], out_path: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (mode, info) in zip(axes, test_evals.items()):
        cm = np.asarray(info["confusion_matrix"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Pred Legit (0)", "Pred Fraud (1)"],
            yticklabels=["True Legit (0)", "True Fraud (1)"],
            ax=ax,
        )
        ax.set_title(
            f"{mode.title()} Test Confusion Matrix\n(Thr={info['threshold']:.4f}, F1={info['fraud_f1']:.4f})",
            fontweight="bold",
        )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path.name


def run_phase6_final_evaluation() -> dict[str, Any]:
    """Fit frozen calibrated pipelines on full dev set, evaluate once on held-out test, and persist artifacts."""
    with open(TUNING_SUMMARY_PATH, "r", encoding="utf-8") as f:
        tuning_summary = json.load(f)
    with open(CV_COMPARISON_JSON_PATH, "r", encoding="utf-8") as f:
        cv_comparison = json.load(f)
    with open(EDA_STATS_PATH, "r", encoding="utf-8") as f:
        eda_stats = json.load(f)
    manifest = load_split_manifest()

    dev_df = load_development_dataframe()
    test_df = load_held_out_test_dataframe()

    y_dev = dev_df[TARGET_COLUMN].to_numpy()
    g_dev = dev_df["content_group_id"].to_numpy()
    y_test = test_df[TARGET_COLUMN].to_numpy()

    # 5-fold group-disjoint splits on dev for final Platt calibration
    cal_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    dev_cal_splits = list(cal_sgkf.split(dev_df, y_dev, g_dev))
    for tr_i, va_i in dev_cal_splits:
        if set(g_dev[tr_i]).intersection(set(g_dev[va_i])):
            raise RuntimeError("Group overlap in final dev calibration split.")

    model_paths = {"detailed": DETAILED_MODEL_PATH, "quick": QUICK_MODEL_PATH}
    test_results: dict[str, dict[str, Any]] = {}
    frozen_configs: dict[str, dict[str, Any]] = {}

    for mode in ("detailed", "quick"):
        cal_info = tuning_summary["calibrated_oof_summary"][mode]
        model_name = cal_info["model"]
        c_val = cal_info["C"]
        cw_raw = cal_info["class_weight"]
        cw = None if cw_raw == "none" else cw_raw
        threshold = float(cal_info["threshold_analysis"]["selected_threshold"])

        base_est = make_base_estimator(model_name, c_val=c_val, class_weight=cw)
        pipeline = Pipeline([
            ("features", build_feature_transformer(mode=mode)),
            ("clf", CalibratedClassifierCV(estimator=base_est, method="sigmoid", cv=dev_cal_splits)),
        ])

        t_fit = time.perf_counter()
        pipeline.fit(dev_df, y_dev)
        fit_time_sec = round(time.perf_counter() - t_fit, 3)

        # Persist pipeline
        out_model_path = model_paths[mode]
        out_model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, out_model_path, compress=3)

        # Reload verification
        reloaded = joblib.load(out_model_path)

        # Single-shot held-out test evaluation using reloaded artifact
        t_inf = time.perf_counter()
        probs = reloaded.predict_proba(test_df)[:, 1]
        total_inf_ms = (time.perf_counter() - t_inf) * 1000.0
        per_item_inf_ms = total_inf_ms / len(test_df)

        # Verify in-memory vs reloaded exact match on subset
        in_mem_probs = pipeline.predict_proba(test_df.iloc[:50])[:, 1]
        max_reload_diff = float(np.max(np.abs(in_mem_probs - probs[:50])))
        if max_reload_diff > 1e-12:
            raise RuntimeError(f"Reloaded model mismatch ({max_reload_diff}) for mode={mode}")

        y_pred = (probs >= threshold).astype(int)
        cm = confusion_matrix(y_test, y_pred).tolist()
        cls_rep = classification_report(
            y_test, y_pred, target_names=["legitimate", "fraudulent"], output_dict=True, zero_division=0
        )

        fpr, tpr, _ = roc_curve(y_test, probs)
        prec_c, rec_c, _ = precision_recall_curve(y_test, probs)
        prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=10, strategy="uniform")

        n_features = len(reloaded.named_steps["features"].get_feature_names_out())

        frozen_configs[mode] = {
            "mode": mode,
            "model": model_name,
            "hyperparameters": {"C": c_val, "class_weight": cw_raw},
            "calibration": "sigmoid (5-fold StratifiedGroupKFold on dev)",
            "selected_threshold": threshold,
            "threshold_strategy": cal_info["threshold_analysis"]["selected_strategy"],
            "threshold_rationale": cal_info["threshold_analysis"]["rationale"],
            "feature_count": int(n_features),
            "fit_time_sec": fit_time_sec,
            "artifact_path": str(out_model_path.relative_to(out_model_path.parent.parent)).replace("\\", "/"),
            "max_reload_diff": max_reload_diff,
        }

        test_results[mode] = {
            "mode": mode,
            "model": model_name,
            "threshold": threshold,
            "test_rows": int(len(test_df)),
            "test_fraud_count": int(y_test.sum()),
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "fraud_precision": round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
            "fraud_recall": round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
            "fraud_f1": round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "average_precision": round(float(average_precision_score(y_test, probs)), 4),
            "brier_score": round(float(brier_score_loss(y_test, probs)), 5),
            "confusion_matrix": cm,
            "classification_report": cls_rep,
            "inference_total_ms": round(total_inf_ms, 2),
            "inference_per_posting_ms": round(per_item_inf_ms, 4),
            "roc_curve": _downsample_curve(fpr, tpr),
            "pr_curve": _downsample_curve(rec_c, prec_c),
            "calibration_curve": {
                "prob_pred": [round(float(v), 4) for v in prob_pred],
                "prob_true": [round(float(v), 4) for v in prob_true],
            },
            "_probs": probs,
        }

    # Plots
    roc_pr_plot = _plot_test_roc_pr(test_results, y_test, PLOTS_DIR / "12_test_roc_and_pr_curves.png")
    cm_plot = _plot_test_confusion_matrices(test_results, PLOTS_DIR / "13_test_confusion_matrices.png")

    # Strip temporary _probs before JSON serialization
    clean_test_results = {
        m: {k: v for k, v in d.items() if k != "_probs"}
        for m, d in test_results.items()
    }

    # Smoke-test unseen realistic inference + explainability + warnings
    unseen_scam = {
        "title": "Remote Data Entry Clerk - Immediate Start",
        "description": (
            "Earn $600 daily working from home! No experience required. "
            "Apply immediately via WhatsApp or email fastpay@gmail.com. "
            "A refundable $45 registration fee is required for training materials."
        ),
    }
    unseen_legit = {
        "title": "Senior Backend Software Engineer",
        "company_profile": (
            "Acme Cloud Systems builds distributed observability tools for enterprise engineering teams "
            "across North America and Europe."
        ),
        "description": (
            "We are looking for a Senior Backend Software Engineer to design, build, and maintain "
            "high-throughput Python and Go microservices, PostgreSQL schemas, and CI/CD pipelines."
        ),
        "requirements": "5+ years of production backend experience, SQL, Docker, Kubernetes, and unit testing.",
        "benefits": "Competitive salary, health/dental coverage, 401k matching, and flexible hybrid schedule.",
        "location": "US, NY, New York",
        "employment_type": "Full-time",
        "required_experience": "Mid-Senior level",
        "required_education": "Bachelor's Degree",
        "industry": "Computer Software",
        "function": "Engineering",
        "telecommuting": 0,
        "has_company_logo": 1,
        "has_questions": 1,
    }

    quick_pipe = joblib.load(QUICK_MODEL_PATH)
    detailed_pipe = joblib.load(DETAILED_MODEL_PATH)
    smoke_checks = {
        "quick_unseen_scam": {
            "explain": explain_prediction(quick_pipe, unseen_scam, mode="quick", display_text=unseen_scam["description"]),
            "warnings": detect_warning_indicators(unseen_scam, mode="quick"),
        },
        "detailed_unseen_legit": {
            "explain": explain_prediction(detailed_pipe, unseen_legit, mode="detailed", display_text=unseen_legit["description"]),
            "warnings": detect_warning_indicators(unseen_legit, mode="detailed"),
        },
    }

    metadata_payload = {
        "model_version": MODEL_VERSION,
        "random_state": RANDOM_SEED,
        "dataset": eda_stats["dataset"],
        "split": {
            "dev_rows": manifest["dev_rows"],
            "test_rows": manifest["test_rows"],
            "dev_fraud_rate": manifest["dev_fraud_rate"],
            "test_fraud_rate": manifest["test_fraud_rate"],
            "group_overlap_count": manifest["group_overlap_count"],
        },
        "risk_levels": {
            "low_max_prob": 0.25,
            "moderate_max_prob": "selected_threshold",
            "note": "Scores represent Platt-calibrated model probabilities on EMSCAD-trained classifiers, not legal proof of employer fraud.",
        },
        "models": frozen_configs,
    }

    metrics_payload = {
        "model_version": MODEL_VERSION,
        "dataset": eda_stats["dataset"],
        "split": metadata_payload["split"],
        "validation_cv_comparison": cv_comparison["results"],
        "validation_tuning_before_after": tuning_summary["before_after_validation"],
        "validation_calibrated_oof": tuning_summary["calibrated_oof_summary"],
        "held_out_test_evaluation": clean_test_results,
        "plots": {
            "eda": eda_stats["generated_plots"],
            "cv": cv_comparison["plots"],
            "tuning": tuning_summary["plots"],
            "test": [roc_pr_plot, cm_plot],
        },
    }

    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata_payload, f, indent=2)
    with open(METRICS_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return {
        "metadata": metadata_payload,
        "test_results": clean_test_results,
        "smoke_checks": smoke_checks,
    }


if __name__ == "__main__":
    out = run_phase6_final_evaluation()
    print(json.dumps({
        m: {
            "model": d["model"],
            "threshold": d["threshold"],
            "ap": d["average_precision"],
            "roc_auc": d["roc_auc"],
            "f1": d["fraud_f1"],
            "precision": d["fraud_precision"],
            "recall": d["fraud_recall"],
            "cm": d["confusion_matrix"],
        }
        for m, d in out["test_results"].items()
    }, indent=2))
