"""Exploratory Data Analysis (EDA) on development data only and artifact generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer

from ml.config import (
    BINARY_COLUMNS,
    CATEGORICAL_COLUMNS,
    EDA_STATS_PATH,
    PLOTS_DIR,
    RANDOM_SEED,
    TARGET_COLUMN,
    TEXT_COLUMNS,
)
from ml.preprocessing import load_raw_dataset, preprocess_dataframe
from ml.splitting import (
    analyze_duplicates,
    create_grouped_stratified_split,
    save_split_manifest,
)

sns.set_theme(style="whitegrid", context="notebook")


def _top_ngrams(texts: pd.Series, ngram_range: tuple[int, int], top_k: int = 15) -> list[dict[str, Any]]:
    """Compute top frequent n-grams using CountVectorizer (no TF-IDF fitting)."""
    vec = CountVectorizer(
        ngram_range=ngram_range,
        stop_words="english",
        min_df=3,
        max_features=5000,
    )
    mat = vec.fit_transform(texts.fillna(""))
    counts = np.asarray(mat.sum(axis=0)).ravel()
    vocab = vec.get_feature_names_out()
    top_idx = np.argsort(counts)[::-1][:top_k]
    return [
        {"term": str(vocab[i]), "count": int(counts[i])}
        for i in top_idx
    ]


def _compute_text_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute non-learned text length and structural features for EDA."""
    out = pd.DataFrame(index=df.index)
    out["desc_char_len"] = df["description"].str.len()
    out["desc_word_count"] = df["description"].str.split().str.len()
    out["combined_char_len"] = df["combined_text"].str.len()
    out["combined_word_count"] = df["combined_text"].str.split().str.len()
    out["title_word_count"] = df["title"].str.split().str.len()
    out["company_profile_missing"] = df["company_profile_missing"]
    out["requirements_missing"] = df["requirements_missing"]
    out["benefits_missing"] = df["benefits_missing"]
    out["salary_range_missing"] = df["salary_range_missing"]
    out["telecommuting"] = df["telecommuting"]
    out["has_company_logo"] = df["has_company_logo"]
    out["has_questions"] = df["has_questions"]
    out["fraudulent"] = df[TARGET_COLUMN]
    return out


def _generate_plots(
    raw_dev: pd.DataFrame,
    dev_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    top_legit_unigrams: list[dict[str, Any]],
    top_fraud_unigrams: list[dict[str, Any]],
    top_fraud_bigrams: list[dict[str, Any]],
    plots_dir: Path,
) -> list[str]:
    """Generate high-resolution labeled EDA charts from development data only."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # 1. Target distribution (dev set)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = dev_df[TARGET_COLUMN].value_counts().sort_index()
    bars = ax.bar(
        ["Legitimate (0)", "Fraudulent (1)"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=["#0f766e", "#dc2626"],
        width=0.55,
    )
    ax.set_title("Development Set Class Distribution (EMSCAD)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Job Postings")
    for bar in bars:
        h = bar.get_height()
        pct = 100.0 * h / len(dev_df)
        ax.annotate(f"{int(h):,}\n({pct:.2f}%)", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    p1 = plots_dir / "01_target_distribution.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    generated.append(p1.name)

    # 2. Missing value percentage & fraud rate when missing vs present
    miss_cols = [
        "salary_range", "department", "required_education", "benefits",
        "required_experience", "function", "industry", "employment_type",
        "company_profile", "requirements", "location",
    ]
    miss_pct = [(c, 100.0 * raw_dev[c].isna().mean()) for c in miss_cols]
    miss_df = pd.DataFrame(miss_pct, columns=["column", "missing_pct"]).sort_values("missing_pct")
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.barh(miss_df["column"], miss_df["missing_pct"], color="#334155")
    ax.set_title("Missing Value Rate by Column (Development Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Missing Percentage (%)")
    for idx, val in enumerate(miss_df["missing_pct"]):
        ax.text(val + 1.0, idx, f"{val:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, 100)
    fig.tight_layout()
    p2 = plots_dir / "02_missing_values.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    generated.append(p2.name)

    # 3. Description word count comparison (genuine vs fraudulent)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    plot_df = stats_df.copy()
    plot_df["Class"] = plot_df["fraudulent"].map({0: "Legitimate", 1: "Fraudulent"})
    clipped = plot_df[plot_df["desc_word_count"] <= plot_df["desc_word_count"].quantile(0.98)]
    sns.histplot(
        data=clipped, x="desc_word_count", hue="Class",
        stat="density", common_norm=False, bins=35,
        palette={"Legitimate": "#0f766e", "Fraudulent": "#dc2626"},
        alpha=0.5, ax=axes[0],
    )
    axes[0].set_title("Description Word Count Density (<=98th pct)", fontweight="bold")
    axes[0].set_xlabel("Description Word Count")

    sns.boxplot(
        data=clipped, x="Class", y="combined_word_count", hue="Class",
        palette={"Legitimate": "#0f766e", "Fraudulent": "#dc2626"},
        legend=False, ax=axes[1],
    )
    axes[1].set_title("Combined Text Word Count by Class", fontweight="bold")
    axes[1].set_ylabel("Total Words Across Text Fields")
    fig.tight_layout()
    p3 = plots_dir / "03_text_length_comparison.png"
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    generated.append(p3.name)

    # 4. Categorical & metadata availability vs fraud rate
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    emp_rates = dev_df.groupby("employment_type")[TARGET_COLUMN].agg(["mean", "count"]).sort_values("mean")
    axes[0, 0].barh(emp_rates.index, emp_rates["mean"] * 100, color="#0284c7")
    axes[0, 0].set_title("Fraud Rate (%) by Employment Type", fontweight="bold")
    axes[0, 0].set_xlabel("Fraud Rate (%)")

    exp_rates = dev_df.groupby("required_experience")[TARGET_COLUMN].agg(["mean", "count"]).sort_values("mean")
    axes[0, 1].barh(exp_rates.index, exp_rates["mean"] * 100, color="#0284c7")
    axes[0, 1].set_title("Fraud Rate (%) by Required Experience", fontweight="bold")
    axes[0, 1].set_xlabel("Fraud Rate (%)")

    avail_labels = [
        ("Company Profile\nMissing", dev_df["company_profile_missing"] == 1),
        ("Company Profile\nPresent", dev_df["company_profile_missing"] == 0),
        ("Salary Range\nMissing", dev_df["salary_range_missing"] == 1),
        ("Salary Range\nPresent", dev_df["salary_range_missing"] == 0),
    ]
    avail_vals = [100.0 * dev_df.loc[mask, TARGET_COLUMN].mean() for _, mask in avail_labels]
    axes[1, 0].bar([lbl for lbl, _ in avail_labels], avail_vals, color=["#dc2626", "#0f766e", "#f59e0b", "#0284c7"])
    axes[1, 0].set_title("Fraud Rate (%) by Text/Salary Availability", fontweight="bold")
    axes[1, 0].set_ylabel("Fraud Rate (%)")

    bin_labels = [
        ("No Logo (0)", dev_df["has_company_logo"] == 0),
        ("Has Logo (1)", dev_df["has_company_logo"] == 1),
        ("No Questions (0)", dev_df["has_questions"] == 0),
        ("Has Questions (1)", dev_df["has_questions"] == 1),
        ("Telecommute (1)", dev_df["telecommuting"] == 1),
    ]
    bin_vals = [100.0 * dev_df.loc[mask, TARGET_COLUMN].mean() for _, mask in bin_labels]
    axes[1, 1].bar([lbl for lbl, _ in bin_labels], bin_vals, color=["#dc2626", "#0f766e", "#64748b", "#0284c7", "#f59e0b"])
    axes[1, 1].set_title("Fraud Rate (%) by Binary Metadata Flags", fontweight="bold")
    axes[1, 1].set_ylabel("Fraud Rate (%)")
    axes[1, 1].tick_params(axis="x", rotation=15)

    fig.tight_layout()
    p4 = plots_dir / "04_categorical_and_metadata_fraud_rates.png"
    fig.savefig(p4, dpi=200)
    plt.close(fig)
    generated.append(p4.name)

    # 5. Top n-grams comparison (Legitimate vs Fraudulent unigrams + Fraudulent bigrams)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    leg_df = pd.DataFrame(top_legit_unigrams[:12]).iloc[::-1]
    frd_df = pd.DataFrame(top_fraud_unigrams[:12]).iloc[::-1]
    big_df = pd.DataFrame(top_fraud_bigrams[:12]).iloc[::-1]

    axes[0].barh(leg_df["term"], leg_df["count"], color="#0f766e")
    axes[0].set_title("Top Unigrams: Legitimate", fontweight="bold")
    axes[0].set_xlabel("Frequency")

    axes[1].barh(frd_df["term"], frd_df["count"], color="#dc2626")
    axes[1].set_title("Top Unigrams: Fraudulent", fontweight="bold")
    axes[1].set_xlabel("Frequency")

    axes[2].barh(big_df["term"], big_df["count"], color="#b91c1c")
    axes[2].set_title("Top Bigrams: Fraudulent", fontweight="bold")
    axes[2].set_xlabel("Frequency")

    fig.tight_layout()
    p5 = plots_dir / "05_top_ngrams_comparison.png"
    fig.savefig(p5, dpi=200)
    plt.close(fig)
    generated.append(p5.name)

    # 6. Correlation heatmap (numerical + binary + missing indicators)
    corr_cols = [
        "desc_word_count", "combined_word_count", "title_word_count",
        "company_profile_missing", "requirements_missing", "benefits_missing",
        "salary_range_missing", "telecommuting", "has_company_logo",
        "has_questions", "fraudulent",
    ]
    corr = stats_df[corr_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, linewidths=0.5, ax=ax)
    ax.set_title("Feature Correlation Matrix (Development Set)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p6 = plots_dir / "06_numerical_correlation_heatmap.png"
    fig.savefig(p6, dpi=200)
    plt.close(fig)
    generated.append(p6.name)

    return generated


def run_eda_pipeline() -> dict[str, Any]:
    """Run deterministic cleaning, leakage-safe split, and dev-only EDA."""
    raw_df = load_raw_dataset()
    clean_df = preprocess_dataframe(raw_df)

    dup_stats = analyze_duplicates(clean_df)
    dev_df, test_df, split_manifest = create_grouped_stratified_split(
        clean_df, random_state=RANDOM_SEED
    )
    save_split_manifest(split_manifest)

    # Restrict all EDA strictly to development split
    raw_dev = raw_df.loc[dev_df.index]
    stats_df = _compute_text_stats(dev_df)

    missing_summary = {}
    for col in raw_dev.columns:
        if col in {TARGET_COLUMN, "job_id"}:
            continue
        miss_count = int(raw_dev[col].isna().sum())
        missing_summary[col] = {
            "missing_count": miss_count,
            "missing_pct": round(100.0 * miss_count / len(raw_dev), 2),
        }

    text_length_summary = {}
    for label_val, label_name in [(0, "legitimate"), (1, "fraudulent")]:
        sub = stats_df[stats_df["fraudulent"] == label_val]
        text_length_summary[label_name] = {
            "count": int(len(sub)),
            "desc_word_mean": round(float(sub["desc_word_count"].mean()), 2),
            "desc_word_median": round(float(sub["desc_word_count"].median()), 2),
            "combined_word_mean": round(float(sub["combined_word_count"].mean()), 2),
            "combined_word_median": round(float(sub["combined_word_count"].median()), 2),
        }

    categorical_summary = {}
    for col in CATEGORICAL_COLUMNS:
        grp = dev_df.groupby(col)[TARGET_COLUMN].agg(["count", "mean"]).sort_values("count", ascending=False)
        categorical_summary[col] = [
            {
                "value": str(idx),
                "count": int(row["count"]),
                "fraud_rate_pct": round(100.0 * float(row["mean"]), 2),
            }
            for idx, row in grp.head(10).iterrows()
        ]

    binary_summary = {}
    for col in BINARY_COLUMNS + ["company_profile_missing", "salary_range_missing"]:
        grp = dev_df.groupby(col)[TARGET_COLUMN].agg(["count", "mean"])
        binary_summary[col] = {
            str(int(idx)): {
                "count": int(row["count"]),
                "fraud_rate_pct": round(100.0 * float(row["mean"]), 2),
            }
            for idx, row in grp.iterrows()
        }

    legit_texts = dev_df.loc[dev_df[TARGET_COLUMN] == 0, "combined_text"]
    fraud_texts = dev_df.loc[dev_df[TARGET_COLUMN] == 1, "combined_text"]

    top_legit_unigrams = _top_ngrams(legit_texts, (1, 1), top_k=15)
    top_fraud_unigrams = _top_ngrams(fraud_texts, (1, 1), top_k=15)
    top_fraud_bigrams = _top_ngrams(fraud_texts, (2, 2), top_k=15)

    corr_with_target = (
        stats_df.corr(numeric_only=True)["fraudulent"]
        .drop("fraudulent")
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    target_correlations = {
        str(k): round(float(v), 4) for k, v in corr_with_target.items()
    }

    plots = _generate_plots(
        raw_dev=raw_dev,
        dev_df=dev_df,
        stats_df=stats_df,
        top_legit_unigrams=top_legit_unigrams,
        top_fraud_unigrams=top_fraud_unigrams,
        top_fraud_bigrams=top_fraud_bigrams,
        plots_dir=PLOTS_DIR,
    )

    eda_stats = {
        "dataset": {
            "total_rows": int(len(raw_df)),
            "total_columns": int(raw_df.shape[1]),
            "raw_target_counts": {
                "0": int((raw_df[TARGET_COLUMN] == 0).sum()),
                "1": int((raw_df[TARGET_COLUMN] == 1).sum()),
            },
            "fraud_rate_pct": round(100.0 * float(raw_df[TARGET_COLUMN].mean()), 2),
            "imbalance_ratio": round(
                float((raw_df[TARGET_COLUMN] == 0).sum() / (raw_df[TARGET_COLUMN] == 1).sum()), 2
            ),
        },
        "duplicates_and_groups": dup_stats,
        "split": {
            "selected_test_fold": split_manifest["selected_test_fold"],
            "dev_rows": split_manifest["dev_rows"],
            "test_rows": split_manifest["test_rows"],
            "dev_ratio": split_manifest["dev_ratio"],
            "test_ratio": split_manifest["test_ratio"],
            "dev_fraud_count": split_manifest["dev_fraud_count"],
            "dev_fraud_rate": split_manifest["dev_fraud_rate"],
            "test_fraud_count": split_manifest["test_fraud_count"],
            "test_fraud_rate": split_manifest["test_fraud_rate"],
            "group_overlap_count": split_manifest["group_overlap_count"],
        },
        "dev_missing_summary": missing_summary,
        "dev_text_length_summary": text_length_summary,
        "dev_categorical_summary": categorical_summary,
        "dev_binary_and_availability_summary": binary_summary,
        "dev_top_legit_unigrams": top_legit_unigrams,
        "dev_top_fraud_unigrams": top_fraud_unigrams,
        "dev_top_fraud_bigrams": top_fraud_bigrams,
        "dev_target_correlations": target_correlations,
        "generated_plots": plots,
    }

    EDA_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EDA_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(eda_stats, f, indent=2)

    return eda_stats


if __name__ == "__main__":
    summary = run_eda_pipeline()
    print(json.dumps({
        "split": summary["split"],
        "duplicates": summary["duplicates_and_groups"],
        "plots": summary["generated_plots"],
    }, indent=2))
