import React, { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api/client";
import { PageFade } from "../components/MotionPrimitives";
import type {
  MetricsSummaryResponse,
  ModelMetadataResponse,
  ScanMode,
} from "../types/api";

const STRATEGY_LABELS: Record<string, string> = {
  max_recall_prec_085: "Precision-Constrained Max Recall (Precision ≥ 85%)",
  max_f1: "Maximum Out-of-Fold F1 Score",
  default_050: "Standard 50% Cutoff",
};

const WEIGHT_LABELS: Record<string, string> = {
  none: "Standard (Unweighted)",
  balanced: "Class-Balanced",
};

const MODE_LABELS: Record<ScanMode, string> = {
  quick: "Quick Scan (Circular Text Only)",
  detailed: "Detailed Scan (Text + Metadata)",
};

export const PerformancePage: React.FC = () => {
  const [mode, setMode] = useState<ScanMode>("quick");
  const [metrics, setMetrics] = useState<MetricsSummaryResponse | null>(null);
  const [modelsMeta, setModelsMeta] = useState<ModelMetadataResponse | null>(null);
  const [hoveredCell, setHoveredCell] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([api.metrics(), api.models()])
      .then(([mRes, metaRes]) => {
        if (active) {
          setMetrics(mRes);
          setModelsMeta(metaRes);
        }
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to load evaluation metrics.");
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="max-w-[1200px] mx-auto px-4 sm:px-6 py-8">
        <div className="bg-white border border-[#E2E8F0] rounded-[14px] p-8 text-sm text-[#475569]">
          Loading cross-validation and held-out test metrics...
        </div>
      </div>
    );
  }

  if (error || !metrics || !modelsMeta) {
    return (
      <div className="max-w-[1200px] mx-auto px-4 sm:px-6 py-8">
        <div className="bg-[#FEF2F2] border border-[#FECACA] text-[#DC2626] rounded-[12px] p-4 text-sm">
          {error ?? "Evaluation metrics unavailable."}
        </div>
      </div>
    );
  }

  const testEval = metrics.held_out_test_evaluation[mode];
  const calOof = metrics.validation_calibrated_oof[mode];
  const modeMeta = modelsMeta.models[mode];
  const cvRows = metrics.validation_cv_comparison.filter((r) => r.mode === mode);
  const cm = testEval.confusion_matrix;
  const cmTotal = cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1];

  const cmCells = [
    {
      key: "tn",
      actual: "Legitimate (0)",
      pred: "Legitimate (0)",
      label: "True Negative",
      value: cm[0][0],
      bg: "bg-[#F0FDFA] border-[#99F6E4] text-[#0D9488]",
      desc: "Legitimate postings correctly cleared.",
    },
    {
      key: "fp",
      actual: "Legitimate (0)",
      pred: "Fraudulent (1)",
      label: "False Positive",
      value: cm[0][1],
      bg: "bg-[#FFFBEB] border-[#FDE68A] text-[#D97706]",
      desc: "Legitimate postings flagged for manual review.",
    },
    {
      key: "fn",
      actual: "Fraudulent (1)",
      pred: "Legitimate (0)",
      label: "False Negative",
      value: cm[1][0],
      bg: "bg-[#FFFBEB] border-[#FDE68A] text-[#D97706]",
      desc: "Fraudulent postings missed by this threshold.",
    },
    {
      key: "tp",
      actual: "Fraudulent (1)",
      pred: "Fraudulent (1)",
      label: "True Positive",
      value: cm[1][1],
      bg: "bg-[#EFF6FF] border-[#BFDBFE] text-[#2563EB]",
      desc: "Fraudulent postings accurately caught.",
    },
  ];

  const activeCellInfo = cmCells.find((c) => c.key === hoveredCell) ?? null;

  return (
    <PageFade className="max-w-[1200px] mx-auto px-4 sm:px-6 py-8 space-y-8">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-[#0F172A] tracking-tight">
            Model Performance
          </h1>
          <p className="text-sm text-[#475569] mt-1">
            Strictly separates 5-fold grouped development cross-validation from the single-shot
            held-out test evaluation ({metrics.split.test_rows.toLocaleString()} unseen postings).
          </p>
        </div>

        <div className="inline-flex p-1 bg-[#EFF6FF] border border-[#DBEAFE] rounded-[12px] self-start">
          {(["quick", "detailed"] as const).map((m) => {
            const active = mode === m;
            return (
              <button
                key={m}
                type="button"
                onClick={() => setMode(m)}
                className={`relative px-4 py-2 text-sm font-semibold rounded-[10px] transition-colors z-10 capitalize ${
                  active ? "text-[#0F172A]" : "text-[#475569] hover:text-[#0F172A]"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="perfModeTab"
                    transition={{ type: "spring", stiffness: 460, damping: 34 }}
                    className="absolute inset-0 bg-white rounded-[10px] shadow-sm -z-10"
                  />
                )}
                {m} Scan
              </button>
            );
          })}
        </div>
      </div>

      {/* Model Configuration Banner */}
      <section className="bg-[#F0F7FF] border border-[#DBEAFE] rounded-[14px] p-5 sm:p-6 space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-[#2563EB]">
              {MODE_LABELS[mode]}
            </p>
            <h2 className="font-display text-lg font-bold text-[#0F172A] mt-0.5">
              Calibrated {modeMeta.model} (Release {modelsMeta.model_version})
            </h2>
          </div>
          <span className="text-xs font-semibold text-[#0F172A] bg-white border border-[#BFDBFE] px-3 py-1.5 rounded-[10px]">
            Operating Threshold: {(modeMeta.selected_threshold * 100).toFixed(2)}%
          </span>
        </div>
        <p className="text-xs sm:text-sm text-[#475569]">
          Regularization C={modeMeta.hyperparameters.C} ·{" "}
          {WEIGHT_LABELS[modeMeta.hyperparameters.class_weight] ?? modeMeta.hyperparameters.class_weight} ·{" "}
          Platt Sigmoid Calibration (5-Fold Grouped Dev) ·{" "}
          {modeMeta.feature_count.toLocaleString()} sparse features · Dev Brier Score:{" "}
          <span className="font-mono font-semibold text-[#0F172A]">
            {calOof.brier_score.toFixed(5)}
          </span>
        </p>
        <p className="text-xs text-[#475569]">
          Threshold Rule:{" "}
          <span className="font-medium text-[#0F172A]">
            {STRATEGY_LABELS[modeMeta.threshold_strategy] ?? modeMeta.threshold_strategy}
          </span>{" "}
          — {modeMeta.threshold_rationale}
        </p>
      </section>

      {/* Held-Out Test KPIs */}
      <section className="space-y-3">
        <h2 className="font-display text-lg font-bold text-[#0F172A]">
          Held-Out Test Evaluation ({testEval.test_rows.toLocaleString()} Unseen Postings,{" "}
          {testEval.test_fraud_count} Fraudulent)
        </h2>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
          {[
            { label: "Average Precision (AP)", val: testEval.average_precision.toFixed(4), accent: "text-[#2563EB]" },
            { label: "ROC-AUC", val: testEval.roc_auc.toFixed(4), accent: "text-[#0D9488]" },
            { label: "Fraud Class F1", val: testEval.fraud_f1.toFixed(4), accent: "text-[#0F172A]" },
            { label: "Fraud Precision / Recall", val: `${testEval.fraud_precision.toFixed(3)} / ${testEval.fraud_recall.toFixed(3)}`, accent: "text-[#0F172A]" },
            { label: "Overall Accuracy", val: `${(testEval.accuracy * 100).toFixed(2)}%`, accent: "text-[#0F172A]" },
            { label: "Test Brier Score", val: testEval.brier_score.toFixed(5), accent: "text-[#0D9488]" },
            { label: "Inference Latency", val: `${testEval.inference_per_posting_ms.toFixed(2)} ms / job`, accent: "text-[#0F172A]" },
            { label: "Operating Threshold", val: `${(testEval.threshold * 100).toFixed(2)}%`, accent: "text-[#2563EB]" },
          ].map((kpi) => (
            <div key={kpi.label} className="bg-white border border-[#E2E8F0] rounded-[12px] p-4 shadow-sm">
              <p className="text-xs text-[#475569]">{kpi.label}</p>
              <p className={`mt-1 font-display text-xl font-bold font-mono ${kpi.accent}`}>
                {kpi.val}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* Larger ROC & PR Curves */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="bg-white border border-[#E2E8F0] rounded-[14px] p-5 sm:p-6 shadow-sm space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-[#0F172A]">Held-Out ROC Curve</h3>
            <span className="text-xs font-mono font-semibold text-[#2563EB]">
              ROC-AUC = {testEval.roc_auc.toFixed(4)}
            </span>
          </div>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={testEval.roc_curve} margin={{ top: 10, right: 16, bottom: 20, left: 6 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis
                  dataKey="x"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fill: "#475569", fontSize: 12 }}
                  label={{
                    value: "False Positive Rate",
                    position: "insideBottom",
                    offset: -10,
                    fontSize: 12,
                    fill: "#475569",
                  }}
                />
                <YAxis
                  dataKey="y"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fill: "#475569", fontSize: 12 }}
                  label={{
                    value: "True Positive Rate",
                    angle: -90,
                    position: "insideLeft",
                    fontSize: 12,
                    fill: "#475569",
                  }}
                />
                <Tooltip />
                <Legend verticalAlign="top" height={28} />
                <Line
                  type="monotone"
                  dataKey="y"
                  name={`${modeMeta.model} ROC`}
                  stroke="#2563EB"
                  strokeWidth={2.5}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white border border-[#E2E8F0] rounded-[14px] p-5 sm:p-6 shadow-sm space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-[#0F172A]">
              Held-Out Precision-Recall Curve
            </h3>
            <span className="text-xs font-mono font-semibold text-[#0D9488]">
              Average Precision (AP) = {testEval.average_precision.toFixed(4)}
            </span>
          </div>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={testEval.pr_curve} margin={{ top: 10, right: 16, bottom: 20, left: 6 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis
                  dataKey="x"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fill: "#475569", fontSize: 12 }}
                  label={{
                    value: "Fraud Recall",
                    position: "insideBottom",
                    offset: -10,
                    fontSize: 12,
                    fill: "#475569",
                  }}
                />
                <YAxis
                  dataKey="y"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fill: "#475569", fontSize: 12 }}
                  label={{
                    value: "Fraud Precision",
                    angle: -90,
                    position: "insideLeft",
                    fontSize: 12,
                    fill: "#475569",
                  }}
                />
                <Tooltip />
                <Legend verticalAlign="top" height={28} />
                <Line
                  type="monotone"
                  dataKey="y"
                  name={`${modeMeta.model} PR`}
                  stroke="#0D9488"
                  strokeWidth={2.5}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Interactive Confusion Matrix Heatmap */}
      <section className="bg-white border border-[#E2E8F0] rounded-[14px] p-5 sm:p-6 shadow-sm grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
        <div className="lg:col-span-5 space-y-2">
          <h3 className="font-display text-base font-bold text-[#0F172A]">
            Interactive Confusion Matrix (Held-Out Test)
          </h3>
          <p className="text-xs text-[#475569]">
            Hover over a quadrant to inspect exact counts and test-set share at the{" "}
            {(testEval.threshold * 100).toFixed(2)}% threshold.
          </p>
          <div className="mt-3 p-3.5 rounded-[10px] bg-[#F8FAFC] border border-[#E2E8F0] min-h-[74px]">
            {activeCellInfo ? (
              <div className="space-y-1 text-xs">
                <p className="font-semibold text-[#0F172A]">
                  {activeCellInfo.label}: {activeCellInfo.value.toLocaleString()} postings (
                  {((activeCellInfo.value / cmTotal) * 100).toFixed(2)}%)
                </p>
                <p className="text-[#475569]">
                  Actual {activeCellInfo.actual} → Predicted {activeCellInfo.pred}. {activeCellInfo.desc}
                </p>
              </div>
            ) : (
              <p className="text-xs text-[#475569]">
                Total evaluated: {cmTotal.toLocaleString()} unseen postings. Hover any matrix cell for
                breakdown.
              </p>
            )}
          </div>
        </div>

        <div className="lg:col-span-7 grid grid-cols-2 gap-3">
          {cmCells.map((cell) => (
            <motion.div
              key={cell.key}
              whileHover={{ scale: 1.02 }}
              onMouseEnter={() => setHoveredCell(cell.key)}
              onMouseLeave={() => setHoveredCell(null)}
              className={`border rounded-[12px] p-4 cursor-default transition-shadow ${cell.bg} ${
                hoveredCell === cell.key ? "shadow-md" : ""
              }`}
            >
              <div className="flex items-center justify-between text-xs font-semibold">
                <span>{cell.label}</span>
                <span>{((cell.value / cmTotal) * 100).toFixed(1)}%</span>
              </div>
              <p className="mt-1.5 font-display text-2xl font-bold font-mono">
                {cell.value.toLocaleString()}
              </p>
              <p className="mt-1 text-[11px] text-[#475569]">
                Actual: {cell.actual} · Pred: {cell.pred}
              </p>
            </motion.div>
          ))}
        </div>
      </section>

      {/* 5-Fold Grouped CV Model Comparison Table */}
      <section className="space-y-3">
        <div>
          <h2 className="font-display text-lg font-bold text-[#0F172A]">
            5-Fold Grouped Cross-Validation Benchmark
          </h2>
          <p className="text-xs text-[#475569]">
            Evaluated strictly on the {metrics.split.dev_rows.toLocaleString()}-row development set
            prior to test evaluation, ranked by mean Average Precision (AP).
          </p>
        </div>

        <div className="bg-white border border-[#E2E8F0] rounded-[12px] shadow-sm overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="bg-[#F8FAFC] text-xs text-[#475569] border-b border-[#E2E8F0]">
              <tr>
                <th className="px-4 py-3 font-medium">Rank</th>
                <th className="px-4 py-3 font-medium">Algorithm</th>
                <th className="px-4 py-3 font-medium">Average Precision (AP)</th>
                <th className="px-4 py-3 font-medium">ROC-AUC</th>
                <th className="px-4 py-3 font-medium">Fraud F1</th>
                <th className="px-4 py-3 font-medium">Precision</th>
                <th className="px-4 py-3 font-medium">Recall</th>
                <th className="px-4 py-3 font-medium">Mean Fit Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0]">
              {cvRows.map((row) => (
                <tr key={row.model} className="hover:bg-[#F8FAFC] transition-colors">
                  <td className="px-4 py-3 font-mono text-xs text-[#475569]">#{row.rank_in_mode}</td>
                  <td className="px-4 py-3 font-semibold text-[#0F172A]">{row.model}</td>
                  <td className="px-4 py-3 font-mono text-xs font-semibold text-[#2563EB]">
                    {row.average_precision_mean.toFixed(4)} ± {row.average_precision_std.toFixed(4)}
                  </td>
                  <td className="px-4 py-3 font-mono text-xs text-[#0F172A]">
                    {row.roc_auc_mean.toFixed(4)}
                  </td>
                  <td className="px-4 py-3 font-mono text-xs text-[#0F172A]">
                    {row.fraud_f1_mean.toFixed(4)}
                  </td>
                  <td className="px-4 py-3 font-mono text-xs text-[#475569]">
                    {row.fraud_precision_mean.toFixed(4)}
                  </td>
                  <td className="px-4 py-3 font-mono text-xs text-[#475569]">
                    {row.fraud_recall_mean.toFixed(4)}
                  </td>
                  <td className="px-4 py-3 font-mono text-xs text-[#475569]">
                    {row.fit_time_sec_mean.toFixed(2)}s
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </PageFade>
  );
};
