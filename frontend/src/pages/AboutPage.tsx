import React, { useEffect, useState } from "react";
import { ArrowRight, Database, GitBranch, Layers, Scale, ShieldCheck, SlidersHorizontal } from "lucide-react";
import { api } from "../api/client";
import { PageFade, ScrollReveal } from "../components/MotionPrimitives";
import type { ModelMetadataResponse } from "../types/api";

const WORKFLOW_NODES = [
  {
    icon: Database,
    title: "EMSCAD Corpus",
    subtitle: "17,880 postings · 4.84% fraudulent",
  },
  {
    icon: Layers,
    title: "Canonical Cleaning",
    subtitle: "HTML, URL/email/phone & whitespace",
  },
  {
    icon: GitBranch,
    title: "Grouped 80/20 Split",
    subtitle: "StratifiedGroupKFold · 0 overlap",
  },
  {
    icon: SlidersHorizontal,
    title: "Dual Sparse Features",
    subtitle: "Quick text-only vs. Detailed metadata",
  },
  {
    icon: Scale,
    title: "LinearSVC + Calibration",
    subtitle: "5-fold grouped Platt sigmoid",
  },
  {
    icon: ShieldCheck,
    title: "Explainability & Rules",
    subtitle: "Margin shifts + heuristic warnings",
  },
];

export const AboutPage: React.FC = () => {
  const [meta, setMeta] = useState<ModelMetadataResponse | null>(null);

  useEffect(() => {
    api
      .models()
      .then(setMeta)
      .catch(() => {});
  }, []);

  return (
    <PageFade className="max-w-[1200px] mx-auto px-4 sm:px-6 py-8 space-y-10">
      <div className="max-w-3xl space-y-2">
        <p className="text-xs font-semibold uppercase tracking-wider text-[#0D9488]">
          Architecture &amp; Methodology
        </p>
        <h1 className="font-display text-2xl sm:text-3xl font-bold text-[#0F172A] tracking-tight">
          How JobShield AI Is Built &amp; Validated
        </h1>
        <p className="text-sm sm:text-base text-[#475569] leading-relaxed">
          Designed for live academic demonstration, JobShield AI pairs leakage-aware Scikit-learn NLP
          pipelines with calibrated probability estimation and transparent local explanations.
        </p>
      </div>

      {/* Connected Visual ML Workflow Diagram */}
      <section className="bg-[#F0F7FF] border border-[#DBEAFE] rounded-[14px] p-6 space-y-4">
        <h2 className="font-display text-base font-bold text-[#0F172A]">
          End-to-End Machine Learning Pipeline
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3 items-stretch">
          {WORKFLOW_NODES.map((node, idx) => {
            const Icon = node.icon;
            return (
              <div key={node.title} className="flex items-center gap-2">
                <div className="flex-1 h-full bg-white border border-[#DBEAFE] rounded-[12px] p-3.5 shadow-sm space-y-1.5">
                  <div className="flex items-center justify-between">
                    <Icon className="w-4 h-4 text-[#2563EB]" />
                    <span className="text-[11px] font-mono font-semibold text-[#0D9488]">
                      0{idx + 1}
                    </span>
                  </div>
                  <p className="text-xs font-semibold text-[#0F172A]">{node.title}</p>
                  <p className="text-[11px] text-[#475569] leading-snug">{node.subtitle}</p>
                </div>
                {idx < WORKFLOW_NODES.length - 1 && (
                  <ArrowRight className="hidden lg:block w-4 h-4 text-[#2563EB] shrink-0" />
                )}
              </div>
            );
          })}
        </div>
      </section>

      {/* Organized Two-Column Methodology Grid */}
      <ScrollReveal className="grid grid-cols-1 md:grid-cols-2 gap-8 pt-2">
        <div className="space-y-2">
          <h2 className="font-display text-base font-bold text-[#0F172A]">
            1. Dataset &amp; Leakage Prevention
          </h2>
          <ul className="text-sm text-[#475569] space-y-2 list-disc pl-5 leading-relaxed">
            <li>
              <strong>EMSCAD Dataset:</strong>{" "}
              {meta ? meta.dataset.total_rows.toLocaleString() : "17,880"} real-world job postings (
              {meta ? meta.dataset.fraud_rate_pct : "4.84"}% fraudulent, ~19.65:1 imbalance).
            </li>
            <li>
              <strong>Duplicate Grouping:</strong> Postings sharing normalized title and description
              text are grouped via SHA-1 before splitting into{" "}
              {meta ? meta.split.dev_rows.toLocaleString() : "14,304"} development and{" "}
              {meta ? meta.split.test_rows.toLocaleString() : "3,576"} held-out test rows (0 group
              overlap).
            </li>
            <li>
              <strong>Canonical Normalization:</strong> EMSCAD anonymization placeholders and real
              URLs, emails, and phone numbers map to unified tokens to prevent training-serving skew.
            </li>
          </ul>
        </div>

        <div className="space-y-2">
          <h2 className="font-display text-base font-bold text-[#0F172A]">
            2. Feature Engineering &amp; Dual Modes
          </h2>
          <ul className="text-sm text-[#475569] space-y-2 list-disc pl-5 leading-relaxed">
            <li>
              <strong>Quick Scan (40,010 features):</strong> Uses word unigram/bigram TF-IDF
              (sublinear TF) plus structural text statistics only—avoiding missing-metadata bias on
              pasted circulars.
            </li>
            <li>
              <strong>Detailed Scan (46,255 features):</strong> Adds title TF-IDF, missing-field
              indicators, binary flags, and sparse one-hot categorical encodings.
            </li>
            <li>
              All vectorizers, scalers, and encoders remain non-negative and fit strictly inside
              training folds.
            </li>
          </ul>
        </div>

        <div className="space-y-2">
          <h2 className="font-display text-base font-bold text-[#0F172A]">
            3. Model Selection &amp; Thresholding
          </h2>
          <ul className="text-sm text-[#475569] space-y-2 list-disc pl-5 leading-relaxed">
            <li>
              Benchmarked DummyClassifier, LogisticRegression, MultinomialNB, LinearSVC,
              RandomForest, and calibrated soft VotingClassifier across 5-fold grouped CV.
            </li>
            <li>
              Selected unweighted <code className="text-xs bg-[#F1F5F9] px-1 py-0.5 rounded">LinearSVC (C=1.0)</code>{" "}
              with 5-fold group-disjoint Platt sigmoid calibration based on Average Precision (AP).
            </li>
            <li>
              Operating thresholds (29.85% Quick, 40.02% Detailed) were tuned on out-of-fold
              development probabilities targeting maximum recall at precision ≥ 85%.
            </li>
          </ul>
        </div>

        <div className="space-y-2">
          <h2 className="font-display text-base font-bold text-[#0F172A]">
            4. Explainability &amp; Limitations
          </h2>
          <ul className="text-sm text-[#475569] space-y-2 list-disc pl-5 leading-relaxed">
            <li>
              <strong>Local Linear Attributions:</strong> Feature bars report exact{" "}
              <code className="text-xs bg-[#F1F5F9] px-1 py-0.5 rounded">x_j · w_j</code> margin
              contributions averaged across deployed base estimators, distinct from calibrated
              probabilities and independent rule-based warnings.
            </li>
            <li>
              <strong>Limitations:</strong> EMSCAD is a historical English-language dataset; newly
              emerging scam phrasing or non-English circulars may shift calibration. Outputs are
              advisory decision support only.
            </li>
          </ul>
        </div>
      </ScrollReveal>
    </PageFade>
  );
};
