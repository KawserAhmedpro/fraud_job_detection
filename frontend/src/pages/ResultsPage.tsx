import React, { useEffect, useState } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  GitCompare,
  Info,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { api } from "../api/client";
import { PageFade } from "../components/MotionPrimitives";
import {
  AssessmentBadge,
  CircularRiskGauge,
  ContributionBar,
  HighlightedText,
  RiskBadge,
  RuleHighlightedText,
} from "../components/RiskUI";
import type { PredictResponse } from "../types/api";

export const ResultsPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const location = useLocation();
  const stateResult = (location.state as { result?: PredictResponse } | null)?.result ?? null;

  const [result, setResult] = useState<PredictResponse | null>(stateResult);
  const [loading, setLoading] = useState<boolean>(!stateResult && Boolean(id));
  const [error, setError] = useState<string | null>(null);
  const [highlightMode, setHighlightMode] = useState<"rules" | "ml">("ml");

  useEffect(() => {
    if (stateResult) {
      setResult(stateResult);
      setHighlightMode(
        stateResult.rule_evidence_spans?.length > 0 && stateResult.disagreement_detected
          ? "rules"
          : "ml"
      );
      setLoading(false);
      return;
    }
    if (!id) return;

    let active = true;
    setLoading(true);
    api
      .historyDetail(id)
      .then((detail) => {
        if (active) {
          const loaded: PredictResponse = {
            ...detail.result_payload,
            history_id: detail.id,
            saved_to_history: true,
          };
          setResult(loaded);
          setHighlightMode(
            loaded.rule_evidence_spans?.length > 0 && loaded.disagreement_detected
              ? "rules"
              : "ml"
          );
        }
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to load prediction result.");
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [id, stateResult]);

  if (loading) {
    return (
      <div className="max-w-[1200px] mx-auto px-4 sm:px-6 py-8">
        <div className="bg-white border border-[#E2E8F0] rounded-[14px] p-8 text-sm text-[#475569]">
          Loading prediction analysis...
        </div>
      </div>
    );
  }

  if (error || !result) {
    return (
      <div className="max-w-[1200px] mx-auto px-4 sm:px-6 py-8">
        <div className="bg-white border border-[#E2E8F0] rounded-[14px] p-8 space-y-4">
          <h1 className="text-lg font-semibold text-[#0F172A]">Prediction Result Unavailable</h1>
          <p className="text-sm text-[#475569]">
            {error ?? "No active prediction found. Run a new scan from the Job Scanner."}
          </p>
          <Link
            to="/scanner"
            className="inline-flex items-center gap-2 px-4 py-2 bg-[#2563EB] text-white text-sm font-semibold rounded-[10px]"
          >
            Open Job Scanner
          </Link>
        </div>
      </div>
    );
  }

  const isFraud = result.predicted_label === 1;
  const assessment = result.overall_assessment;
  const assessmentColors =
    assessment === "High concern"
      ? "bg-[#FEF2F2] border-[#FECACA]"
      : assessment === "Review recommended"
        ? "bg-[#FFFBEB] border-[#FDE68A]"
        : "bg-[#F0FDFA] border-[#99F6E4]";

  const maxAbsContribution = Math.max(
    0.001,
    ...result.top_positive_features.map((f) => Math.abs(f.margin_contribution)),
    ...result.top_negative_features.map((f) => Math.abs(f.margin_contribution))
  );

  const ruleSpans = result.rule_evidence_spans ?? [];

  return (
    <PageFade className="max-w-[1200px] mx-auto px-4 sm:px-6 py-8 space-y-8">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <p className="text-xs font-medium text-[#475569]">
            Scan Report {result.history_id ? `#${result.history_id}` : "(Unsaved Session)"} ·{" "}
            <span className="capitalize">{result.scan_mode} Scan</span>
          </p>
          <h1 className="font-display text-2xl font-bold text-[#0F172A] mt-0.5">
            {result.display_title}
          </h1>
        </div>

        <Link
          to="/scanner"
          className="inline-flex items-center gap-1.5 px-4 py-2.5 bg-[#2563EB] hover:bg-[#1D4ED8] text-white text-sm font-semibold rounded-[10px] shadow-sm self-start transition-colors"
        >
          <ArrowLeft className="w-4 h-4" />
          <span>Analyze Another Job</span>
        </Link>
      </div>

      {/* 1. Primary Overall Safety Assessment */}
      <section className={`border rounded-[14px] p-5 sm:p-6 space-y-3 ${assessmentColors}`}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            {assessment === "Low concern" ? (
              <ShieldCheck className="w-5 h-5 text-[#0D9488]" />
            ) : (
              <ShieldAlert
                className={`w-5 h-5 ${
                  assessment === "High concern" ? "text-[#DC2626]" : "text-[#D97706]"
                }`}
              />
            )}
            <h2 className="font-display text-lg font-bold text-[#0F172A]">
              Overall Safety Assessment: {assessment}
            </h2>
          </div>
          <AssessmentBadge assessment={assessment} />
        </div>
        <p className="text-sm text-[#0F172A] leading-relaxed">
          {result.overall_assessment_reason}
        </p>

        {result.disagreement_detected && result.disagreement_note && (
          <div className="mt-2 bg-white/90 border border-[#CBD5E1] rounded-[10px] p-3.5 flex items-start gap-2.5 text-xs text-[#0F172A]">
            <GitCompare className="w-4 h-4 text-[#2563EB] shrink-0 mt-0.5" />
            <p className="leading-relaxed">{result.disagreement_note}</p>
          </div>
        )}
      </section>

      {/* 2. Separate Calibrated ML Model Estimate */}
      <section className="bg-white border border-[#E2E8F0] rounded-[14px] shadow-sm p-6 sm:p-7 grid grid-cols-1 md:grid-cols-12 gap-6 items-center">
        <div className="md:col-span-4 flex justify-center md:border-r md:border-[#E2E8F0] md:pr-6">
          <CircularRiskGauge
            riskScore={result.risk_score}
            riskLevel={result.risk_level}
            thresholdUsed={result.threshold_used}
          />
        </div>

        <div className="md:col-span-8 space-y-4">
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-xs font-semibold uppercase tracking-wider text-[#475569]">
              ML Model Classification:
            </span>
            <span
              className={`font-display text-xl font-bold ${
                isFraud ? "text-[#DC2626]" : "text-[#0D9488]"
              }`}
            >
              {result.classification}
            </span>
            <RiskBadge riskLevel={result.risk_level} />
          </div>

          <p className="text-sm text-[#475569] leading-relaxed">
            Statistical probability from the trained text classifier is{" "}
            <span className="font-semibold text-[#0F172A]">{result.risk_score.toFixed(2)}%</span>{" "}
            against the {result.scan_mode} decision threshold of{" "}
            <span className="font-semibold text-[#0F172A]">
              {(result.threshold_used * 100).toFixed(2)}%
            </span>
            . Rule-based warnings do not alter this calibrated model probability.
          </p>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-2 border-t border-[#E2E8F0] text-xs">
            <div>
              <p className="text-[#475569]">Deployed Model</p>
              <p className="font-semibold text-[#0F172A] mt-0.5">
                {result.model_name} v{result.model_version}
              </p>
            </div>
            <div>
              <p className="text-[#475569]">Decision Threshold</p>
              <p className="font-semibold text-[#0F172A] font-mono mt-0.5">
                {(result.threshold_used * 100).toFixed(2)}%
              </p>
            </div>
            <div>
              <p className="text-[#475569]">Linear Margin Score</p>
              <p className="font-semibold text-[#0F172A] font-mono mt-0.5">
                {result.mean_linear_margin.toFixed(4)}
              </p>
            </div>
            <div>
              <p className="text-[#475569]">Processing Time</p>
              <p className="font-semibold text-[#0F172A] font-mono mt-0.5">
                {result.processing_time_ms.toFixed(1)} ms
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* 3. Contextual Rule Warnings (Prominent Evidence Cards) */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-display text-lg font-bold text-[#0F172A]">
              Contextual Risk Warnings ({result.independent_warnings.length})
            </h2>
            <p className="text-xs text-[#475569]">
              Sentence-level screening for fees, pre-offer banking requests, equipment purchases,
              and off-platform hiring patterns.
            </p>
          </div>
        </div>

        {result.independent_warnings.length === 0 ? (
          <div className="bg-[#F0FDFA] border border-[#99F6E4] rounded-[12px] p-4 flex items-center gap-2 text-sm text-[#0D9488] font-medium">
            <CheckCircle2 className="w-4 h-4 shrink-0" />
            <span>No contextual scam or onboarding red flags matched in the text.</span>
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {result.independent_warnings.map((w) => {
              const isHigh = w.severity === "high";
              return (
                <div
                  key={w.id}
                  className={`border rounded-[12px] p-4 space-y-2 ${
                    isHigh
                      ? "bg-[#FEF2F2] border-[#FECACA]"
                      : "bg-[#FFFBEB] border-[#FDE68A]"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-sm font-semibold text-[#0F172A] flex items-center gap-1.5">
                      <AlertTriangle
                        className={`w-4 h-4 shrink-0 ${
                          isHigh ? "text-[#DC2626]" : "text-[#D97706]"
                        }`}
                      />
                      {w.title}
                    </span>
                    <span
                      className={`text-[11px] uppercase font-semibold px-2 py-0.5 rounded bg-white border ${
                        isHigh
                          ? "border-[#FECACA] text-[#DC2626]"
                          : "border-[#FDE68A] text-[#D97706]"
                      }`}
                    >
                      {w.severity}
                    </span>
                  </div>
                  <p className="text-xs text-[#0F172A] bg-white/85 border border-[#E2E8F0] rounded px-2.5 py-1.5 italic">
                    &ldquo;{w.matched_evidence || w.matched_text}&rdquo;
                  </p>
                  <p className="text-xs text-[#475569] leading-relaxed">{w.description}</p>
                  {w.recommendation && (
                    <p className="text-xs font-medium text-[#0F172A]">
                      Action: {w.recommendation}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* 4. Separate Highlighting View: Rule Evidence vs Learned ML Phrases */}
      <section className="space-y-3">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <h2 className="font-display text-lg font-bold text-[#0F172A]">
            Highlighted Evidence in Submitted Text
          </h2>

          <div className="inline-flex p-1 bg-[#EFF6FF] border border-[#DBEAFE] rounded-[10px] self-start">
            <button
              type="button"
              onClick={() => setHighlightMode("rules")}
              className={`px-3 py-1.5 text-xs font-semibold rounded-[8px] transition-colors ${
                highlightMode === "rules"
                  ? "bg-white text-[#0F172A] shadow-sm"
                  : "text-[#475569] hover:text-[#0F172A]"
              }`}
            >
              Contextual Rule Evidence ({ruleSpans.length})
            </button>
            <button
              type="button"
              onClick={() => setHighlightMode("ml")}
              className={`px-3 py-1.5 text-xs font-semibold rounded-[8px] transition-colors ${
                highlightMode === "ml"
                  ? "bg-white text-[#0F172A] shadow-sm"
                  : "text-[#475569] hover:text-[#0F172A]"
              }`}
            >
              Learned ML Phrases ({result.highlighted_phrases.length})
            </button>
          </div>
        </div>

        <div className="bg-white border border-[#E2E8F0] rounded-[12px] p-5 shadow-sm space-y-3">
          <div className="flex flex-wrap items-center gap-4 text-xs text-[#475569] pb-2 border-b border-[#E2E8F0]">
            {highlightMode === "rules" ? (
              <>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-3 rounded bg-[#FEF2F2] border border-[#DC2626]" />
                  High-severity rule evidence
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-3 rounded bg-[#FEF3C7] border border-[#D97706]" />
                  Medium-severity rule evidence
                </span>
              </>
            ) : (
              <>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-3 rounded bg-[#FEE2E2] border border-[#FCA5A5]" />
                  ML phrase increasing risk
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-3 rounded bg-[#CCFBF1] border border-[#5EEAD4]" />
                  ML phrase decreasing risk
                </span>
              </>
            )}
          </div>

          {highlightMode === "rules" ? (
            <RuleHighlightedText text={result.display_text} spans={ruleSpans} />
          ) : (
            <HighlightedText text={result.display_text} highlights={result.highlighted_phrases} />
          )}
        </div>
      </section>

      {/* 5. Learned ML Feature Contributions */}
      <section className="space-y-3">
        <div>
          <h2 className="font-display text-lg font-bold text-[#0F172A]">
            Learned ML Feature Contributions
          </h2>
          <p className="text-xs text-[#475569]">
            Linear margin shifts from the trained classifier—separate from the contextual rule cards above.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <div className="bg-white border border-[#E2E8F0] rounded-[12px] p-5 shadow-sm space-y-3.5">
            <h3 className="text-sm font-semibold text-[#0F172A]">
              ML Signals Increasing Fraud Risk
            </h3>
            {result.top_positive_features.length === 0 ? (
              <p className="text-sm text-[#475569]">No positive risk-increasing signals found.</p>
            ) : (
              <div className="space-y-3">
                {result.top_positive_features.map((item) => (
                  <ContributionBar
                    key={item.raw_feature}
                    label={item.feature}
                    value={item.margin_contribution}
                    maxAbs={maxAbsContribution}
                    direction="increases_risk"
                  />
                ))}
              </div>
            )}
          </div>

          <div className="bg-white border border-[#E2E8F0] rounded-[12px] p-5 shadow-sm space-y-3.5">
            <h3 className="text-sm font-semibold text-[#0F172A]">
              ML Signals Decreasing Fraud Risk
            </h3>
            {result.top_negative_features.length === 0 ? (
              <p className="text-sm text-[#475569]">No risk-decreasing signals found.</p>
            ) : (
              <div className="space-y-3">
                {result.top_negative_features.map((item) => (
                  <ContributionBar
                    key={item.raw_feature}
                    label={item.feature}
                    value={item.margin_contribution}
                    maxAbs={maxAbsContribution}
                    direction="decreases_risk"
                  />
                ))}
              </div>
            )}
          </div>
        </div>
      </section>

      {/* 6. Verification Guidance & Uncertainty */}
      <section className="bg-white border border-[#E2E8F0] rounded-[12px] p-5 shadow-sm space-y-3">
        <h2 className="font-display text-base font-bold text-[#0F172A]">
          Independent Verification Guidance
        </h2>
        <ul className="space-y-2 text-sm text-[#475569] list-disc pl-5">
          {result.verification_recommendations.map((rec, i) => (
            <li key={i} className="leading-relaxed">
              {rec}
            </li>
          ))}
        </ul>
      </section>

      <div className="border-t border-[#E2E8F0] pt-4 flex items-start gap-2.5 text-xs text-[#475569]">
        <Info className="w-4 h-4 text-[#2563EB] shrink-0 mt-0.5" />
        <div className="space-y-1">
          <p>{result.disclaimer}</p>
          <p>{result.explanation_note}</p>
        </div>
      </div>
    </PageFade>
  );
};
