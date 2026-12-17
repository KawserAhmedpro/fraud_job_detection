import React from "react";
import { motion, useReducedMotion } from "framer-motion";
import type {
  HighlightedPhrase,
  OverallAssessment,
  RiskLevel,
  RuleEvidenceSpan,
} from "../types/api";

export const AssessmentBadge: React.FC<{ assessment: OverallAssessment }> = ({ assessment }) => {
  const styles: Record<OverallAssessment, string> = {
    "High concern": "bg-[#FEF2F2] text-[#DC2626] border-[#FECACA]",
    "Review recommended": "bg-[#FFFBEB] text-[#D97706] border-[#FDE68A]",
    "Low concern": "bg-[#F0FDFA] text-[#0D9488] border-[#99F6E4]",
  };
  return (
    <span
      className={`inline-flex items-center px-3 py-1 text-xs font-semibold border rounded-md ${styles[assessment]}`}
    >
      {assessment}
    </span>
  );
};

export const RiskBadge: React.FC<{ riskLevel: RiskLevel }> = ({ riskLevel }) => {
  const styles: Record<RiskLevel, string> = {
    High: "bg-[#FEF2F2] text-[#DC2626] border-[#FECACA]",
    Moderate: "bg-[#FFFBEB] text-[#D97706] border-[#FDE68A]",
    Low: "bg-[#F0FDFA] text-[#0D9488] border-[#99F6E4]",
  };
  return (
    <span
      className={`inline-flex items-center px-2.5 py-0.5 text-xs font-semibold border rounded-md ${styles[riskLevel]}`}
    >
      ML {riskLevel} Risk
    </span>
  );
};

export const CircularRiskGauge: React.FC<{
  riskScore: number;
  riskLevel: RiskLevel;
  thresholdUsed: number;
}> = ({ riskScore, riskLevel, thresholdUsed }) => {
  const reduced = useReducedMotion();
  const clamped = Math.max(0, Math.min(100, riskScore));
  const radius = 58;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference - (clamped / 100) * circumference;

  const strokeColor =
    riskLevel === "High"
      ? "#DC2626"
      : riskLevel === "Moderate"
        ? "#D97706"
        : "#0D9488";

  const thresholdPct = (thresholdUsed * 100).toFixed(2);

  return (
    <div className="flex flex-col items-center justify-center">
      <div className="relative w-36 h-36">
        <svg viewBox="0 0 144 144" className="w-full h-full -rotate-90">
          <circle
            cx="72"
            cy="72"
            r={radius}
            fill="none"
            stroke="#E2E8F0"
            strokeWidth="12"
          />
          <motion.circle
            cx="72"
            cy="72"
            r={radius}
            fill="none"
            stroke={strokeColor}
            strokeWidth="12"
            strokeLinecap="round"
            strokeDasharray={circumference}
            initial={reduced ? { strokeDashoffset: dashOffset } : { strokeDashoffset: circumference }}
            animate={{ strokeDashoffset: dashOffset }}
            transition={{ duration: 0.7, ease: "easeOut" }}
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
          <span className="text-2xl font-bold text-[#0F172A] tracking-tight">
            {clamped.toFixed(1)}%
          </span>
          <span className="text-[11px] font-medium text-[#475569]">Fraud Risk</span>
        </div>
      </div>
      <div className="mt-2 text-xs text-[#475569] text-center">
        Decision threshold:{" "}
        <span className="font-semibold text-[#0F172A] font-mono">{thresholdPct}%</span>
      </div>
    </div>
  );
};

export const ContributionBar: React.FC<{
  label: string;
  value: number;
  maxAbs: number;
  direction: "increases_risk" | "decreases_risk";
}> = ({ label, value, maxAbs, direction }) => {
  const reduced = useReducedMotion();
  const pct = maxAbs > 0 ? Math.min(100, (Math.abs(value) / maxAbs) * 100) : 0;
  const isPositive = direction === "increases_risk";

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between gap-3 text-xs">
        <span className="text-[#0F172A] font-medium truncate" title={label}>
          {label}
        </span>
        <span
          className={`font-mono font-semibold shrink-0 ${
            isPositive ? "text-[#DC2626]" : "text-[#0D9488]"
          }`}
        >
          {value >= 0 ? `+${value.toFixed(4)}` : value.toFixed(4)}
        </span>
      </div>
      <div className="h-2 bg-[#F1F5F9] rounded-full overflow-hidden">
        <motion.div
          className={`h-full rounded-full ${isPositive ? "bg-[#DC2626]" : "bg-[#0D9488]"}`}
          initial={reduced ? { width: `${pct}%` } : { width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.45, ease: "easeOut" }}
        />
      </div>
    </div>
  );
};

export const HighlightedText: React.FC<{
  text: string;
  highlights: HighlightedPhrase[];
}> = ({ text, highlights }) => {
  if (!text) return null;
  if (!highlights || highlights.length === 0) {
    return <p className="text-sm text-[#0F172A] leading-relaxed whitespace-pre-wrap">{text}</p>;
  }

  const ordered = [...highlights]
    .filter((h) => h.start >= 0 && h.end > h.start && h.end <= text.length)
    .sort((a, b) => a.start - b.start);

  const nodes: React.ReactNode[] = [];
  let cursor = 0;

  ordered.forEach((span, idx) => {
    if (span.start < cursor) return;
    if (span.start > cursor) {
      nodes.push(<span key={`txt-${idx}`}>{text.slice(cursor, span.start)}</span>);
    }
    const isRisk = span.direction === "increases_risk";
    nodes.push(
      <mark
        key={`hl-${idx}`}
        title={`${span.term}: ${span.margin_contribution >= 0 ? "+" : ""}${span.margin_contribution.toFixed(3)} margin shift`}
        className={`px-1 py-0.5 rounded font-medium ${
          isRisk
            ? "bg-[#FEE2E2] text-[#991B1B]"
            : "bg-[#CCFBF1] text-[#115E59]"
        }`}
      >
        {text.slice(span.start, span.end)}
      </mark>
    );
    cursor = span.end;
  });

  if (cursor < text.length) {
    nodes.push(<span key="txt-tail">{text.slice(cursor)}</span>);
  }

  return <p className="text-sm text-[#0F172A] leading-relaxed whitespace-pre-wrap">{nodes}</p>;
};

export const RuleHighlightedText: React.FC<{
  text: string;
  spans: RuleEvidenceSpan[];
}> = ({ text, spans }) => {
  if (!text) return null;
  if (!spans || spans.length === 0) {
    return <p className="text-sm text-[#0F172A] leading-relaxed whitespace-pre-wrap">{text}</p>;
  }

  const ordered = [...spans]
    .filter((s) => s.start >= 0 && s.end > s.start && s.end <= text.length)
    .sort((a, b) => a.start - b.start);

  const nodes: React.ReactNode[] = [];
  let cursor = 0;

  ordered.forEach((span, idx) => {
    if (span.start < cursor) return;
    if (span.start > cursor) {
      nodes.push(<span key={`rtxt-${idx}`}>{text.slice(cursor, span.start)}</span>);
    }
    const isHigh = span.severity === "high";
    nodes.push(
      <mark
        key={`rhl-${idx}`}
        title={`${span.title} (${span.severity} severity)`}
        className={`px-1 py-0.5 rounded font-medium border-b-2 ${
          isHigh
            ? "bg-[#FEF2F2] text-[#991B1B] border-[#DC2626]"
            : "bg-[#FEF3C7] text-[#92400E] border-[#D97706]"
        }`}
      >
        {text.slice(span.start, span.end)}
      </mark>
    );
    cursor = span.end;
  });

  if (cursor < text.length) {
    nodes.push(<span key="rtxt-tail">{text.slice(cursor)}</span>);
  }

  return <p className="text-sm text-[#0F172A] leading-relaxed whitespace-pre-wrap">{nodes}</p>;
};
