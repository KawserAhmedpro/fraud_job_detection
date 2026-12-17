import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import { ArrowRight, ClipboardPaste, ScanSearch, ShieldCheck } from "lucide-react";
import { api } from "../api/client";
import { JobScanIllustration } from "../components/Illustrations";
import { CountUpNumber, PageFade, ScrollReveal } from "../components/MotionPrimitives";
import type { MetricsSummaryResponse } from "../types/api";

const STEPS = [
  {
    step: "01",
    title: "Paste or enter the job details",
    description:
      "Drop in a full job circular for a quick check, or add company profile, salary, and role details when available.",
    icon: ClipboardPaste,
  },
  {
    step: "02",
    title: "Check language & posting signals",
    description:
      "Our calibrated language model evaluates phrasing patterns alongside independent checks for common scam red flags.",
    icon: ScanSearch,
  },
  {
    step: "03",
    title: "Review highlighted evidence",
    description:
      "See a calibrated risk score, the exact phrases influencing the prediction, and practical steps to verify the employer.",
    icon: ShieldCheck,
  },
];

export const HomePage: React.FC = () => {
  const [metrics, setMetrics] = useState<MetricsSummaryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    api
      .metrics()
      .then((data) => {
        if (active) setMetrics(data);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Could not reach API metrics.");
      });
    return () => {
      active = false;
    };
  }, []);

  const quickTest = metrics?.held_out_test_evaluation.quick;
  const detailedTest = metrics?.held_out_test_evaluation.detailed;

  return (
    <PageFade>
      {/* Open Two-Column Hero on Soft Pale Blue */}
      <section className="bg-[#F0F7FF] border-b border-[#DBEAFE]">
        <div className="max-w-[1200px] mx-auto px-4 sm:px-6 py-12 sm:py-16 grid grid-cols-1 lg:grid-cols-12 gap-10 items-center">
          <div className="lg:col-span-6 space-y-5">
            <span className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#0D9488]">
              <span className="w-2 h-2 rounded-full bg-[#0D9488]" />
              Explainable Job Verification
            </span>
            <h1 className="font-display text-3xl sm:text-4xl lg:text-[42px] font-bold text-[#0F172A] leading-[1.15] tracking-tight">
              Check a job posting before you apply.
            </h1>
            <p className="text-base text-[#475569] leading-relaxed max-w-xl">
              JobShield AI screens job circulars and role descriptions for signs of recruitment
              fraud, showing you which words raised or lowered the risk estimate and what to verify
              next.
            </p>
            <div className="pt-2 flex flex-wrap items-center gap-3">
              <motion.div whileHover={{ y: -1 }} whileTap={{ scale: 0.99 }}>
                <Link
                  to="/scanner"
                  className="inline-flex items-center gap-2 px-5 py-3 bg-[#2563EB] hover:bg-[#1D4ED8] text-white text-sm font-semibold rounded-[12px] shadow-sm transition-colors"
                >
                  <span>Analyze a Job</span>
                  <ArrowRight className="w-4 h-4" />
                </Link>
              </motion.div>
              <motion.div whileHover={{ y: -1 }} whileTap={{ scale: 0.99 }}>
                <Link
                  to="/performance"
                  className="inline-flex items-center gap-2 px-5 py-3 bg-white hover:bg-[#F8FAFC] text-[#0F172A] border border-[#CBD5E1] text-sm font-semibold rounded-[12px] shadow-sm transition-colors"
                >
                  <span>View Model Results</span>
                </Link>
              </motion.div>
            </div>
          </div>

          <div className="lg:col-span-6">
            <JobScanIllustration />
          </div>
        </div>
      </section>

      {/* Real API Statistics Strip */}
      <section className="max-w-[1200px] mx-auto px-4 sm:px-6 pt-10 pb-6">
        {error ? (
          <p className="text-sm text-[#D97706] bg-[#FFFBEB] border border-[#FDE68A] rounded-[12px] px-4 py-3">
            {error}
          </p>
        ) : (
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-6 py-6 border-b border-[#E2E8F0]">
            <div>
              <p className="text-xs font-medium text-[#475569]">Quick Scan Average Precision</p>
              <p className="mt-1 font-display text-2xl sm:text-3xl font-bold text-[#0F172A]">
                {quickTest ? (
                  <CountUpNumber value={quickTest.average_precision * 100} decimals={2} suffix="%" />
                ) : (
                  "—"
                )}
              </p>
              <p className="mt-0.5 text-xs text-[#0D9488] font-medium">
                Held-out test F1: {quickTest ? quickTest.fraud_f1.toFixed(3) : "—"}
              </p>
            </div>

            <div>
              <p className="text-xs font-medium text-[#475569]">Detailed Scan Average Precision</p>
              <p className="mt-1 font-display text-2xl sm:text-3xl font-bold text-[#0F172A]">
                {detailedTest ? (
                  <CountUpNumber
                    value={detailedTest.average_precision * 100}
                    decimals={2}
                    suffix="%"
                  />
                ) : (
                  "—"
                )}
              </p>
              <p className="mt-0.5 text-xs text-[#2563EB] font-medium">
                Held-out ROC-AUC: {detailedTest ? detailedTest.roc_auc.toFixed(3) : "—"}
              </p>
            </div>

            <div>
              <p className="text-xs font-medium text-[#475569]">Unseen Test Postings</p>
              <p className="mt-1 font-display text-2xl sm:text-3xl font-bold text-[#0F172A]">
                {metrics ? <CountUpNumber value={metrics.split.test_rows} /> : "—"}
              </p>
              <p className="mt-0.5 text-xs text-[#475569]">Zero duplicate group overlap</p>
            </div>

            <div>
              <p className="text-xs font-medium text-[#475569]">Total Dataset Size</p>
              <p className="mt-1 font-display text-2xl sm:text-3xl font-bold text-[#0F172A]">
                {metrics ? <CountUpNumber value={metrics.dataset.total_rows} /> : "—"}
              </p>
              <p className="mt-0.5 text-xs text-[#475569]">
                {metrics ? `${metrics.dataset.fraud_rate_pct}% labeled fraudulent` : "—"}
              </p>
            </div>
          </div>
        )}
      </section>

      {/* Three Visually Connected How It Works Steps */}
      <ScrollReveal className="max-w-[1200px] mx-auto px-4 sm:px-6 py-10">
        <div className="max-w-xl mb-10">
          <h2 className="font-display text-xl sm:text-2xl font-bold text-[#0F172A]">
            How It Works
          </h2>
          <p className="mt-1.5 text-sm text-[#475569]">
            Clear, step-by-step screening built to explain why a posting looks trustworthy or risky.
          </p>
        </div>

        <div className="relative grid grid-cols-1 md:grid-cols-3 gap-8">
          <div
            aria-hidden="true"
            className="hidden md:block absolute top-6 left-[12%] right-[12%] h-0.5 bg-[#DBEAFE]"
          />
          {STEPS.map((item) => {
            const Icon = item.icon;
            return (
              <div key={item.step} className="relative space-y-3">
                <div className="flex items-center gap-3">
                  <div className="relative z-10 w-12 h-12 rounded-[12px] bg-white border border-[#DBEAFE] shadow-sm flex items-center justify-center text-[#2563EB]">
                    <Icon className="w-5 h-5" />
                  </div>
                  <span className="text-xs font-semibold tracking-wider text-[#0D9488]">
                    STEP {item.step}
                  </span>
                </div>
                <h3 className="text-base font-semibold text-[#0F172A]">{item.title}</h3>
                <p className="text-sm text-[#475569] leading-relaxed">{item.description}</p>
              </div>
            );
          })}
        </div>
      </ScrollReveal>
    </PageFade>
  );
};
