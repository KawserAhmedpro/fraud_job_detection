import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Activity, AlertOctagon, CheckCircle2, Gauge } from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api/client";
import { EmptyAnalyticsIllustration } from "../components/Illustrations";
import { CountUpNumber, PageFade } from "../components/MotionPrimitives";
import { AssessmentBadge, RiskBadge } from "../components/RiskUI";
import type { AnalyticsResponse } from "../types/api";

const RISK_COLORS: Record<string, string> = {
  High: "#DC2626",
  Moderate: "#D97706",
  Low: "#0D9488",
};

export const AnalyticsPage: React.FC = () => {
  const [data, setData] = useState<AnalyticsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    api
      .analytics()
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load analytics.");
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
          Loading analytics from local database...
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="max-w-[1200px] mx-auto px-4 sm:px-6 py-8">
        <div className="bg-[#FEF2F2] border border-[#FECACA] text-[#DC2626] rounded-[12px] p-4 text-sm">
          {error}
        </div>
      </div>
    );
  }

  if (!data || data.is_empty) {
    return (
      <PageFade className="max-w-[1200px] mx-auto px-4 sm:px-6 py-12">
        <div className="bg-white border border-[#E2E8F0] rounded-[14px] shadow-sm p-10 text-center space-y-4 max-w-xl mx-auto">
          <EmptyAnalyticsIllustration />
          <h1 className="font-display text-xl font-bold text-[#0F172A]">
            No Scan Records Stored Yet
          </h1>
          <p className="text-sm text-[#475569] leading-relaxed">
            Analytics are computed strictly from real saved predictions in local history. Analyze a job
            posting with history saving enabled to populate charts and trends.
          </p>
          <div className="pt-2">
            <Link
              to="/scanner"
              className="inline-flex items-center px-5 py-2.5 bg-[#2563EB] hover:bg-[#1D4ED8] text-white text-sm font-semibold rounded-[10px] shadow-sm transition-colors"
            >
              Analyze a Job Posting
            </Link>
          </div>
        </div>
      </PageFade>
    );
  }

  return (
    <PageFade className="max-w-[1200px] mx-auto px-4 sm:px-6 py-8 space-y-8">
      <div>
        <h1 className="font-display text-2xl sm:text-3xl font-bold text-[#0F172A] tracking-tight">
          Analytics Dashboard
        </h1>
        <p className="text-sm text-[#475569] mt-1">
          Live aggregate insights computed from {data.total_analyzed} stored scan(s).
        </p>
      </div>

      {/* Animated KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-[#E2E8F0] rounded-[12px] p-5 shadow-sm flex items-start justify-between">
          <div>
            <p className="text-xs font-medium text-[#475569]">Total Analyzed</p>
            <p className="mt-1 font-display text-2xl font-bold text-[#0F172A]">
              <CountUpNumber value={data.total_analyzed} />
            </p>
          </div>
          <div className="p-2 rounded-[10px] bg-[#EFF6FF] text-[#2563EB]">
            <Activity className="w-4 h-4" />
          </div>
        </div>

        <div className="bg-white border border-[#E2E8F0] rounded-[12px] p-5 shadow-sm flex items-start justify-between">
          <div>
            <p className="text-xs font-medium text-[#475569]">Flagged Fraudulent</p>
            <p className="mt-1 font-display text-2xl font-bold text-[#DC2626]">
              <CountUpNumber value={data.fraudulent_count} />
            </p>
          </div>
          <div className="p-2 rounded-[10px] bg-[#FEF2F2] text-[#DC2626]">
            <AlertOctagon className="w-4 h-4" />
          </div>
        </div>

        <div className="bg-white border border-[#E2E8F0] rounded-[12px] p-5 shadow-sm flex items-start justify-between">
          <div>
            <p className="text-xs font-medium text-[#475569]">Likely Legitimate</p>
            <p className="mt-1 font-display text-2xl font-bold text-[#0D9488]">
              <CountUpNumber value={data.legitimate_count} />
            </p>
          </div>
          <div className="p-2 rounded-[10px] bg-[#F0FDFA] text-[#0D9488]">
            <CheckCircle2 className="w-4 h-4" />
          </div>
        </div>

        <div className="bg-white border border-[#E2E8F0] rounded-[12px] p-5 shadow-sm flex items-start justify-between">
          <div>
            <p className="text-xs font-medium text-[#475569]">Average Risk Score</p>
            <p className="mt-1 font-display text-2xl font-bold text-[#0F172A]">
              <CountUpNumber value={data.avg_risk_score} decimals={2} suffix="%" />
            </p>
          </div>
          <div className="p-2 rounded-[10px] bg-[#EFF6FF] text-[#2563EB]">
            <Gauge className="w-4 h-4" />
          </div>
        </div>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="bg-white border border-[#E2E8F0] rounded-[14px] p-5 sm:p-6 shadow-sm space-y-4">
          <h2 className="text-sm font-semibold text-[#0F172A]">Risk Category Distribution</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.risk_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="risk_level" tick={{ fill: "#475569", fontSize: 12 }} />
                <YAxis allowDecimals={false} tick={{ fill: "#475569", fontSize: 12 }} />
                <Tooltip />
                <Bar dataKey="count" name="Postings" radius={[6, 6, 0, 0]}>
                  {data.risk_distribution.map((entry) => (
                    <Cell
                      key={entry.risk_level}
                      fill={RISK_COLORS[entry.risk_level] ?? "#2563EB"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white border border-[#E2E8F0] rounded-[14px] p-5 sm:p-6 shadow-sm space-y-4">
          <h2 className="text-sm font-semibold text-[#0F172A]">Daily Scan Trends</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={data.daily_trends}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="date" tick={{ fill: "#475569", fontSize: 12 }} />
                <YAxis allowDecimals={false} tick={{ fill: "#475569", fontSize: 12 }} />
                <Tooltip />
                <Area
                  type="monotone"
                  dataKey="fraudulent"
                  name="Fraudulent"
                  stroke="#DC2626"
                  fill="#FEE2E2"
                  strokeWidth={2}
                />
                <Area
                  type="monotone"
                  dataKey="legitimate"
                  name="Legitimate"
                  stroke="#0D9488"
                  fill="#CCFBF1"
                  strokeWidth={2}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Recent Scans */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="font-display text-lg font-bold text-[#0F172A]">Recent Predictions</h2>
          <Link to="/history" className="text-xs font-semibold text-[#2563EB] hover:underline">
            View full history
          </Link>
        </div>

        <div className="bg-white border border-[#E2E8F0] rounded-[12px] shadow-sm overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="bg-[#F8FAFC] text-xs text-[#475569] border-b border-[#E2E8F0]">
              <tr>
                <th className="px-4 py-3 font-medium">Job Title</th>
                <th className="px-4 py-3 font-medium">Mode</th>
                <th className="px-4 py-3 font-medium">Classification</th>
                <th className="px-4 py-3 font-medium">Risk Score</th>
                <th className="px-4 py-3 font-medium">Level</th>
                <th className="px-4 py-3 font-medium"></th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0]">
              {data.recent_predictions.map((item) => (
                <tr key={item.id} className="hover:bg-[#F8FAFC] transition-colors">
                  <td className="px-4 py-3 font-medium text-[#0F172A] max-w-xs truncate">
                    {item.title}
                  </td>
                  <td className="px-4 py-3 text-[#475569] capitalize">{item.scan_mode}</td>
                  <td className="px-4 py-3 text-[#0F172A]">{item.classification}</td>
                  <td className="px-4 py-3 font-mono text-[#0F172A]">
                    {item.risk_score.toFixed(2)}%
                  </td>
                  <td className="px-4 py-3">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {item.overall_assessment && (
                        <AssessmentBadge assessment={item.overall_assessment} />
                      )}
                      <RiskBadge riskLevel={item.risk_level} />
                    </div>
                  </td>
                  <td className="px-4 py-3 text-right">
                    <Link
                      to={`/results/${item.id}`}
                      className="text-xs font-semibold text-[#2563EB] hover:underline"
                    >
                      Inspect
                    </Link>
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
