import React, { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { AnimatePresence, motion } from "framer-motion";
import { Eye, Search, Trash2 } from "lucide-react";
import { api } from "../api/client";
import { EmptyAnalyticsIllustration } from "../components/Illustrations";
import { PageFade } from "../components/MotionPrimitives";
import { AssessmentBadge, RiskBadge } from "../components/RiskUI";
import type { HistoryListResponse, RiskLevel, ScanMode } from "../types/api";

export const HistoryPage: React.FC = () => {
  const [data, setData] = useState<HistoryListResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [search, setSearch] = useState("");
  const [riskFilter, setRiskFilter] = useState<RiskLevel | "">("");
  const [modeFilter, setModeFilter] = useState<ScanMode | "">("");
  const [sortBy, setSortBy] = useState<"created_at" | "risk_score" | "title">("created_at");
  const [sortOrder, setSortOrder] = useState<"asc" | "desc">("desc");
  const [page, setPage] = useState(1);
  const [confirmClear, setConfirmClear] = useState(false);

  const fetchHistory = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.historyList({
        search,
        risk_level: riskFilter,
        scan_mode: modeFilter,
        sort_by: sortBy,
        sort_order: sortOrder,
        page,
        page_size: 10,
      });
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load prediction history.");
    } finally {
      setLoading(false);
    }
  }, [search, riskFilter, modeFilter, sortBy, sortOrder, page]);

  useEffect(() => {
    fetchHistory();
  }, [fetchHistory]);

  const handleDelete = async (id: number) => {
    try {
      await api.deleteHistoryItem(id);
      await fetchHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete record.");
    }
  };

  const handleClearAll = async () => {
    try {
      await api.clearHistory();
      setConfirmClear(false);
      setPage(1);
      await fetchHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear history.");
    }
  };

  return (
    <PageFade className="max-w-[1200px] mx-auto px-4 sm:px-6 py-8 space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-[#0F172A] tracking-tight">
            Prediction History
          </h1>
          <p className="text-sm text-[#475569] mt-1">
            Search, filter, sort, inspect, or remove locally stored job scan records.
          </p>
        </div>

        {data && data.total > 0 && !confirmClear && (
          <button
            type="button"
            onClick={() => setConfirmClear(true)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold border border-[#FECACA] bg-[#FEF2F2] hover:bg-[#FEE2E2] text-[#DC2626] rounded-[10px] self-start transition-colors"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>Clear All History</span>
          </button>
        )}
      </div>

      <AnimatePresence>
        {confirmClear && (
          <motion.div
            initial={{ opacity: 0, y: -6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.16 }}
            className="bg-[#FEF2F2] border border-[#FECACA] rounded-[12px] p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3"
          >
            <p className="text-sm text-[#991B1B] font-medium">
              Permanently delete all stored prediction records from your local history?
            </p>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setConfirmClear(false)}
                className="px-3.5 py-1.5 text-xs font-semibold bg-white border border-[#CBD5E1] rounded-[10px] text-[#0F172A]"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleClearAll}
                className="px-3.5 py-1.5 text-xs font-semibold bg-[#DC2626] hover:bg-[#B91C1C] text-white rounded-[10px]"
              >
                Confirm Clear All
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Filters */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
        <div className="relative lg:col-span-2">
          <Search className="w-4 h-4 text-[#475569] absolute left-3.5 top-3" />
          <input
            type="text"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            placeholder="Search job title, excerpt, or label..."
            className="w-full pl-9 pr-3.5 py-2.5 text-sm border border-[#CBD5E1] rounded-[10px] bg-white focus:outline-none focus:ring-2 focus:ring-[#2563EB]/20 focus:border-[#2563EB]"
          />
        </div>

        <select
          aria-label="Filter by risk level"
          value={riskFilter}
          onChange={(e) => {
            setRiskFilter(e.target.value as RiskLevel | "");
            setPage(1);
          }}
          className="px-3 py-2.5 text-sm border border-[#CBD5E1] rounded-[10px] bg-white"
        >
          <option value="">All Risk Levels</option>
          <option value="High">High Risk</option>
          <option value="Moderate">Moderate Risk</option>
          <option value="Low">Low Risk</option>
        </select>

        <select
          aria-label="Filter by scan mode"
          value={modeFilter}
          onChange={(e) => {
            setModeFilter(e.target.value as ScanMode | "");
            setPage(1);
          }}
          className="px-3 py-2.5 text-sm border border-[#CBD5E1] rounded-[10px] bg-white"
        >
          <option value="">All Scan Modes</option>
          <option value="quick">Quick Scan</option>
          <option value="detailed">Detailed Scan</option>
        </select>

        <select
          aria-label="Sort order"
          value={`${sortBy}:${sortOrder}`}
          onChange={(e) => {
            const [sb, so] = e.target.value.split(":") as [
              "created_at" | "risk_score" | "title",
              "asc" | "desc",
            ];
            setSortBy(sb);
            setSortOrder(so);
            setPage(1);
          }}
          className="px-3 py-2.5 text-sm border border-[#CBD5E1] rounded-[10px] bg-white"
        >
          <option value="created_at:desc">Newest First</option>
          <option value="created_at:asc">Oldest First</option>
          <option value="risk_score:desc">Highest Risk First</option>
          <option value="risk_score:asc">Lowest Risk First</option>
          <option value="title:asc">Title (A–Z)</option>
        </select>
      </div>

      {error && (
        <div className="bg-[#FEF2F2] border border-[#FECACA] text-[#DC2626] rounded-[12px] p-4 text-sm">
          {error}
        </div>
      )}

      <div className="bg-white border border-[#E2E8F0] rounded-[14px] shadow-sm overflow-hidden">
        {loading ? (
          <div className="p-8 text-sm text-[#475569]">Loading prediction history...</div>
        ) : !data || data.items.length === 0 ? (
          <div className="p-10 text-center space-y-3">
            <EmptyAnalyticsIllustration />
            <p className="text-sm font-semibold text-[#0F172A]">No matching records found.</p>
            <p className="text-xs text-[#475569]">
              Run a scan in the Job Scanner or adjust your search filters.
            </p>
            <Link
              to="/scanner"
              className="inline-flex items-center px-4 py-2 bg-[#2563EB] text-white text-xs font-semibold rounded-[10px]"
            >
              Open Job Scanner
            </Link>
          </div>
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead className="bg-[#F8FAFC] text-xs text-[#475569] border-b border-[#E2E8F0]">
                  <tr>
                    <th className="px-4 py-3 font-medium">Job Title</th>
                    <th className="px-4 py-3 font-medium">Mode</th>
                    <th className="px-4 py-3 font-medium">Classification</th>
                    <th className="px-4 py-3 font-medium">Risk</th>
                    <th className="px-4 py-3 font-medium">Level</th>
                    <th className="px-4 py-3 font-medium">Timestamp</th>
                    <th className="px-4 py-3 font-medium text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E8F0]">
                  {data.items.map((item) => (
                    <motion.tr
                      key={item.id}
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      transition={{ duration: 0.16 }}
                      className="hover:bg-[#F8FAFC] transition-colors"
                    >
                      <td className="px-4 py-3 max-w-xs">
                        <p className="font-medium text-[#0F172A] truncate">{item.title}</p>
                        <p className="text-xs text-[#475569] truncate">{item.input_excerpt}</p>
                      </td>
                      <td className="px-4 py-3 capitalize text-[#475569]">{item.scan_mode}</td>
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
                      <td className="px-4 py-3 text-xs text-[#475569] whitespace-nowrap">
                        {new Date(item.created_at).toLocaleString()}
                      </td>
                      <td className="px-4 py-3 text-right whitespace-nowrap">
                        <div className="inline-flex items-center gap-2">
                          <Link
                            to={`/results/${item.id}`}
                            className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium border border-[#CBD5E1] rounded-[8px] text-[#0F172A] hover:bg-[#EFF6FF] hover:border-[#2563EB] hover:text-[#2563EB] transition-colors"
                          >
                            <Eye className="w-3.5 h-3.5" />
                            <span>View</span>
                          </Link>
                          <button
                            type="button"
                            onClick={() => handleDelete(item.id)}
                            aria-label={`Delete record ${item.id}`}
                            className="inline-flex items-center gap-1 px-2 py-1 text-xs font-medium border border-[#FECACA] text-[#DC2626] rounded-[8px] hover:bg-[#FEF2F2] transition-colors"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </td>
                    </motion.tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="px-4 py-3 border-t border-[#E2E8F0] flex items-center justify-between text-xs text-[#475569]">
              <span>
                Page {data.page} of {Math.max(1, data.total_pages)} ({data.total} total)
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="px-3 py-1 border border-[#CBD5E1] rounded-[8px] bg-white disabled:opacity-40"
                >
                  Previous
                </button>
                <button
                  type="button"
                  disabled={page >= data.total_pages}
                  onClick={() => setPage((p) => p + 1)}
                  className="px-3 py-1 border border-[#CBD5E1] rounded-[8px] bg-white disabled:opacity-40"
                >
                  Next
                </button>
              </div>
            </div>
          </>
        )}
      </div>
    </PageFade>
  );
};
