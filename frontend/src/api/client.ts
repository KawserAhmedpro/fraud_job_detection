import type {
  AnalyticsResponse,
  DeleteHistoryResponse,
  HealthResponse,
  HistoryDetailResponse,
  HistoryListResponse,
  MetricsSummaryResponse,
  ModelMetadataResponse,
  PredictRequestPayload,
  PredictResponse,
  RiskLevel,
  ScanMode,
} from "../types/api";

export const API_BASE_URL: string =
  import.meta.env.VITE_API_BASE_URL ??
  (import.meta.env.PROD ? "/api" : "http://127.0.0.1:8000/api");

const SESSION_STORAGE_KEY = "jobshield_session_id";

function getAnonymousSessionId(): string {
  try {
    let existing = window.localStorage.getItem(SESSION_STORAGE_KEY);
    if (existing && /^[A-Za-z0-9_-]{8,64}$/.test(existing)) {
      return existing;
    }
    const generated =
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID().replace(/-/g, "")
        : `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 12)}`;
    window.localStorage.setItem(SESSION_STORAGE_KEY, generated);
    return generated;
  } catch {
    return "anon_fallback_session";
  }
}

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      headers: {
        "Content-Type": "application/json",
        "X-JobShield-Session": getAnonymousSessionId(),
        ...(init?.headers ?? {}),
      },
      ...init,
    });
  } catch {
    throw new ApiError(
      "Cannot reach the JobShield backend API. Confirm the server is running.",
      0
    );
  }

  if (!response.ok) {
    let detailMessage = `Request failed with status ${response.status}`;
    try {
      const body = await response.json();
      if (typeof body?.detail === "string") {
        detailMessage = body.detail;
      } else if (Array.isArray(body?.detail) && body.detail.length > 0) {
        detailMessage = body.detail
          .map((item: { msg?: string }) => item.msg ?? "Invalid input")
          .join("; ");
      }
    } catch {
      // keep default error message
    }
    throw new ApiError(detailMessage, response.status);
  }

  return (await response.json()) as T;
}

export const api = {
  health: () => requestJson<HealthResponse>("/health"),

  predict: (payload: PredictRequestPayload) =>
    requestJson<PredictResponse>("/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  models: () => requestJson<ModelMetadataResponse>("/models"),

  metrics: () => requestJson<MetricsSummaryResponse>("/metrics"),

  analytics: () => requestJson<AnalyticsResponse>("/analytics"),

  historyList: (params: {
    search?: string;
    classification?: string;
    risk_level?: RiskLevel | "";
    scan_mode?: ScanMode | "";
    sort_by?: "created_at" | "risk_score" | "title";
    sort_order?: "asc" | "desc";
    page?: number;
    page_size?: number;
  }) => {
    const query = new URLSearchParams();
    if (params.search?.trim()) query.set("search", params.search.trim());
    if (params.classification) query.set("classification", params.classification);
    if (params.risk_level) query.set("risk_level", params.risk_level);
    if (params.scan_mode) query.set("scan_mode", params.scan_mode);
    if (params.sort_by) query.set("sort_by", params.sort_by);
    if (params.sort_order) query.set("sort_order", params.sort_order);
    query.set("page", String(params.page ?? 1));
    query.set("page_size", String(params.page_size ?? 10));
    return requestJson<HistoryListResponse>(`/history?${query.toString()}`);
  },

  historyDetail: (id: number | string) =>
    requestJson<HistoryDetailResponse>(`/history/${id}`),

  deleteHistoryItem: (id: number) =>
    requestJson<DeleteHistoryResponse>(`/history/${id}`, { method: "DELETE" }),

  clearHistory: () =>
    requestJson<DeleteHistoryResponse>("/history", { method: "DELETE" }),
};
