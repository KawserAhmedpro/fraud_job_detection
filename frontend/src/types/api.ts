export type ScanMode = "quick" | "detailed";
export type RiskLevel = "High" | "Moderate" | "Low";
export type OverallAssessment = "High concern" | "Review recommended" | "Low concern";

export interface PredictRequestPayload {
  scan_mode: ScanMode;
  save_history: boolean;
  full_text?: string;
  title?: string;
  company_profile?: string;
  description?: string;
  requirements?: string;
  benefits?: string;
  location?: string;
  department?: string;
  salary_range?: string;
  employment_type?: string;
  required_experience?: string;
  required_education?: string;
  industry?: string;
  function?: string;
  telecommuting?: number;
  has_company_logo?: number;
  has_questions?: number;
}

export interface FeatureContribution {
  feature: string;
  raw_feature: string;
  category: string;
  feature_value: number;
  weight: number;
  margin_contribution: number;
  direction: "increases_risk" | "decreases_risk";
}

export interface HighlightedPhrase {
  phrase: string;
  term: string;
  start: number;
  end: number;
  direction: "increases_risk" | "decreases_risk";
  margin_contribution: number;
}

export interface WarningIndicator {
  id: string;
  title: string;
  severity: "high" | "medium" | "low";
  matched_text: string;
  matched_evidence: string;
  description: string;
  recommendation: string;
}

export interface RuleEvidenceSpan {
  rule_id: string;
  title: string;
  severity: "high" | "medium" | "low";
  phrase: string;
  start: number;
  end: number;
}

export interface PredictResponse {
  history_id: number | null;
  saved_to_history: boolean;
  scan_mode: ScanMode;
  model_version: string;
  model_name: string;
  classification: "Potentially Fraudulent" | "Likely Legitimate";
  predicted_label: 0 | 1;
  fraud_probability: number;
  risk_score: number;
  risk_level: RiskLevel;
  overall_assessment: OverallAssessment;
  overall_assessment_reason: string;
  disagreement_detected: boolean;
  disagreement_note: string | null;
  threshold_used: number;
  mean_linear_margin: number;
  processing_time_ms: number;
  display_title: string;
  display_text: string;
  top_positive_features: FeatureContribution[];
  top_negative_features: FeatureContribution[];
  highlighted_phrases: HighlightedPhrase[];
  rule_evidence_spans: RuleEvidenceSpan[];
  independent_warnings: WarningIndicator[];
  verification_recommendations: string[];
  disclaimer: string;
  explanation_note: string;
}

export interface HealthResponse {
  status: "ok";
  app_name: string;
  model_version: string;
  loaded_modes: string[];
  thresholds: Record<string, number>;
  database_connected: boolean;
}

export interface ModelModeConfig {
  mode: ScanMode;
  model: string;
  hyperparameters: { C: number; class_weight: string };
  calibration: string;
  selected_threshold: number;
  threshold_strategy: string;
  threshold_rationale: string;
  feature_count: number;
  fit_time_sec: number;
  artifact_path: string;
  max_reload_diff: number;
}

export interface ModelMetadataResponse {
  model_version: string;
  random_state: number;
  dataset: {
    total_rows: number;
    total_columns: number;
    raw_target_counts: Record<string, number>;
    fraud_rate_pct: number;
    imbalance_ratio: number;
  };
  split: {
    dev_rows: number;
    test_rows: number;
    dev_fraud_rate: number;
    test_fraud_rate: number;
    group_overlap_count: number;
  };
  risk_levels: {
    low_max_prob: number;
    moderate_max_prob: string;
    note: string;
  };
  models: Record<ScanMode, ModelModeConfig>;
}

export interface CvComparisonRow {
  mode: ScanMode;
  model: string;
  rank_in_mode: number;
  oof_average_precision: number;
  oof_roc_auc: number;
  accuracy_mean: number;
  accuracy_std: number;
  fraud_precision_mean: number;
  fraud_precision_std: number;
  fraud_recall_mean: number;
  fraud_recall_std: number;
  fraud_f1_mean: number;
  fraud_f1_std: number;
  roc_auc_mean: number;
  roc_auc_std: number;
  average_precision_mean: number;
  average_precision_std: number;
  fit_time_sec_mean: number;
  predict_time_sec_mean: number;
}

export interface CurvePoint {
  x: number;
  y: number;
}

export interface HeldOutTestModeMetrics {
  mode: ScanMode;
  model: string;
  threshold: number;
  test_rows: number;
  test_fraud_count: number;
  accuracy: number;
  fraud_precision: number;
  fraud_recall: number;
  fraud_f1: number;
  roc_auc: number;
  average_precision: number;
  brier_score: number;
  confusion_matrix: number[][];
  classification_report: Record<string, Record<string, number> | number>;
  inference_total_ms: number;
  inference_per_posting_ms: number;
  roc_curve: CurvePoint[];
  pr_curve: CurvePoint[];
  calibration_curve: {
    prob_pred: number[];
    prob_true: number[];
  };
}

export interface CalibratedOOFModeSummary {
  model: string;
  C: number;
  class_weight: string;
  oof_average_precision: number;
  oof_roc_auc: number;
  brier_score: number;
  threshold_analysis: {
    selected_strategy: string;
    selected_threshold: number;
    rationale: string;
    default_050: Record<string, number>;
    max_f1: Record<string, number>;
    max_recall_prec_085: Record<string, number> | null;
  };
}

export interface MetricsSummaryResponse {
  model_version: string;
  dataset: ModelMetadataResponse["dataset"];
  split: ModelMetadataResponse["split"];
  validation_cv_comparison: CvComparisonRow[];
  validation_calibrated_oof: Record<ScanMode, CalibratedOOFModeSummary>;
  held_out_test_evaluation: Record<ScanMode, HeldOutTestModeMetrics>;
}

export interface HistorySummaryItem {
  id: number;
  created_at: string;
  scan_mode: ScanMode;
  title: string;
  company_hint: string;
  input_excerpt: string;
  predicted_label: number;
  classification: string;
  fraud_probability: number;
  risk_score: number;
  risk_level: RiskLevel;
  overall_assessment?: OverallAssessment;
  threshold_used: number;
  model_version: string;
  warning_count: number;
  processing_time_ms: number;
}

export interface HistoryListResponse {
  items: HistorySummaryItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface HistoryDetailResponse extends HistorySummaryItem {
  input_payload: Record<string, unknown>;
  result_payload: PredictResponse;
}

export interface DeleteHistoryResponse {
  deleted: boolean;
  deleted_count: number;
  message: string;
}

export interface AnalyticsResponse {
  is_empty: boolean;
  total_analyzed: number;
  fraudulent_count: number;
  legitimate_count: number;
  avg_risk_score: number;
  risk_distribution: { risk_level: RiskLevel; count: number }[];
  assessment_distribution?: { overall_assessment: OverallAssessment; count: number }[];
  mode_breakdown: { scan_mode: ScanMode; count: number }[];
  daily_trends: {
    date: string;
    total: number;
    fraudulent: number;
    legitimate: number;
    avg_risk_score: number;
  }[];
  recent_predictions: HistorySummaryItem[];
}
