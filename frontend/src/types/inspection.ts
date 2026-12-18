export type InspectionMode = "thermal" | "el";
export type InspectorStatus = "pending" | "approved" | "needs_onsite" | "rejected";
export type NavSection = "overview" | InspectionMode | "history" | "benchmarks";
export type GenAIProvider = "xai" | "groq" | "gemini" | "openai" | "custom";

export interface GenAIConfig {
  provider: GenAIProvider;
  apiKey: string;
  model: string;
  customBaseUrl: string;
}

export interface HealthStatus {
  status: string;
  thermal_model_ready: boolean;
  el_model_ready: boolean;
  database_engine: "postgresql" | "sqlite" | string;
}

export interface FocusRegion {
  id: number;
  bbox_norm: [number, number, number, number];
  peak_attention: number;
  mean_attention: number;
  area_fraction: number;
}

export interface AIInspectionNote {
  ai_generated?: boolean;
  requires_inspector_approval?: boolean;
  source?: string;
  provider?: string;
  model?: string;
  severity?: string;
  plain_summary?: string;
  observations?: string[];
  confidence_note?: string;
  recommended_actions?: string[];
  disclaimer?: string;
}

export interface InspectionDetail {
  id: number;
  created_at: string;
  inspection_mode: InspectionMode;
  filename: string;
  deployment_mode: string;
  models_used: string[];
  predicted_class_id: number;
  predicted_class: string;
  calibrated_confidence: number;
  severity: "normal" | "low" | "medium" | "high" | "critical" | string;
  calibrated_probabilities: Record<string, number>;
  entropy_ratio: number;
  ensemble_disagreement: number;
  review_flag: boolean;
  review_reasons: string[];
  input_warnings: string[];
  image_metadata: {
    width?: number;
    height?: number;
    mode?: string;
    pixel_std?: number;
  };
  xai_method?: string | null;
  xai_model?: string | null;
  focus_regions: FocusRegion[];
  original_image_base64?: string | null;
  attention_map_base64?: string | null;
  comparison_panel_base64?: string | null;
  ai_inspection_note: AIInspectionNote;
  inference_ms: number;
  inspector_status: InspectorStatus;
  inspector_name?: string | null;
  inspector_notes?: string | null;
  reviewed_at?: string | null;
}

export interface InspectionSummary {
  id: number;
  created_at: string;
  inspection_mode: InspectionMode;
  filename: string;
  predicted_class: string;
  calibrated_confidence: number;
  severity: string;
  review_flag: boolean;
  inspector_status: InspectorStatus;
  inspector_name?: string | null;
  inference_ms: number;
}

export interface SampleItem {
  sample_id: string;
  label: string;
  description: string;
  expected_behavior: string;
  filename: string;
}

export interface PerClassMetric {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface TestModelResult {
  name: string;
  type: "individual" | "soft_voting_ensemble";
  members?: string[];
  temperature?: number;
  ensemble_temperature?: number;
  test_acc: number;
  test_macro_f1: number;
  test_weighted_f1: number;
  test_ece_uncalibrated: number;
  test_ece: number;
  test_brier: number;
  cpu_inference_ms: number;
  weights_size_mb: number;
  param_count?: number;
  per_class: Record<string, PerClassMetric>;
  confusion_matrix: number[][];
}

export interface ResolutionRow {
  config: string;
  val_macro_f1: number;
  test_macro_f1: number;
  test_acc: number;
  cpu_ms: number;
  size_mb: number;
}

export interface ThermalBenchmarksPayload {
  available: boolean;
  test_report: {
    input_mode: string;
    in_channels: number;
    test_samples: number;
    results: TestModelResult[];
  } | null;
  dataset_summary: {
    total_images: number;
    splits: Record<string, number>;
    image_modes: Record<string, number>;
    image_sizes_WxH: Record<string, number>;
  } | null;
  resolution_comparison: ResolutionRow[] | null;
}
