export type ThemeMode = "light" | "dark";
export type RiskTier = "Safe" | "Moderate" | "High" | "Critical";
export type ModelMode = "ensemble" | "fast";

export interface HealthResponse {
  status: string;
  device: string;
  cuda_available: boolean;
  active_ensemble: string;
  member_count: number;
  fast_model: string;
  gradcam_model: string;
  classes: number;
}

export interface ClassProbability {
  class_id: string;
  class_index: number;
  label: string;
  probability: number;
  risk_tier: RiskTier;
}

export interface PredictionResponse {
  class_id: string;
  class_index: number;
  label: string;
  confidence: number;
  risk_tier: RiskTier;
  severity_score: number;
  recommendation: string;
  probabilities: ClassProbability[];
  latency_ms: number;
  device: string;
  model_mode: ModelMode;
  tta_enabled: boolean;
  gradcam_base64: string | null;
  image_width: number;
  image_height: number;
}

export interface BatchFramePrediction {
  filename: string;
  class_id: string;
  label: string;
  confidence: number;
  risk_tier: RiskTier;
  severity_score: number;
  latency_ms: number;
  gradcam_base64: string | null;
}

export interface BatchPredictionResponse {
  total_frames: number;
  safe_count: number;
  distracted_count: number;
  safety_score: number;
  top_distraction: string | null;
  risk_breakdown: Record<RiskTier, number>;
  total_latency_ms: number;
  frames: BatchFramePrediction[];
}

export interface SampleItem {
  filename: string;
  source: string;
  driver_id: string | null;
  true_class_id: string | null;
  true_label: string;
  url: string;
}

export interface ExperimentRun {
  run_id: string;
  iteration: number;
  name: string;
  backbone: string;
  input_size: number;
  channels: number;
  params_millions: number;
  split_protocol: string;
  unseen_driver_accuracy: number;
  raw_single_view_accuracy?: number;
  tta_accuracy?: number;
  macro_f1: number;
  weighted_f1: number;
  log_loss: number;
  ece: number;
  tta_enabled: boolean;
  latency_ms_per_image: number;
  tta_latency_ms_per_image?: number;
  device: string;
  confusion_matrix: number[][];
  per_class_report: Record<
    string,
    {
      precision: number;
      recall: number;
      "f1-score": number;
      support: number;
    }
  >;
  weights?: number[];
  notes?: string;
}

export interface EnsembleMemberSpec {
  run_id: string;
  name: string;
  backbone: string;
  img_size: number;
  weight: number;
  individual_tta_accuracy: number;
  individual_log_loss: number;
  params_millions: number;
  temperature_raw: number;
  temperature_tta: number;
}

export interface ModelInfoResponse {
  champion: ExperimentRun;
  legacy_baseline: ExperimentRun | null;
  ensemble_config: {
    ensemble_run_id: string;
    name: string;
    default_tta: boolean;
    gradcam_member_run_id: string;
    fast_single_member_run_id: string;
    members: EnsembleMemberSpec[];
  };
  experiments: ExperimentRun[];
  class_metadata: Record<
    string,
    {
      class_id: string;
      class_index: number;
      label: string;
      risk_tier: RiskTier;
      severity_score: number;
      recommendation: string;
    }
  >;
  split_summary: {
    raw_csv_rows: number;
    deduplicated_rows: number;
    train_count: number;
    val_count: number;
    train_drivers: string[];
    val_drivers: string[];
    val_class_counts: Record<string, number>;
  };
}
