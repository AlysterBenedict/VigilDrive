import { useRef, useState } from "react";
import { FolderUp, Play } from "lucide-react";
import { fetchSampleBlob, predictBatch } from "../api";
import type { BatchPredictionResponse, SampleItem } from "../types";

interface FleetAuditProps {
  samples: SampleItem[];
  onInspectSample: (sample: SampleItem) => void;
}

export function FleetAudit({ samples, onInspectSample }: FleetAuditProps) {
  const [batchResult, setBatchResult] = useState<BatchPredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const runBatchFiles = async (files: File[]) => {
    if (files.length === 0) return;
    setLoading(true);
    setError(null);
    try {
      const res = await predictBatch(files.slice(0, 32), {
        mode: "ensemble",
        tta: false,
        gradcam: false,
      });
      setBatchResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Batch audit failed.");
    } finally {
      setLoading(false);
    }
  };

  const auditCuratedFleet = async () => {
    if (samples.length === 0) return;
    setLoading(true);
    setError(null);
    try {
      const files = await Promise.all(
        samples.map((s) => fetchSampleBlob(s.url, s.filename))
      );
      const res = await predictBatch(files, {
        mode: "ensemble",
        tta: false,
        gradcam: false,
      });
      setBatchResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to audit curated fleet samples.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <section id="fleet-audit" className="band">
      <div className="container">
        <div className="section-header">
          <div>
            <h2 className="section-title">Batch Fleet Audit</h2>
            <p className="section-lead">
              Evaluate up to 32 cabin frames in one pass to calculate fleet safety compliance,
              dominant distraction category, and per-frame risk telemetry.
            </p>
          </div>

          <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
            <input
              ref={inputRef}
              type="file"
              multiple
              accept="image/jpeg,image/png,image/webp"
              style={{ display: "none" }}
              onChange={(e) => {
                const list = e.target.files ? Array.from(e.target.files) : [];
                void runBatchFiles(list);
              }}
            />
            <button
              type="button"
              className="btn-secondary"
              disabled={loading}
              onClick={() => inputRef.current?.click()}
            >
              <FolderUp size={17} />
              <span>Upload Batch (Max 32)</span>
            </button>
            <button
              type="button"
              className="btn-primary"
              disabled={loading || samples.length === 0}
              onClick={() => void auditCuratedFleet()}
            >
              <Play size={16} />
              <span>{loading ? "Auditing..." : `Audit Curated Fleet (${samples.length})`}</span>
            </button>
          </div>
        </div>

        {error && <div className="alert-banner" style={{ marginBottom: "1rem" }}>{error}</div>}

        {batchResult ? (
          <>
            <div className="fleet-summary-grid">
              <div className="metric-cell">
                <span className="metric-cell-value">{batchResult.safety_score.toFixed(1)}%</span>
                <span className="metric-cell-label">
                  Fleet safe-driving rate ({batchResult.safe_count}/{batchResult.total_frames} frames)
                </span>
              </div>
              <div className="metric-cell">
                <span className="metric-cell-value">{batchResult.distracted_count}</span>
                <span className="metric-cell-label">Distracted frames flagged</span>
              </div>
              <div className="metric-cell">
                <span className="metric-cell-value" style={{ fontSize: "1.12rem", paddingTop: "0.3rem" }}>
                  {batchResult.top_distraction ?? "None"}
                </span>
                <span className="metric-cell-label">Most frequent distraction</span>
              </div>
              <div className="metric-cell">
                <span className="metric-cell-value">{batchResult.total_latency_ms.toFixed(0)} ms</span>
                <span className="metric-cell-label">Total GPU batch latency</span>
              </div>
            </div>

            <div className="fleet-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Frame</th>
                    <th>Class</th>
                    <th>Predicted Behavior</th>
                    <th>Risk Tier</th>
                    <th>Confidence</th>
                    <th>Latency</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {batchResult.frames.map((frame) => {
                    const matchedSample = samples.find((s) => s.filename === frame.filename);
                    return (
                      <tr key={frame.filename}>
                        <td className="tabular" style={{ fontSize: "0.8rem" }}>{frame.filename}</td>
                        <td>
                          <span className="class-code-pill">{frame.class_id}</span>
                        </td>
                        <td style={{ fontWeight: 600 }}>{frame.label}</td>
                        <td>
                          <span className={`risk-pill ${frame.risk_tier.toLowerCase()}`}>
                            {frame.risk_tier}
                          </span>
                        </td>
                        <td className="tabular">{(frame.confidence * 100).toFixed(1)}%</td>
                        <td className="tabular">{frame.latency_ms.toFixed(1)} ms</td>
                        <td>
                          {matchedSample ? (
                            <button
                              type="button"
                              className="chip-btn"
                              onClick={() => {
                                onInspectSample(matchedSample);
                                document.getElementById("inspector")?.scrollIntoView({ behavior: "smooth" });
                              }}
                            >
                              Inspect Grad-CAM++
                            </button>
                          ) : (
                            <span style={{ color: "var(--text-muted)", fontSize: "0.8rem" }}>
                              Uploaded batch
                            </span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <div className="panel-plate" style={{ padding: "1.5rem", color: "var(--text-secondary)" }}>
            Click <strong>Audit Curated Fleet ({samples.length})</strong> to evaluate all unseen
            validation and unlabeled test cabin frames through the 4-model ensemble, or upload your own
            batch of cabin images.
          </div>
        )}
      </div>
    </section>
  );
}
