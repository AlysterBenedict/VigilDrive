import { useRef, useState } from "react";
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
      setError(err instanceof Error ? err.message : "Failed to audit curated frames.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <section id="fleet-audit" className="band">
      <div className="container">
        <div className="band-header">
          <div>
            <h2 className="band-title">Batch Audit</h2>
            <p className="band-lead">
              Evaluate up to 32 cabin frames in a single pass for safe-driving rate and latency.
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
              className="btn-outline"
              disabled={loading}
              onClick={() => inputRef.current?.click()}
            >
              Upload batch
            </button>
            <button
              type="button"
              className="btn-primary"
              disabled={loading || samples.length === 0}
              onClick={() => void auditCuratedFleet()}
            >
              {loading ? "Running…" : `Run ${samples.length} samples`}
            </button>
          </div>
        </div>

        {error && <div className="error-line">{error}</div>}

        {batchResult ? (
          <>
            <div className="summary-strip">
              <div>
                <span className="stat-value">{batchResult.safety_score.toFixed(1)}%</span>
                <span className="stat-label">
                  Safe rate ({batchResult.safe_count} of {batchResult.total_frames})
                </span>
              </div>
              <div>
                <span className="stat-value">{batchResult.distracted_count}</span>
                <span className="stat-label">Distracted frames</span>
              </div>
              <div>
                <span className="stat-value" style={{ fontSize: "1.1rem", paddingTop: "0.2rem" }}>
                  {batchResult.top_distraction ?? "None"}
                </span>
                <span className="stat-label">Top distraction</span>
              </div>
              <div>
                <span className="stat-value">{batchResult.total_latency_ms.toFixed(0)} ms</span>
                <span className="stat-label">Total latency</span>
              </div>
            </div>

            <div className="table-scroll">
              <table className="clean-table">
                <thead>
                  <tr>
                    <th>File</th>
                    <th>Class</th>
                    <th>Behavior</th>
                    <th>Risk</th>
                    <th>Confidence</th>
                    <th>Latency</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {batchResult.frames.map((frame) => {
                    const matchedSample = samples.find((s) => s.filename === frame.filename);
                    return (
                      <tr key={frame.filename}>
                        <td className="mono" style={{ fontSize: "0.8rem" }}>
                          {frame.filename}
                        </td>
                        <td className="mono" style={{ fontSize: "0.82rem", color: "var(--fg-muted)" }}>
                          {frame.class_id}
                        </td>
                        <td style={{ fontWeight: 500 }}>{frame.label}</td>
                        <td>
                          <span className="status-line" style={{ fontSize: "0.84rem" }}>
                            <span className={`dot ${frame.risk_tier.toLowerCase()}`} />
                            <span>{frame.risk_tier}</span>
                          </span>
                        </td>
                        <td className="mono">{(frame.confidence * 100).toFixed(1)}%</td>
                        <td className="mono">{frame.latency_ms.toFixed(1)} ms</td>
                        <td style={{ textAlign: "right" }}>
                          {matchedSample ? (
                            <button
                              type="button"
                              className="text-link"
                              onClick={() => {
                                onInspectSample(matchedSample);
                                document.getElementById("inspector")?.scrollIntoView({ behavior: "smooth" });
                              }}
                            >
                              Inspect
                            </button>
                          ) : null}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <div className="empty-note">
            Run <strong>{samples.length} samples</strong> or upload up to 32 images to generate a
            batch breakdown.
          </div>
        )}
      </div>
    </section>
  );
}
