import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { Eye, EyeOff, ScanSearch, BarChart3 } from "lucide-react";
import { fetchSampleBlob, predictFrame } from "../api";
import type { ModelInfoResponse, PredictionResponse, SampleItem } from "../types";

interface HeroStageProps {
  samples: SampleItem[];
  modelInfo: ModelInfoResponse | null;
  onInspectSample: (sample: SampleItem) => void;
}

export function HeroStage({ samples, modelInfo, onInspectSample }: HeroStageProps) {
  const heroPresets = samples.filter((s) =>
    ["c0", "c1", "c6"].includes(s.true_class_id ?? "")
  );
  const displaySamples = heroPresets.length >= 3 ? heroPresets.slice(0, 3) : samples.slice(0, 3);

  const [selectedIdx, setSelectedIdx] = useState(1 < displaySamples.length ? 1 : 0);
  const [showOverlay, setShowOverlay] = useState(true);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);

  const activeSample = displaySamples[selectedIdx] ?? displaySamples[0];

  useEffect(() => {
    if (!activeSample) return;
    let cancelled = false;
    setLoading(true);
    fetchSampleBlob(activeSample.url, activeSample.filename)
      .then((file) =>
        predictFrame(file, activeSample.filename, {
          mode: "ensemble",
          tta: false,
          gradcam: true,
        })
      )
      .then((res) => {
        if (!cancelled) setPrediction(res);
      })
      .catch(() => {
        if (!cancelled) setPrediction(null);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeSample?.filename]);

  const championAcc = modelInfo
    ? `${(modelInfo.champion.unseen_driver_accuracy * 100).toFixed(2)}%`
    : "94.52%";
  const legacyAcc = modelInfo?.legacy_baseline
    ? `${(modelInfo.legacy_baseline.unseen_driver_accuracy * 100).toFixed(2)}%`
    : "54.26%";
  const championLoss = modelInfo ? modelInfo.champion.log_loss.toFixed(3) : "0.231";

  const riskClass = prediction ? prediction.risk_tier.toLowerCase() : "safe";

  return (
    <section id="top" className="hero-section">
      <div className="container hero-grid">
        <motion.div
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45, ease: [0.16, 1, 0.3, 1] }}
        >
          <h1 className="hero-title">
            Know what the driver&apos;s hands and gaze are doing on drivers the model never saw.
          </h1>
          <p className="hero-copy">
            VigilDrive replaces leaky 64×64 frame-memorizing CNNs with a calibrated 4-family ensemble
            (ConvNeXt-Small, EVA-02 MIM ViT, CAFormer-S36, and LAION-2B CLIP ConvNeXt-Base) trained
            strictly under driver-disjoint validation with pixel-level Grad-CAM++ attention.
          </p>

          <div className="hero-actions">
            <a href="#inspector" className="btn-primary">
              <ScanSearch size={18} />
              <span>Inspect a cabin frame</span>
            </a>
            <a href="#benchmarks" className="btn-secondary">
              <BarChart3 size={18} />
              <span>Audit unseen-driver benchmarks</span>
            </a>
          </div>

          <div className="hero-ledger" aria-label="Verified unseen-driver generalization summary">
            <div className="hero-ledger-cell">
              <span className="ledger-value">{championAcc}</span>
              <span className="ledger-label">Unseen-driver accuracy (up from {legacyAcc})</span>
            </div>
            <div className="hero-ledger-cell">
              <span className="ledger-value">{championLoss}</span>
              <span className="ledger-label">Multi-class log-loss (down from 2.675)</span>
            </div>
            <div className="hero-ledger-cell">
              <span className="ledger-value">
                {prediction ? `${prediction.latency_ms.toFixed(0)} ms` : "10 classes"}
              </span>
              <span className="ledger-label">
                {prediction ? `Live inference on ${prediction.device}` : "Safe + 9 distraction states"}
              </span>
            </div>
          </div>
        </motion.div>

        <motion.div
          className="specimen-stage"
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.08, ease: [0.16, 1, 0.3, 1] }}
        >
          <div className="specimen-bar">
            <div className="specimen-presets" role="group" aria-label="Unseen validation driver specimens">
              {displaySamples.map((s, idx) => (
                <button
                  key={s.filename}
                  type="button"
                  className={`chip-btn ${idx === selectedIdx ? "active" : ""}`}
                  onClick={() => setSelectedIdx(idx)}
                >
                  {s.true_label}
                </button>
              ))}
            </div>

            <button
              type="button"
              className="chip-btn"
              onClick={() => setShowOverlay((v) => !v)}
              aria-pressed={showOverlay}
            >
              {showOverlay ? <Eye size={13} style={{ verticalAlign: "-2px", marginRight: 5 }} /> : <EyeOff size={13} style={{ verticalAlign: "-2px", marginRight: 5 }} />}
              <span>Grad-CAM++ {showOverlay ? "On" : "Off"}</span>
            </button>
          </div>

          <div className="specimen-frame-wrap">
            {activeSample ? (
              <>
                <img
                  src={activeSample.url}
                  alt={`Cabin specimen ${activeSample.true_label}`}
                />
                {prediction?.gradcam_base64 && (
                  <img
                    className="specimen-overlay-img"
                    src={`data:image/png;base64,${prediction.gradcam_base64}`}
                    alt="Grad-CAM++ pixel attention overlay"
                    style={{ opacity: showOverlay ? 0.92 : 0 }}
                  />
                )}
              </>
            ) : (
              <div style={{ padding: "2rem", color: "var(--text-muted)" }}>
                Loading live specimen...
              </div>
            )}
          </div>

          <div className="specimen-footer">
            <div className="specimen-verdict">
              <span className="class-code-pill">
                {prediction ? prediction.class_id : activeSample?.true_class_id ?? "--"}
              </span>
              <strong>
                {loading
                  ? "Running ensemble..."
                  : prediction
                    ? prediction.label
                    : activeSample?.true_label ?? "Awaiting frame"}
              </strong>
              {prediction && (
                <span className={`risk-pill ${riskClass}`}>
                  {prediction.risk_tier} · {(prediction.confidence * 100).toFixed(1)}%
                </span>
              )}
            </div>

            {activeSample && (
              <button
                type="button"
                className="chip-btn"
                onClick={() => {
                  onInspectSample(activeSample);
                  document.getElementById("inspector")?.scrollIntoView({ behavior: "smooth" });
                }}
              >
                Open in Inspector
              </button>
            )}
          </div>
        </motion.div>
      </div>
    </section>
  );
}
