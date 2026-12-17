import { useCallback, useEffect, useRef, useState } from "react";
import {
  Camera,
  CameraOff,
  Columns2,
  Eye,
  ImageUp,
  Layers,
  ShieldAlert,
  ShieldCheck,
  Zap,
} from "lucide-react";
import { fetchSampleBlob, predictFrame } from "../api";
import type { ModelMode, PredictionResponse, SampleItem } from "../types";

interface BehaviorInspectorProps {
  samples: SampleItem[];
  externalSample: SampleItem | null;
}

type InputTab = "upload" | "samples" | "webcam";

export function BehaviorInspector({ samples, externalSample }: BehaviorInspectorProps) {
  const [tab, setTab] = useState<InputTab>("samples");
  const [mode, setMode] = useState<ModelMode>("ensemble");
  const [tta, setTta] = useState(false);
  const [gradcamEnabled, setGradcamEnabled] = useState(true);
  const [overlayOpacity, setOverlayOpacity] = useState(85);
  const [splitCompare, setSplitCompare] = useState(false);

  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [activeFile, setActiveFile] = useState<File | null>(null);
  const [selectedSampleFn, setSelectedSampleFn] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Webcam state
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [webcamActive, setWebcamActive] = useState(false);
  const [webcamError, setWebcamError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const objectUrlRef = useRef<string | null>(null);

  const runInference = useCallback(
    async (file: File, opts: { mode: ModelMode; tta: boolean; gradcam: boolean }) => {
      setLoading(true);
      setError(null);
      try {
        const res = await predictFrame(file, file.name, opts);
        setPrediction(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Prediction failed.");
      } finally {
        setLoading(false);
      }
    },
    []
  );

  const loadSample = useCallback(
    async (sample: SampleItem) => {
      setSelectedSampleFn(sample.filename);
      setPreviewUrl(sample.url);
      try {
        const file = await fetchSampleBlob(sample.url, sample.filename);
        setActiveFile(file);
        await runInference(file, { mode, tta, gradcam: gradcamEnabled });
      } catch (err) {
        setError(err instanceof Error ? err.message : "Could not load sample image.");
      }
    },
    [gradcamEnabled, mode, runInference, tta]
  );

  // Initialize first sample on mount
  useEffect(() => {
    if (samples.length > 0 && !activeFile && !externalSample) {
      const initial = samples.find((s) => s.true_class_id === "c1") ?? samples[0];
      void loadSample(initial);
    }
  }, [samples, activeFile, externalSample, loadSample]);

  // Respond when hero or fleet audit sends a sample here
  useEffect(() => {
    if (externalSample) {
      stopWebcam();
      setTab("samples");
      void loadSample(externalSample);
    }
  }, [externalSample]);

  // Re-run inference when mode, TTA, or Grad-CAM toggles change on an uploaded/sample file
  useEffect(() => {
    if (tab !== "webcam" && activeFile) {
      void runInference(activeFile, { mode, tta, gradcam: gradcamEnabled });
    }
  }, [mode, tta, gradcamEnabled]);

  const handleUploadedFile = (file: File) => {
    stopWebcam();
    if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    const url = URL.createObjectURL(file);
    objectUrlRef.current = url;
    setSelectedSampleFn(null);
    setPreviewUrl(url);
    setActiveFile(file);
    setTab("upload");
    void runInference(file, { mode, tta, gradcam: gradcamEnabled });
  };

  const stopWebcam = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setWebcamActive(false);
  }, []);

  const startWebcam = async () => {
    setWebcamError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setWebcamActive(true);
    } catch (err) {
      setWebcamError(
        err instanceof Error
          ? `Camera unavailable: ${err.message}`
          : "Camera permission denied or unavailable."
      );
      setWebcamActive(false);
    }
  };

  // Live webcam inference loop (uses fast mode without TTA for low latency)
  useEffect(() => {
    if (tab !== "webcam" || !webcamActive) return;
    let cancelled = false;
    let inFlight = false;

    const timer = window.setInterval(async () => {
      if (cancelled || inFlight || !videoRef.current || !canvasRef.current) return;
      const video = videoRef.current;
      if (video.readyState < 2 || video.videoWidth === 0) return;

      const canvas = canvasRef.current;
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      inFlight = true;
      canvas.toBlob(
        async (blob) => {
          if (!blob || cancelled) {
            inFlight = false;
            return;
          }
          try {
            const res = await predictFrame(blob, "webcam.jpg", {
              mode: "fast",
              tta: false,
              gradcam: false,
            });
            if (!cancelled) {
              setPrediction(res);
              setError(null);
            }
          } catch (err) {
            if (!cancelled) {
              setError(err instanceof Error ? err.message : "Webcam inference error.");
            }
          } finally {
            inFlight = false;
          }
        },
        "image/jpeg",
        0.85
      );
    }, 650);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [tab, webcamActive]);

  useEffect(() => {
    return () => {
      stopWebcam();
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    };
  }, [stopWebcam]);

  const riskClass = prediction ? prediction.risk_tier.toLowerCase() : "safe";
  const showCamOverlay = Boolean(
    tab !== "webcam" && gradcamEnabled && prediction?.gradcam_base64
  );

  return (
    <section id="inspector" className="band">
      <div className="container">
        <div className="section-header">
          <div>
            <h2 className="section-title">Live Driver Behavior Inspector</h2>
            <p className="section-lead">
              Test any cabin photograph, switch through 12 curated frames from unseen drivers, or
              stream a live browser webcam with adjustable Grad-CAM++ pixel attention.
            </p>
          </div>
        </div>

        <div className="inspector-grid">
          {/* Left Optical Viewport */}
          <div className="panel-plate">
            <div className="panel-toolbar">
              <div className="segmented-control" role="tablist" aria-label="Image source">
                <button
                  type="button"
                  role="tab"
                  aria-selected={tab === "samples"}
                  className={`segmented-btn ${tab === "samples" ? "active" : ""}`}
                  onClick={() => {
                    stopWebcam();
                    setTab("samples");
                  }}
                >
                  <Layers size={15} />
                  <span>Curated Samples ({samples.length})</span>
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={tab === "upload"}
                  className={`segmented-btn ${tab === "upload" ? "active" : ""}`}
                  onClick={() => {
                    stopWebcam();
                    setTab("upload");
                  }}
                >
                  <ImageUp size={15} />
                  <span>Upload Image</span>
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={tab === "webcam"}
                  className={`segmented-btn ${tab === "webcam" ? "active" : ""}`}
                  onClick={() => setTab("webcam")}
                >
                  <Camera size={15} />
                  <span>Live Webcam</span>
                </button>
              </div>

              {tab !== "webcam" && prediction?.gradcam_base64 && (
                <button
                  type="button"
                  className={`chip-btn ${splitCompare ? "active" : ""}`}
                  onClick={() => setSplitCompare((s) => !s)}
                >
                  <Columns2 size={14} style={{ verticalAlign: "-2px", marginRight: 5 }} />
                  <span>{splitCompare ? "Single Frame" : "Split Compare"}</span>
                </button>
              )}
            </div>

            <div className="viewport-stage">
              {tab === "webcam" ? (
                <>
                  <video
                    ref={videoRef}
                    muted
                    playsInline
                    style={{ display: webcamActive ? "block" : "none" }}
                  />
                  <canvas ref={canvasRef} style={{ display: "none" }} />
                  {!webcamActive && (
                    <div style={{ textAlign: "center", padding: "2rem" }}>
                      <p style={{ color: "var(--text-secondary)", marginBottom: "1rem" }}>
                        Stream your camera locally using the Fast Single Model (ConvNeXt-Base CLIP).
                        Frames are processed in-memory and never stored.
                      </p>
                      <button type="button" className="btn-primary" onClick={startWebcam}>
                        <Camera size={17} />
                        <span>Start Live Camera</span>
                      </button>
                      {webcamError && (
                        <p className="alert-banner" style={{ marginTop: "1rem" }}>
                          {webcamError}
                        </p>
                      )}
                    </div>
                  )}
                  {webcamActive && (
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={stopWebcam}
                      style={{ position: "absolute", bottom: "0.85rem", right: "0.85rem" }}
                    >
                      <CameraOff size={16} />
                      <span>Stop Camera</span>
                    </button>
                  )}
                </>
              ) : splitCompare && previewUrl && showCamOverlay ? (
                <div className="split-compare-grid">
                  <div className="split-pane">
                    <img src={previewUrl} alt="Original cabin frame" />
                    <span className="pane-tag">Raw Cabin Input</span>
                  </div>
                  <div className="split-pane">
                    <img
                      src={`data:image/png;base64,${prediction?.gradcam_base64}`}
                      alt="Grad-CAM++ spatial attention"
                    />
                    <span className="pane-tag">Grad-CAM++ Attention</span>
                  </div>
                </div>
              ) : previewUrl ? (
                <>
                  <img src={previewUrl} alt="Active cabin frame under inspection" />
                  {showCamOverlay && !splitCompare && (
                    <img
                      src={`data:image/png;base64,${prediction?.gradcam_base64}`}
                      alt="Grad-CAM++ attention overlay"
                      style={{
                        position: "absolute",
                        inset: 0,
                        width: "100%",
                        height: "100%",
                        objectFit: "contain",
                        opacity: overlayOpacity / 100,
                        pointerEvents: "none",
                      }}
                    />
                  )}
                </>
              ) : (
                <span style={{ color: "var(--text-muted)" }}>Select a sample or drop an image</span>
              )}
            </div>

            {tab !== "webcam" && (
              <div className="gradcam-controls">
                <label className="toggle-switch">
                  <input
                    type="checkbox"
                    checked={gradcamEnabled}
                    onChange={(e) => setGradcamEnabled(e.target.checked)}
                  />
                  <Eye size={15} />
                  <span>Grad-CAM++ Overlay</span>
                </label>

                <label
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: "0.55rem",
                    fontSize: "0.82rem",
                    color: "var(--text-secondary)",
                    opacity: gradcamEnabled && !splitCompare ? 1 : 0.45,
                  }}
                >
                  <span>Overlay Opacity</span>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    value={overlayOpacity}
                    disabled={!gradcamEnabled || splitCompare}
                    onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                    className="opacity-slider"
                  />
                  <span className="tabular">{overlayOpacity}%</span>
                </label>
              </div>
            )}

            {tab === "upload" && (
              <div className="dropzone-overlay">
                <div
                  className={`dropzone-box ${dragging ? "dragging" : ""}`}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragging(true);
                  }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragging(false);
                    const f = e.dataTransfer.files?.[0];
                    if (f) handleUploadedFile(f);
                  }}
                >
                  <span style={{ fontSize: "0.88rem", color: "var(--text-secondary)" }}>
                    Drop a JPEG, PNG, or WebP cabin photo here
                  </span>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/jpeg,image/png,image/webp"
                    style={{ display: "none" }}
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) handleUploadedFile(f);
                    }}
                  />
                  <button
                    type="button"
                    className="btn-secondary"
                    style={{ padding: "0.45rem 0.85rem", fontSize: "0.84rem" }}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    Browse File
                  </button>
                </div>
              </div>
            )}

            {tab === "samples" && (
              <div className="sample-strip" role="listbox" aria-label="Curated cabin frames">
                {samples.map((s) => (
                  <button
                    key={s.filename}
                    type="button"
                    role="option"
                    aria-selected={selectedSampleFn === s.filename}
                    className={`sample-thumb ${selectedSampleFn === s.filename ? "active" : ""}`}
                    onClick={() => void loadSample(s)}
                  >
                    <img src={s.url} alt={s.true_label} loading="lazy" />
                    <span className="sample-thumb-label">
                      {s.true_class_id ? `${s.true_class_id} · ${s.true_label}` : s.true_label}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Right Telemetry & Probability Console */}
          <div className="panel-plate">
            <div className="panel-toolbar">
              <div className="segmented-control" role="group" aria-label="Inference mode">
                <button
                  type="button"
                  className={`segmented-btn ${mode === "ensemble" ? "active" : ""}`}
                  onClick={() => setMode("ensemble")}
                >
                  <ShieldCheck size={15} />
                  <span>Champion Ensemble</span>
                </button>
                <button
                  type="button"
                  className={`segmented-btn ${mode === "fast" ? "active" : ""}`}
                  onClick={() => setMode("fast")}
                >
                  <Zap size={15} />
                  <span>Fast Single</span>
                </button>
              </div>

              <label className="toggle-switch">
                <input
                  type="checkbox"
                  checked={tta}
                  disabled={tab === "webcam"}
                  onChange={(e) => setTta(e.target.checked)}
                />
                <span>4-View TTA</span>
              </label>
            </div>

            <div className="telemetry-body">
              {error && <div className="alert-banner">{error}</div>}

              <div className="verdict-box">
                <div className="verdict-headline">
                  <div style={{ display: "flex", alignItems: "center", gap: "0.55rem" }}>
                    <span className="class-code-pill">
                      {prediction ? prediction.class_id : "--"}
                    </span>
                    <span className={`risk-pill ${riskClass}`}>
                      {prediction?.risk_tier === "Safe" ? (
                        <ShieldCheck size={13} />
                      ) : (
                        <ShieldAlert size={13} />
                      )}
                      <span>{prediction ? `${prediction.risk_tier} Risk` : "Ready"}</span>
                    </span>
                  </div>

                  <span className="tabular" style={{ fontWeight: 700, fontSize: "1.1rem" }}>
                    {loading
                      ? "Classifying..."
                      : prediction
                        ? `${(prediction.confidence * 100).toFixed(1)}%`
                        : "--"}
                  </span>
                </div>

                <h3 className="verdict-label">
                  {prediction ? prediction.label : "Awaiting cabin frame"}
                </h3>

                <p className="verdict-rec">
                  {prediction
                    ? prediction.recommendation
                    : "Choose a curated sample frame or upload an image to inspect calibrated probabilities."}
                </p>

                {prediction && (
                  <div className="verdict-meta-row">
                    <span className="tabular">Latency: {prediction.latency_ms.toFixed(1)} ms</span>
                    <span>Mode: {prediction.model_mode === "ensemble" ? "4-Model Ensemble" : "Fast Single"}</span>
                    <span>Device: {prediction.device}</span>
                    <span className="tabular">
                      {prediction.image_width}×{prediction.image_height}px
                    </span>
                  </div>
                )}
              </div>

              <div>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    marginBottom: "0.55rem",
                    fontSize: "0.82rem",
                    fontWeight: 700,
                    color: "var(--text-secondary)",
                  }}
                >
                  <span>10-Class Calibrated Probability Readout</span>
                  <span className="tabular">Sum = 100.0%</span>
                </div>

                <div className="prob-matrix">
                  {(prediction?.probabilities ?? []).map((item, idx) => {
                    const pct = item.probability * 100;
                    return (
                      <div key={item.class_id} className={`prob-row ${idx === 0 ? "leading" : ""}`}>
                        <span className="tabular" style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                          {item.class_id}
                        </span>
                        <span className="prob-name">{item.label}</span>
                        <div className="prob-track" aria-hidden="true">
                          <div
                            className="prob-fill"
                            style={{ width: `${Math.max(pct, 1.5)}%` }}
                          />
                        </div>
                        <span className="tabular prob-pct">{pct.toFixed(1)}%</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
