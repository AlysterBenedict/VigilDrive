import { useCallback, useEffect, useRef, useState } from "react";
import { fetchSampleBlob, predictFrame } from "../api";
import type { ModelMode, PredictionResponse, SampleItem } from "../types";

interface BehaviorInspectorProps {
  samples: SampleItem[];
  externalSample: SampleItem | null;
}

type InputTab = "upload" | "samples" | "webcam";

const MODE_LABELS: Record<ModelMode, string> = {
  ensemble: "4-Model Ensemble",
  fast: "Fast Single (ConvNeXt-Base CLIP)",
};

export function BehaviorInspector({ samples, externalSample }: BehaviorInspectorProps) {
  const [tab, setTab] = useState<InputTab>("samples");
  const [mode, setMode] = useState<ModelMode>("ensemble");
  const [tta, setTta] = useState(false);

  const [samplePreviewUrl, setSamplePreviewUrl] = useState<string | null>(null);
  const [sampleFile, setSampleFile] = useState<File | null>(null);
  const [selectedSampleFn, setSelectedSampleFn] = useState<string | null>(null);

  const [uploadedPreviewUrl, setUploadedPreviewUrl] = useState<string | null>(null);
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);

  const [samplePrediction, setSamplePrediction] = useState<PredictionResponse | null>(null);
  const [uploadPrediction, setUploadPrediction] = useState<PredictionResponse | null>(null);
  const [webcamPrediction, setWebcamPrediction] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const modeRef = useRef<ModelMode>(mode);
  const ttaRef = useRef<boolean>(tta);
  const [webcamActive, setWebcamActive] = useState(false);
  const [webcamError, setWebcamError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const objectUrlRef = useRef<string | null>(null);

  const activeFile = tab === "upload" ? uploadedFile : sampleFile;
  const prediction =
    tab === "upload"
      ? uploadPrediction
      : tab === "webcam"
        ? webcamPrediction
        : samplePrediction;

  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);

  useEffect(() => {
    ttaRef.current = tta;
  }, [tta]);

  const runInference = useCallback(
    async (
      file: File,
      opts: { mode: ModelMode; tta: boolean; target: "samples" | "upload" }
    ) => {
      setLoading(true);
      setError(null);
      try {
        const res = await predictFrame(file, file.name, {
          mode: opts.mode,
          tta: opts.tta,
          gradcam: false,
        });
        if (opts.target === "upload") {
          setUploadPrediction(res);
        } else {
          setSamplePrediction(res);
        }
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
      setSamplePreviewUrl(sample.url);
      try {
        const file = await fetchSampleBlob(sample.url, sample.filename);
        setSampleFile(file);
        await runInference(file, {
          mode: modeRef.current,
          tta: ttaRef.current,
          target: "samples",
        });
      } catch (err) {
        setError(err instanceof Error ? err.message : "Could not load sample image.");
      }
    },
    [runInference]
  );

  useEffect(() => {
    if (samples.length > 0 && !sampleFile && !externalSample) {
      const initial = samples.find((s) => s.true_class_id === "c1") ?? samples[0];
      void loadSample(initial);
    }
  }, [samples, sampleFile, externalSample, loadSample]);

  useEffect(() => {
    if (externalSample) {
      stopWebcam();
      setTab("samples");
      void loadSample(externalSample);
    }
  }, [externalSample]);

  useEffect(() => {
    if (tab !== "webcam" && activeFile) {
      void runInference(activeFile, { mode, tta, target: tab });
    }
  }, [mode, tta]);

  const handleUploadedFile = (file: File) => {
    stopWebcam();
    if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    const url = URL.createObjectURL(file);
    objectUrlRef.current = url;
    setUploadedPreviewUrl(url);
    setUploadedFile(file);
    setTab("upload");
    void runInference(file, { mode: modeRef.current, tta: ttaRef.current, target: "upload" });
  };

  const clearUploadedFile = () => {
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    setUploadedPreviewUrl(null);
    setUploadedFile(null);
    setUploadPrediction(null);
    setError(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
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

  useEffect(() => {
    if (tab !== "webcam" || !webcamActive) return;
    let cancelled = false;
    let inFlight = false;

    const timer = window.setInterval(() => {
      if (cancelled || inFlight || !videoRef.current || !canvasRef.current) return;
      const video = videoRef.current;
      if (video.readyState < 2 || video.videoWidth === 0) return;

      const canvas = canvasRef.current;
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      const requestedMode = modeRef.current;
      const requestedTta = ttaRef.current;
      inFlight = true;
      canvas.toBlob(
        async (blob) => {
          if (!blob || cancelled) {
            inFlight = false;
            return;
          }
          try {
            const res = await predictFrame(blob, "webcam.jpg", {
              mode: requestedMode,
              tta: requestedTta,
              gradcam: false,
            });
            if (!cancelled) {
              setWebcamPrediction(res);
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

  return (
    <section id="inspector" className="band">
      <div className="container">
        <div className="band-header">
          <div>
            <h2 className="band-title">Inspector</h2>
            <p className="band-lead">
              Choose a sample frame, upload an image, or run your webcam using either mode.
            </p>
          </div>
        </div>

        <div className="inspector-grid">
          {/* Left Source & Viewport */}
          <div>
            <div className="underline-tabs" role="tablist" aria-label="Image source">
              <button
                type="button"
                role="tab"
                aria-selected={tab === "samples"}
                className={`underline-tab ${tab === "samples" ? "active" : ""}`}
                onClick={() => {
                  stopWebcam();
                  setTab("samples");
                }}
              >
                Samples ({samples.length})
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={tab === "upload"}
                className={`underline-tab ${tab === "upload" ? "active" : ""}`}
                onClick={() => {
                  stopWebcam();
                  setTab("upload");
                }}
              >
                Upload
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={tab === "webcam"}
                className={`underline-tab ${tab === "webcam" ? "active" : ""}`}
                onClick={() => setTab("webcam")}
              >
                Webcam
              </button>
            </div>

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
                  {webcamActive && (
                    <span className="webcam-caption">
                      {MODE_LABELS[mode]}
                      {tta ? " · 4-View TTA" : ""}
                    </span>
                  )}
                  {!webcamActive && (
                    <div style={{ textAlign: "center", padding: "2rem" }}>
                      <p
                        style={{
                          color: "var(--fg-secondary)",
                          marginBottom: "1.25rem",
                          maxWidth: "42ch",
                          fontSize: "0.94rem",
                        }}
                      >
                        Frames are analyzed locally using <strong>{MODE_LABELS[mode]}</strong>
                        {tta ? " with 4-View TTA" : ""} and are never stored.
                      </p>
                      <button type="button" className="btn-primary" onClick={startWebcam}>
                        Start camera
                      </button>
                      {webcamError && (
                        <p className="error-line" style={{ marginTop: "1rem", textAlign: "left" }}>
                          {webcamError}
                        </p>
                      )}
                    </div>
                  )}
                  {webcamActive && (
                    <button
                      type="button"
                      className="btn-outline"
                      onClick={stopWebcam}
                      style={{
                        position: "absolute",
                        bottom: "0.85rem",
                        right: "0.85rem",
                        backgroundColor: "rgba(0,0,0,0.72)",
                        color: "#fff",
                        borderColor: "rgba(255,255,255,0.35)",
                      }}
                    >
                      Stop camera
                    </button>
                  )}
                </>
              ) : tab === "upload" ? (
                uploadedPreviewUrl ? (
                  <img src={uploadedPreviewUrl} alt="Uploaded driver frame under inspection" />
                ) : (
                  <div
                    className={`viewport-dropzone ${dragging ? "dragging" : ""}`}
                    role="button"
                    tabIndex={0}
                    aria-label="Upload a driver image"
                    onClick={() => fileInputRef.current?.click()}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        fileInputRef.current?.click();
                      }
                    }}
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
                    <svg
                      className="viewport-dropzone-icon"
                      width="32"
                      height="32"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="1.5"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                    >
                      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                      <polyline points="17 8 12 3 7 8" />
                      <line x1="12" y1="3" x2="12" y2="15" />
                    </svg>
                    <h3 className="viewport-dropzone-title">Upload a driver image</h3>
                    <p className="viewport-dropzone-desc">
                      Drop a JPEG, PNG, or WebP frame here, or browse from your device.
                    </p>
                    <button
                      type="button"
                      className="btn-primary"
                      onClick={(e) => {
                        e.stopPropagation();
                        fileInputRef.current?.click();
                      }}
                    >
                      Browse file
                    </button>
                  </div>
                )
              ) : samplePreviewUrl ? (
                <img src={samplePreviewUrl} alt="Cabin frame under inspection" />
              ) : (
                <span style={{ color: "var(--fg-muted)" }}>Select a sample frame</span>
              )}
            </div>

            {tab === "upload" && uploadedPreviewUrl && (
              <div
                className={`dropzone-area ${dragging ? "dragging" : ""}`}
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
                <span style={{ fontSize: "0.88rem", color: "var(--fg-secondary)" }}>
                  Drop another JPEG, PNG, or WebP image to replace
                </span>
                <div style={{ display: "flex", alignItems: "center", gap: "0.75rem" }}>
                  <button
                    type="button"
                    className="text-link"
                    onClick={clearUploadedFile}
                  >
                    Clear
                  </button>
                  <button
                    type="button"
                    className="btn-outline"
                    style={{ padding: "0.45rem 1rem", fontSize: "0.84rem" }}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    Browse file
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

          {/* Right Mode Controls & Output */}
          <div>
            <div className="console-controls">
              <div style={{ display: "flex", gap: "1.25rem" }} role="group" aria-label="Inference mode">
                <button
                  type="button"
                  className={`underline-tab ${mode === "ensemble" ? "active" : ""}`}
                  onClick={() => setMode("ensemble")}
                >
                  4-Model Ensemble
                </button>
                <button
                  type="button"
                  className={`underline-tab ${mode === "fast" ? "active" : ""}`}
                  onClick={() => setMode("fast")}
                >
                  Fast Single
                </button>
              </div>

              <label className="tta-toggle">
                <input
                  type="checkbox"
                  checked={tta}
                  onChange={(e) => setTta(e.target.checked)}
                />
                <span>4-View TTA</span>
              </label>
            </div>

            <p className="tta-note">
              <strong>4-View TTA</strong> works alongside either mode above — it evaluates 4 slight
              crop and brightness views (never mirrored left/right) and averages the prediction for
              steadier accuracy at a small speed cost.
            </p>

            {error && <div className="error-line">{error}</div>}

            <div className="verdict-block">
              <div className="verdict-top">
                <span className="status-line">
                  <span className={`dot ${prediction ? riskClass : "safe"}`} />
                  <span>
                    <span className="mono">{prediction ? prediction.class_id : "--"}</span> ·{" "}
                    {prediction ? `${prediction.risk_tier} risk` : "Ready"}
                  </span>
                </span>
                <span className="verdict-confidence">
                  {loading
                    ? "…"
                    : prediction
                      ? `${(prediction.confidence * 100).toFixed(1)}%`
                      : "--"}
                </span>
              </div>

              <h3 className="verdict-title">
                {prediction ? prediction.label : "Awaiting frame"}
              </h3>

              <p className="verdict-desc">
                {prediction
                  ? prediction.recommendation
                  : "Pick a sample frame, upload an image, or start your webcam."}
              </p>

              {prediction && (
                <div className="verdict-meta">
                  <span className="mono">{prediction.latency_ms.toFixed(1)} ms</span>
                  <span>
                    {prediction.model_mode === "ensemble" ? "4-Model Ensemble" : "Fast Single"}
                    {prediction.tta_enabled ? " + TTA" : ""}
                  </span>
                  <span>{prediction.device}</span>
                  <span className="mono">
                    {prediction.image_width}×{prediction.image_height}
                  </span>
                </div>
              )}
            </div>

            <div className="prob-list">
              <div className="prob-header">
                <span>Class probabilities</span>
                <span className="mono">10 classes</span>
              </div>
              {(prediction?.probabilities ?? []).map((item, idx) => {
                const pct = item.probability * 100;
                return (
                  <div key={item.class_id} className={`prob-item ${idx === 0 ? "leading" : ""}`}>
                    <span className="mono" style={{ fontSize: "0.75rem", color: "var(--fg-muted)" }}>
                      {item.class_id}
                    </span>
                    <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {item.label}
                    </span>
                    <div className="prob-track" aria-hidden="true">
                      <div className="prob-bar" style={{ width: `${Math.max(pct, 1)}%` }} />
                    </div>
                    <span className="prob-pct">{pct.toFixed(1)}%</span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
