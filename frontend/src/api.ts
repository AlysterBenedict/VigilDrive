import type {
  BatchPredictionResponse,
  HealthResponse,
  ModelInfoResponse,
  ModelMode,
  PredictionResponse,
  SampleItem,
} from "./types";

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
  } catch {
    // fallback to statusText
  }
  return `Request failed (${res.status} ${res.statusText})`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/api/health");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchModelInfo(): Promise<ModelInfoResponse> {
  const res = await fetch("/api/model-info");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchSamples(): Promise<SampleItem[]> {
  const res = await fetch("/api/samples");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchSampleBlob(url: string, filename: string): Promise<File> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(await parseError(res));
  const blob = await res.blob();
  return new File([blob], filename, { type: blob.type || "image/jpeg" });
}

export async function predictFrame(
  file: File | Blob,
  filename: string,
  options: { mode: ModelMode; tta: boolean; gradcam: boolean }
): Promise<PredictionResponse> {
  const form = new FormData();
  form.append("file", file, filename);
  const qs = new URLSearchParams({
    mode: options.mode,
    tta: String(options.tta),
    gradcam: String(options.gradcam),
  });
  const res = await fetch(`/api/predict?${qs.toString()}`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function predictBatch(
  files: File[],
  options: { mode: ModelMode; tta: boolean; gradcam: boolean }
): Promise<BatchPredictionResponse> {
  const form = new FormData();
  for (const f of files) {
    form.append("files", f, f.name);
  }
  const qs = new URLSearchParams({
    mode: options.mode,
    tta: String(options.tta),
    gradcam: String(options.gradcam),
  });
  const res = await fetch(`/api/predict-batch?${qs.toString()}`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}
