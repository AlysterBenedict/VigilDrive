import type { ModelInfoResponse } from "../types";

interface ArchitectureSpecProps {
  modelInfo: ModelInfoResponse | null;
}

export function ArchitectureSpec({ modelInfo }: ArchitectureSpecProps) {
  const members = modelInfo?.ensemble_config.members ?? [];
  const totalParams = members.reduce((acc, m) => acc + m.params_millions, 0);

  const stackRows = [
    { label: "Training & ML", value: "PyTorch 2.5 (BF16 CUDA), timm, Albumentations" },
    { label: "Export & Runtime", value: "ONNX opset 17, ONNX Runtime" },
    { label: "Backend", value: "FastAPI, Uvicorn, Pydantic v2, OpenCV" },
    { label: "Frontend", value: "React 19, TypeScript, Vite" },
    {
      label: "Dataset",
      value: modelInfo
        ? `${modelInfo.split_summary.deduplicated_rows.toLocaleString()} frames, 10 classes`
        : "17,462 frames, 10 classes",
    },
  ];

  return (
    <section id="models" className="band">
      <div className="container">
        <div className="band-header">
          <div>
            <h2 className="band-title">Models &amp; Tech Stack</h2>
            <p className="band-lead">
              Four vision backbones ({totalParams.toFixed(1)}M total parameters) and the runtime
              stack behind VigilDrive.
            </p>
          </div>
        </div>

        <div className="two-col-open">
          <div>
            <h3 className="sub-heading">Ensemble models</h3>
            <div className="table-scroll">
              <table className="clean-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Params</th>
                    <th>Input</th>
                    <th>Weight</th>
                    <th>Accuracy</th>
                  </tr>
                </thead>
                <tbody>
                  {members.map((m) => (
                    <tr key={m.run_id}>
                      <td>
                        <div style={{ fontWeight: 500 }}>{m.name}</div>
                        <div className="mono" style={{ fontSize: "0.73rem", color: "var(--fg-muted)" }}>
                          {m.backbone}
                        </div>
                      </td>
                      <td className="mono">{m.params_millions.toFixed(1)}M</td>
                      <td className="mono">{m.img_size}px</td>
                      <td className="mono">{(m.weight * 100).toFixed(1)}%</td>
                      <td className="mono">{(m.individual_tta_accuracy * 100).toFixed(2)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div>
            <h3 className="sub-heading">Stack</h3>
            <table className="clean-table">
              <tbody>
                {stackRows.map((row) => (
                  <tr key={row.label}>
                    <td style={{ color: "var(--fg-secondary)", width: "38%" }}>{row.label}</td>
                    <td className="mono" style={{ fontSize: "0.84rem" }}>
                      {row.value}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
}
