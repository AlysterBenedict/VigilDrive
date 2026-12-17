import type { ModelInfoResponse } from "../types";

interface ArchitectureSpecProps {
  modelInfo: ModelInfoResponse | null;
}

export function ArchitectureSpec({ modelInfo }: ArchitectureSpecProps) {
  const members = modelInfo?.ensemble_config.members ?? [];

  return (
    <section id="architecture" className="band">
      <div className="container">
        <div className="section-header">
          <div>
            <h2 className="section-title">Ensemble Architecture &amp; Training Discipline</h2>
            <p className="section-lead">
              Four complementary vision backbones calibrated with scalar temperature scaling and
              combined via SLSQP log-likelihood optimization.
            </p>
          </div>
        </div>

        <div className="arch-grid">
          <div className="panel-plate">
            <div className="panel-toolbar">
              <strong style={{ fontSize: "0.94rem" }}>Active Champion Ensemble Members</strong>
            </div>
            <div className="fleet-table-wrap" style={{ border: "none", borderRadius: 0 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Resolution</th>
                    <th>Weight</th>
                    <th>Temp</th>
                    <th>Single Acc</th>
                  </tr>
                </thead>
                <tbody>
                  {members.map((m) => (
                    <tr key={m.run_id}>
                      <td>
                        <div style={{ fontWeight: 600 }}>{m.name}</div>
                        <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                          {m.backbone}
                        </div>
                      </td>
                      <td className="tabular">{m.img_size}px</td>
                      <td className="tabular" style={{ fontWeight: 700 }}>
                        {(m.weight * 100).toFixed(1)}%
                      </td>
                      <td className="tabular">{m.temperature_raw.toFixed(2)}</td>
                      <td className="tabular">{(m.individual_tta_accuracy * 100).toFixed(2)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="panel-plate" style={{ padding: "1.25rem 1.35rem" }}>
            <h3
              style={{
                margin: "0 0 0.85rem",
                fontFamily: "var(--font-display)",
                fontSize: "1.2rem",
              }}
            >
              Engineering Safeguards for Real-World Drivers
            </h3>
            <ul
              style={{
                margin: 0,
                paddingLeft: "1.15rem",
                display: "flex",
                flexDirection: "column",
                gap: "0.65rem",
                color: "var(--text-secondary)",
                fontSize: "0.94rem",
              }}
            >
              <li>
                <strong>Driver-Disjoint Validation:</strong> StratifiedGroupKFold keeps all 16
                training drivers completely separate from the 4 validation drivers (p041, p047,
                p050, p064).
              </li>
              <li>
                <strong>Zero Mirror Corruption:</strong> Horizontal flipping is strictly disabled across
                both Albumentations training and 4-view TTA so left-hand and right-hand phone/texting
                classes stay geometrically faithful.
              </li>
              <li>
                <strong>Noisy-Student Unlabeled Adaptation:</strong> 3,863 high-confidence pseudo-labeled
                frames from completely separate unlabeled test drivers (&ge; 0.88 confidence) hardened
                the LAION-2B CLIP ConvNeXt-Base and CAFormer-S36 models against unseen clothing and
                lighting.
              </li>
              <li>
                <strong>RTX 4060 CUDA + ONNX Runtime:</strong> Trained in BF16 mixed precision with
                Multi-Sample Dropout, LLRD, and EMA; best single spatial checkpoint exported to ONNX
                opset 17 (4.65e-6 numerical parity).
              </li>
            </ul>
          </div>
        </div>
      </div>
    </section>
  );
}
