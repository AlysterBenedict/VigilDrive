import { Fragment, useState } from "react";
import type { ExperimentRun, ModelInfoResponse } from "../types";

interface BenchmarkExplorerProps {
  modelInfo: ModelInfoResponse | null;
}

const CLASS_IDS = ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9"];

export function BenchmarkExplorer({ modelInfo }: BenchmarkExplorerProps) {
  const [matrixMode, setMatrixMode] = useState<"champion" | "legacy">("champion");
  const [hoveredCell, setHoveredCell] = useState<{
    row: number;
    col: number;
    count: number;
    rowPct: number;
  } | null>(null);

  if (!modelInfo) {
    return (
      <section id="benchmarks" className="band">
        <div className="container">
          <h2 className="section-title">Unseen-Driver Benchmarks</h2>
          <p className="section-lead">Loading verified experiment benchmarks...</p>
        </div>
      </section>
    );
  }

  const experiments = [...modelInfo.experiments].sort((a, b) => a.iteration - b.iteration);
  const activeRun: ExperimentRun =
    matrixMode === "legacy" && modelInfo.legacy_baseline
      ? modelInfo.legacy_baseline
      : modelInfo.champion;

  const cm = activeRun.confusion_matrix;
  const rowTotals = cm.map((row) => row.reduce((acc, v) => acc + v, 0));

  const perClassEntries = CLASS_IDS.map((cid) => {
    const label = modelInfo.class_metadata[cid]?.label ?? cid;
    const stats = activeRun.per_class_report?.[label];
    return {
      cid,
      label,
      precision: stats?.precision ?? 0,
      recall: stats?.recall ?? 0,
      f1: stats?.["f1-score"] ?? 0,
      support: stats?.support ?? 0,
    };
  });

  const legacyAccPct = modelInfo.legacy_baseline
    ? (modelInfo.legacy_baseline.unseen_driver_accuracy * 100).toFixed(2)
    : "54.26";
  const champAccPct = (modelInfo.champion.unseen_driver_accuracy * 100).toFixed(2);

  return (
    <section id="benchmarks" className="band">
      <div className="container">
        <div className="section-header">
          <div>
            <h2 className="section-title">Model Engineering &amp; Unseen-Driver Benchmarks</h2>
            <p className="section-lead">
              Every metric below is measured strictly on 4 completely unseen validation drivers (
              {modelInfo.split_summary.val_drivers.join(", ")} · {modelInfo.split_summary.val_count} frames)
              held out from all {modelInfo.split_summary.train_drivers.length} training drivers.
            </p>
          </div>
        </div>

        <div className="audit-callout">
          <div>
            <strong style={{ fontSize: "1rem" }}>
              Why the legacy 98.23% score failed in the real world
            </strong>
            <p style={{ margin: "0.35rem 0 0", color: "var(--text-secondary)", fontSize: "0.92rem" }}>
              The original 64×64 grayscale CNN used a random 80/20 frame split, leaking nearly identical
              video frames of the same driver into validation. When retrained cleanly on 16 drivers and
              tested on 4 unseen drivers, it collapsed to{" "}
              <strong className="tabular">{legacyAccPct}%</strong> (log-loss{" "}
              <strong className="tabular">
                {modelInfo.legacy_baseline?.log_loss.toFixed(4) ?? "2.6753"}
              </strong>
              ). VigilDrive&apos;s driver-disjoint RGB + Noisy-Student ensemble achieves{" "}
              <strong className="tabular">{champAccPct}%</strong> on those exact unseen drivers.
            </p>
          </div>
          <div style={{ textAlign: "right" }}>
            <span className="ledger-value" style={{ color: "var(--status-safe)" }}>
              +{(Number(champAccPct) - Number(legacyAccPct)).toFixed(2)} pts
            </span>
            <span className="ledger-label">Unseen-driver accuracy gain</span>
          </div>
        </div>

        {/* Full Iterative Experiment Progression Table */}
        <div className="fleet-table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Iter</th>
                <th>Model / Experiment</th>
                <th>Input</th>
                <th>Unseen Acc</th>
                <th>Macro F1</th>
                <th>Log-Loss</th>
                <th>ECE</th>
                <th>Params</th>
              </tr>
            </thead>
            <tbody>
              {experiments.map((run) => {
                const isChamp = run.run_id === modelInfo.champion.run_id;
                const accPct = (run.unseen_driver_accuracy * 100).toFixed(2);
                return (
                  <tr
                    key={run.run_id}
                    style={
                      isChamp
                        ? { backgroundColor: "var(--accent-primary-tint)", fontWeight: 600 }
                        : undefined
                    }
                  >
                    <td className="tabular">#{run.iteration}</td>
                    <td>
                      <div>{run.name}</div>
                      <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
                        {run.backbone.includes(" + ")
                          ? `${run.backbone.split(" + ").length}-model calibrated blend`
                          : run.backbone}
                      </div>
                    </td>
                    <td className="tabular">
                      {run.input_size}px · {run.channels === 1 ? "Gray" : "RGB"}
                    </td>
                    <td>
                      <div style={{ display: "flex", alignItems: "center", gap: "0.55rem" }}>
                        <div className="prob-track" style={{ width: 84 }}>
                          <div className="prob-fill" style={{ width: `${accPct}%` }} />
                        </div>
                        <span className="tabular">{accPct}%</span>
                      </div>
                    </td>
                    <td className="tabular">{run.macro_f1.toFixed(4)}</td>
                    <td className="tabular">{run.log_loss.toFixed(4)}</td>
                    <td className="tabular">{run.ece.toFixed(4)}</td>
                    <td className="tabular">{run.params_millions.toFixed(1)}M</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Confusion Matrix + Per-Class Breakdown */}
        <div className="benchmark-layout">
          <div className="panel-plate">
            <div className="panel-toolbar">
              <strong style={{ fontSize: "0.94rem" }}>
                10×10 Confusion Matrix ({activeRun.name})
              </strong>

              {modelInfo.legacy_baseline && (
                <div className="segmented-control">
                  <button
                    type="button"
                    className={`segmented-btn ${matrixMode === "champion" ? "active" : ""}`}
                    onClick={() => setMatrixMode("champion")}
                  >
                    Champion ({champAccPct}%)
                  </button>
                  <button
                    type="button"
                    className={`segmented-btn ${matrixMode === "legacy" ? "active" : ""}`}
                    onClick={() => setMatrixMode("legacy")}
                  >
                    Legacy ({legacyAccPct}%)
                  </button>
                </div>
              )}
            </div>

            <div style={{ padding: "1rem" }}>
              <div className="confusion-grid" role="grid" aria-label="10 by 10 confusion matrix">
                <div className="cm-axis-label" title="Actual rows vs Predicted columns">
                  A \ P
                </div>
                {CLASS_IDS.map((cid) => (
                  <div key={`col-${cid}`} className="cm-axis-label">
                    {cid}
                  </div>
                ))}

                {cm.map((row, rIdx) => (
                  <Fragment key={`row-group-${rIdx}`}>
                    <div className="cm-axis-label">
                      {CLASS_IDS[rIdx]}
                    </div>
                    {row.map((val, cIdx) => {
                      const total = rowTotals[rIdx] || 1;
                      const ratio = val / total;
                      const isDiag = rIdx === cIdx;
                      const bg =
                        val === 0
                          ? "var(--bg-ghost-track)"
                          : isDiag
                            ? `color-mix(in srgb, var(--accent-primary) ${Math.round(
                                20 + ratio * 75
                              )}%, var(--bg-surface))`
                            : `color-mix(in srgb, var(--status-critical) ${Math.round(
                                18 + Math.min(ratio * 220, 75)
                              )}%, var(--bg-surface))`;
                      const fg =
                        isDiag && ratio > 0.55
                          ? "var(--text-on-accent)"
                          : "var(--text-primary)";

                      return (
                        <div
                          key={`cell-${rIdx}-${cIdx}`}
                          className="cm-cell"
                          style={{ backgroundColor: bg, color: fg }}
                          onMouseEnter={() =>
                            setHoveredCell({
                              row: rIdx,
                              col: cIdx,
                              count: val,
                              rowPct: ratio * 100,
                            })
                          }
                          onMouseLeave={() => setHoveredCell(null)}
                          title={`Actual ${CLASS_IDS[rIdx]} -> Pred ${CLASS_IDS[cIdx]}: ${val} (${(
                            ratio * 100
                          ).toFixed(1)}%)`}
                        >
                          {val}
                        </div>
                      );
                    })}
                  </Fragment>
                ))}
              </div>

              <div
                style={{
                  marginTop: "0.85rem",
                  minHeight: "1.4rem",
                  fontSize: "0.82rem",
                  color: "var(--text-secondary)",
                }}
              >
                {hoveredCell ? (
                  <span className="tabular">
                    Actual{" "}
                    <strong>
                      {CLASS_IDS[hoveredCell.row]} (
                      {modelInfo.class_metadata[CLASS_IDS[hoveredCell.row]]?.label})
                    </strong>{" "}
                    predicted as{" "}
                    <strong>
                      {CLASS_IDS[hoveredCell.col]} (
                      {modelInfo.class_metadata[CLASS_IDS[hoveredCell.col]]?.label})
                    </strong>
                    : {hoveredCell.count} frames ({hoveredCell.rowPct.toFixed(1)}% of class)
                  </span>
                ) : (
                  <span>Hover any cell to inspect exact class-pair counts and recall share.</span>
                )}
              </div>
            </div>
          </div>

          <div className="panel-plate">
            <div className="panel-toolbar">
              <strong style={{ fontSize: "0.94rem" }}>
                Per-Class Precision, Recall &amp; F1 ({activeRun.name})
              </strong>
            </div>

            <div className="fleet-table-wrap" style={{ border: "none", borderRadius: 0 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>Behavior</th>
                    <th>Prec</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>Frames</th>
                  </tr>
                </thead>
                <tbody>
                  {perClassEntries.map((row) => (
                    <tr key={row.cid}>
                      <td>
                        <span className="class-code-pill">{row.cid}</span>
                      </td>
                      <td style={{ fontWeight: 500 }}>{row.label}</td>
                      <td className="tabular">{(row.precision * 100).toFixed(1)}%</td>
                      <td className="tabular">{(row.recall * 100).toFixed(1)}%</td>
                      <td className="tabular" style={{ fontWeight: 700 }}>
                        {(row.f1 * 100).toFixed(1)}%
                      </td>
                      <td className="tabular">{row.support}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
