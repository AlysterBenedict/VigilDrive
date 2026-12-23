import { motion } from "framer-motion";
import { HeroCanvas } from "./HeroCanvas";
import type { ModelInfoResponse } from "../types";

interface HeroStageProps {
  modelInfo: ModelInfoResponse | null;
}

export function HeroStage({ modelInfo }: HeroStageProps) {
  const accuracy = modelInfo
    ? `${(modelInfo.champion.unseen_driver_accuracy * 100).toFixed(2)}%`
    : "94.52%";
  const totalParams = modelInfo
    ? `${modelInfo.champion.params_millions.toFixed(1)}M`
    : "195.0M";

  return (
    <section id="top" className="hero-section">
      <div className="container">
        <motion.div
          className="hero-top"
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.55, ease: [0.2, 0, 0, 1] }}
        >
          <h1 className="hero-title">Driver distraction detection.</h1>
          <p className="hero-copy">
            Classify 10 cabin behaviors from still images or a live webcam using a four-model
            vision ensemble or single-model inference.
          </p>
          <div className="hero-actions">
            <a href="#inspector" className="btn-primary">
              Inspect a frame
            </a>
            <a href="#models" className="btn-outline">
              Models &amp; stack
            </a>
          </div>
        </motion.div>

        <motion.div
          className="hero-motion-stage"
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.65, delay: 0.08, ease: [0.2, 0, 0, 1] }}
        >
          <HeroCanvas />
        </motion.div>

        <motion.div
          className="hero-ledger-row"
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.55, delay: 0.16, ease: [0.2, 0, 0, 1] }}
        >
          <div>
            <span className="stat-value">{accuracy}</span>
            <span className="stat-label">Validation accuracy</span>
          </div>
          <div>
            <span className="stat-value">{totalParams}</span>
            <span className="stat-label">Ensemble parameters</span>
          </div>
          <div>
            <span className="stat-value">4 models</span>
            <span className="stat-label">Ensemble or single-model mode</span>
          </div>
          <div>
            <span className="stat-value">10 classes</span>
            <span className="stat-label">Safe driving &amp; 9 distractions</span>
          </div>
        </motion.div>
      </div>
    </section>
  );
}
