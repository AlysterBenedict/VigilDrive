import { useEffect, useState } from "react";
import { MotionConfig } from "framer-motion";
import { fetchHealth, fetchModelInfo, fetchSamples } from "./api";
import { ArchitectureSpec } from "./components/ArchitectureSpec";
import { BehaviorInspector } from "./components/BehaviorInspector";
import { FleetAudit } from "./components/FleetAudit";
import { Header } from "./components/Header";
import { HeroStage } from "./components/HeroStage";
import { HowItWorks } from "./components/HowItWorks";
import { Reveal } from "./components/Reveal";
import type { HealthResponse, ModelInfoResponse, SampleItem, ThemeMode } from "./types";

function getInitialTheme(): ThemeMode {
  const attr = document.documentElement.getAttribute("data-theme");
  return attr === "dark" ? "dark" : "light";
}

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [selectedSample, setSelectedSample] = useState<SampleItem | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("vigildrive-theme", theme);
    } catch {
      // ignore storage errors in restricted environments
    }
  }, [theme]);

  useEffect(() => {
    fetchHealth()
      .then((h) => {
        setHealth(h);
        setHealthError(false);
      })
      .catch(() => setHealthError(true));

    fetchModelInfo()
      .then(setModelInfo)
      .catch(() => {});

    fetchSamples()
      .then(setSamples)
      .catch(() => {});
  }, []);

  return (
    <MotionConfig reducedMotion="user">
      <div className="app-shell">
        <Header
          theme={theme}
          onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
          health={health}
          healthError={healthError}
        />

        <main>
          <HeroStage modelInfo={modelInfo} />

          <Reveal>
            <BehaviorInspector
              samples={samples}
              externalSample={selectedSample}
            />
          </Reveal>

          <Reveal delay={0.04}>
            <FleetAudit
              samples={samples}
              onInspectSample={(sample) => setSelectedSample(sample)}
            />
          </Reveal>

          <Reveal delay={0.04}>
            <ArchitectureSpec modelInfo={modelInfo} />
          </Reveal>

          <Reveal delay={0.04}>
            <HowItWorks />
          </Reveal>
        </main>

        <footer className="site-footer">
          <div className="container footer-inner">
            <span>VigilDrive · 10-Class Distracted Driver Detection</span>
            <a href="#top" style={{ fontWeight: 600 }}>
              Back to top
            </a>
          </div>
        </footer>
      </div>
    </MotionConfig>
  );
}

export default App;
