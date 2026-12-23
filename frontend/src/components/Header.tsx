import { Moon, Sun } from "lucide-react";
import type { HealthResponse, ThemeMode } from "../types";

interface HeaderProps {
  theme: ThemeMode;
  onToggleTheme: () => void;
  health: HealthResponse | null;
  healthError: boolean;
}

export function Header({ theme, onToggleTheme, health, healthError }: HeaderProps) {
  return (
    <header className="site-header">
      <div className="container header-inner">
        <a href="#top" className="brand-link" aria-label="VigilDrive home">
          <span>VigilDrive</span>
        </a>

        <nav className="nav-links" aria-label="Primary sections">
          <a href="#inspector">Inspector</a>
          <a href="#fleet-audit">Batch Audit</a>
          <a href="#models">Models</a>
          <a href="#how-it-works">How It Works</a>
        </nav>

        <div className="header-actions">
          <span
            className="api-status"
            title={health ? `Serving on ${health.device}` : "Backend status"}
          >
            <span className={`dot ${healthError || !health ? "offline" : "safe"}`} />
            <span>
              {health ? (health.cuda_available ? "CUDA online" : "CPU online") : healthError ? "Offline" : "Connecting"}
            </span>
          </span>

          <button
            type="button"
            className="theme-btn"
            onClick={onToggleTheme}
            aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
          >
            {theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}
            <span>{theme === "dark" ? "Light" : "Dark"}</span>
          </button>
        </div>
      </div>
    </header>
  );
}
