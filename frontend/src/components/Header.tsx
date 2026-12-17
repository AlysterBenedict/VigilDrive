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
          <svg
            width="28"
            height="28"
            viewBox="0 0 28 28"
            fill="none"
            aria-hidden="true"
          >
            <rect
              x="2"
              y="2"
              width="24"
              height="24"
              rx="6"
              stroke="currentColor"
              strokeWidth="2"
            />
            <path
              d="M7 10V7h3M21 10V7h-3M7 18v3h3M21 18v3h-3"
              stroke="var(--accent-primary)"
              strokeWidth="2"
              strokeLinecap="round"
            />
            <circle cx="14" cy="14" r="3.5" fill="var(--accent-primary)" />
          </svg>
          <span>VigilDrive</span>
        </a>

        <nav className="nav-links" aria-label="Primary sections">
          <a href="#inspector">Inspector</a>
          <a href="#fleet-audit">Fleet Audit</a>
          <a href="#benchmarks">Benchmarks</a>
          <a href="#architecture">Architecture</a>
        </nav>

        <div className="header-actions">
          <div className="device-status-pill" title={health ? `Serving on ${health.device}` : "Backend connection"}>
            <span className={`status-dot ${healthError || !health ? "offline" : ""}`} />
            <span className="tabular">
              {health
                ? `${health.cuda_available ? "CUDA" : "CPU"} · ${health.member_count}-Model Ensemble`
                : healthError
                  ? "API Offline"
                  : "Connecting..."}
            </span>
          </div>

          <button
            type="button"
            className="theme-toggle"
            onClick={onToggleTheme}
            aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
          >
            {theme === "dark" ? <Sun size={16} /> : <Moon size={16} />}
            <span>{theme === "dark" ? "Light" : "Dark"}</span>
          </button>
        </div>
      </div>
    </header>
  );
}
