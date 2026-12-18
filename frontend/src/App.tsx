import { useEffect, useState } from "react";
import { fetchHealth } from "./api/client";
import {
  GENAI_PRESETS,
  GenAISettingsModal,
} from "./components/GenAISettingsModal";
import { Sidebar } from "./components/Sidebar";
import { BenchmarksPage } from "./pages/BenchmarksPage";
import { ElInspectPage } from "./pages/ElInspectPage";
import { OverviewPage } from "./pages/OverviewPage";
import { HistoryPage } from "./pages/HistoryPage";
import { ThermalInspectPage } from "./pages/ThermalInspectPage";
import type { GenAIConfig, HealthStatus, NavSection } from "./types/inspection";

const SESSION_KEY = "solarshield_byok_genai_v1";

const DEFAULT_GENAI_CONFIG: GenAIConfig = {
  provider: "xai",
  apiKey: "",
  model: GENAI_PRESETS.xai.defaultModel,
  customBaseUrl: "",
};

function loadSessionGenAIConfig(): GenAIConfig {
  try {
    const raw = sessionStorage.getItem(SESSION_KEY);
    if (!raw) return DEFAULT_GENAI_CONFIG;
    const parsed = JSON.parse(raw) as Partial<GenAIConfig>;
    return {
      provider: parsed.provider ?? "xai",
      apiKey: parsed.apiKey ?? "",
      model: parsed.model ?? GENAI_PRESETS.xai.defaultModel,
      customBaseUrl: parsed.customBaseUrl ?? "",
    };
  } catch {
    return DEFAULT_GENAI_CONFIG;
  }
}

export function App() {
  const [active, setActive] = useState<NavSection>("overview");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [genaiConfig, setGenaiConfig] = useState<GenAIConfig>(loadSessionGenAIConfig);
  const [genaiModalOpen, setGenaiModalOpen] = useState(false);

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() =>
        setHealth({
          status: "offline",
          thermal_model_ready: false,
          el_model_ready: false,
          database_engine: "offline",
        })
      );
  }, []);

  const handleSaveGenAI = (next: GenAIConfig) => {
    setGenaiConfig(next);
    try {
      sessionStorage.setItem(SESSION_KEY, JSON.stringify(next));
    } catch {
      // Ignore storage restrictions
    }
  };

  const handleClearGenAI = () => {
    setGenaiConfig(DEFAULT_GENAI_CONFIG);
    try {
      sessionStorage.removeItem(SESSION_KEY);
    } catch {
      // Ignore storage restrictions
    }
  };

  return (
    <div className="min-h-screen flex flex-col lg:flex-row bg-[#F6F7F9] text-slate-900">
      <Sidebar
        active={active}
        onNavigate={setActive}
        health={health}
        genaiConfig={genaiConfig}
        onOpenGenAISettings={() => setGenaiModalOpen(true)}
      />

      <main className="flex-1 min-w-0 px-5 sm:px-8 py-6 max-w-[1440px]">
        {active === "overview" && <OverviewPage health={health} onNavigate={setActive} />}
        {active === "thermal" && (
          <ThermalInspectPage
            thermalReady={health?.thermal_model_ready ?? false}
            genaiConfig={genaiConfig}
            onOpenGenAISettings={() => setGenaiModalOpen(true)}
          />
        )}
        {active === "el" && (
          <ElInspectPage
            elReady={health?.el_model_ready ?? false}
            genaiConfig={genaiConfig}
            onOpenGenAISettings={() => setGenaiModalOpen(true)}
          />
        )}
        {active === "history" && (
          <HistoryPage
            genaiConfig={genaiConfig}
            onOpenGenAISettings={() => setGenaiModalOpen(true)}
          />
        )}
        {active === "benchmarks" && <BenchmarksPage />}

        <footer className="mt-10 pt-4 border-t border-slate-200/80 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-[11.5px] text-slate-500">
          <span>
            SolarShield PV Inspection Platform · Calibrated screening aid for technicians;
            not a substitute for certified inspector judgment.
          </span>
          <span className="font-mono text-[11px]">Team Mentalists · AI Capstone</span>
        </footer>
      </main>

      <GenAISettingsModal
        open={genaiModalOpen}
        config={genaiConfig}
        onSave={handleSaveGenAI}
        onClear={handleClearGenAI}
        onClose={() => setGenaiModalOpen(false)}
      />
    </div>
  );
}

export default App;
