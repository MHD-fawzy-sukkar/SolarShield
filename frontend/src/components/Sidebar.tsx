import {
  BarChart3,
  ClipboardList,
  Database,
  Flame,
  KeyRound,
  LayoutDashboard,
  ScanLine,
} from "lucide-react";
import type { GenAIConfig, HealthStatus, NavSection } from "../types/inspection";
import { GENAI_PRESETS } from "./GenAISettingsModal";

interface SidebarProps {
  active: NavSection;
  onNavigate: (section: NavSection) => void;
  health: HealthStatus | null;
  genaiConfig: GenAIConfig;
  onOpenGenAISettings: () => void;
}

const NAV_ITEMS: {
  id: NavSection;
  label: string;
  sublabel: string;
  icon: typeof Flame;
}[] = [
  { id: "overview", label: "Overview", sublabel: "Choose an inspection", icon: LayoutDashboard },
  {
    id: "thermal",
    label: "Thermal Inspection",
    sublabel: "IR Module · 12 Classes",
    icon: Flame,
  },
  {
    id: "el",
    label: "EL Cell Inspection",
    sublabel: "ELPV · 3 Classes",
    icon: ScanLine,
  },
  {
    id: "history",
    label: "Inspection Log",
    sublabel: "Records & Sign-Off",
    icon: ClipboardList,
  },
  {
    id: "benchmarks",
    label: "Model Benchmarks",
    sublabel: "Evaluation & Calibration",
    icon: BarChart3,
  },
];

export function Sidebar({
  active,
  onNavigate,
  health,
  genaiConfig,
  onOpenGenAISettings,
}: SidebarProps) {
  const hasKey = Boolean(genaiConfig.apiKey);
  const providerLabel = GENAI_PRESETS[genaiConfig.provider]?.label ?? "Custom";
  return (
    <aside className="w-full lg:w-[244px] lg:min-h-screen bg-white border-b lg:border-b-0 lg:border-r border-slate-200 flex flex-col justify-between shrink-0">
      <div>
        {/* Brand Header */}
        <div className="px-5 py-4 border-b border-slate-200 flex items-center gap-3">
          <div className="w-8 h-8 rounded-md bg-slate-900 flex items-center justify-center shrink-0">
            <svg
              viewBox="0 0 24 24"
              className="w-5 h-5"
              fill="none"
              xmlns="http://www.w3.org/2000/svg"
              aria-hidden="true"
            >
              <rect x="3" y="3" width="7.5" height="7.5" rx="1" stroke="#CBD5E1" strokeWidth="1.6" />
              <rect x="13.5" y="3" width="7.5" height="7.5" rx="1" fill="#D97706" />
              <rect x="3" y="13.5" width="7.5" height="7.5" rx="1" stroke="#CBD5E1" strokeWidth="1.6" />
              <rect x="13.5" y="13.5" width="7.5" height="7.5" rx="1" stroke="#CBD5E1" strokeWidth="1.6" />
            </svg>
          </div>
          <div className="min-w-0">
            <div className="text-[15px] font-semibold tracking-tight text-slate-900 leading-tight">
              SolarShield
            </div>
            <div className="text-[11px] text-slate-500 font-medium tracking-wide uppercase">
              PV Diagnostics
            </div>
          </div>
        </div>

        {/* Navigation */}
        <nav className="p-3 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-1 gap-1" aria-label="Primary">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = active === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={isActive ? "page" : undefined}
                onClick={() => onNavigate(item.id)}
                className={`w-full text-left px-3 py-2.5 rounded-md transition-colors flex items-center gap-3 cursor-pointer ${
                  isActive
                    ? "bg-slate-900 text-white"
                    : "text-slate-700 hover:bg-slate-100"
                }`}
              >
                <Icon
                  className={`w-4 h-4 shrink-0 ${
                    isActive ? "text-amber-400" : "text-slate-500"
                  }`}
                  strokeWidth={1.8}
                />
                <div className="min-w-0">
                  <div className="text-[13px] font-medium leading-tight">
                    {item.label}
                  </div>
                  <div
                    className={`text-[11px] leading-tight mt-0.5 truncate hidden lg:block ${
                      isActive ? "text-slate-300" : "text-slate-500"
                    }`}
                  >
                    {item.sublabel}
                  </div>
                </div>
              </button>
            );
          })}
        </nav>
      </div>

      {/* System Readiness Telemetry Footer */}
      <div className="hidden lg:block p-4 border-t border-slate-200 bg-slate-50/70">
        <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-2.5">
          Inference Runtime
        </div>
        <div className="space-y-2 text-[12px]">
          <div className="flex items-center justify-between">
            <span className="text-slate-600">Thermal Ensemble</span>
            <span className="inline-flex items-center gap-1.5 font-mono text-[11px] font-medium text-slate-800">
              <span
                className={`w-2 h-2 rounded-full ${
                  health?.thermal_model_ready ? "bg-emerald-600" : "bg-amber-500"
                }`}
              />
              {health ? (health.thermal_model_ready ? "Ready" : "Offline") : "..."}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-slate-600">EL Classifier</span>
            <span className="inline-flex items-center gap-1.5 font-mono text-[11px] font-medium text-slate-800">
              <span
                className={`w-2 h-2 rounded-full ${
                  health?.el_model_ready ? "bg-emerald-600" : "bg-slate-400"
                }`}
              />
              {health ? (health.el_model_ready ? "Ready" : "Pending") : "..."}
            </span>
          </div>
          <div className="flex items-center justify-between pt-1.5 border-t border-slate-200/80">
            <span className="text-slate-600 inline-flex items-center gap-1.5">
              <Database className="w-3.5 h-3.5 text-slate-400" />
              Storage
            </span>
            <span className="font-mono text-[11px] uppercase text-slate-700">
              {health?.database_engine ?? "—"}
            </span>
          </div>

          <button
            type="button"
            onClick={onOpenGenAISettings}
            className="mt-2 w-full px-2.5 py-2 rounded-md border border-slate-200 bg-white hover:bg-slate-100 transition-colors flex items-center justify-between gap-2 text-left cursor-pointer"
          >
            <span className="inline-flex items-center gap-1.5 text-[11.5px] font-medium text-slate-700 truncate">
              <KeyRound className="w-3.5 h-3.5 text-amber-700 shrink-0" />
              GenAI Key
            </span>
            <span className="inline-flex items-center gap-1.5 font-mono text-[10.5px] text-slate-700 shrink-0">
              <span
                className={`w-2 h-2 rounded-full ${
                  hasKey ? "bg-emerald-600" : "bg-slate-300"
                }`}
              />
              {hasKey ? providerLabel : "Set Key"}
            </span>
          </button>
        </div>
      </div>
    </aside>
  );
}
