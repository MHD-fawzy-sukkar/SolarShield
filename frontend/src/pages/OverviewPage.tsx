import { useEffect, useState } from "react";
import { ArrowRight, BarChart3, ClipboardList, Flame, ScanLine } from "lucide-react";
import { useReport } from "../api/reports";
import type { HealthStatus, InspectionMode, NavSection } from "../types/inspection";

interface OverviewProps {
  health: HealthStatus | null;
  onNavigate: (page: NavSection) => void;
}

function InspectionCard({ mode, health, onNavigate }: OverviewProps & { mode: InspectionMode }) {
  const report = useReport(mode);
  const thermal = mode === "thermal";
  const ready = thermal ? health?.thermal_model_ready : health?.el_model_ready;
  const Icon = thermal ? Flame : ScanLine;
  return (
    <article className="flex flex-col overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
      <div className={`inspection-illustration ${mode}`} aria-hidden="true">
        <div className="scan-target" />
        <span className="absolute left-5 bottom-4 text-xs font-mono text-slate-300">
          {thermal ? "IR  /  SINGLE MODULE" : "EL  /  SINGLE CELL"}
        </span>
        <span className="absolute right-5 top-4 flex items-center gap-2 text-xs text-white">
          <span className={`size-2 rounded-full ${ready ? "bg-emerald-400" : "bg-amber-400"}`} />
          {ready === undefined ? "Checking" : ready ? "Ready" : "Offline"}
        </span>
      </div>
      <div className="flex flex-1 flex-col p-5 sm:p-6">
        <h2 className="flex gap-2 items-center font-semibold text-lg">
          <Icon size={20} className="text-amber-700" />
          {thermal ? "Thermal inspection" : "EL cell inspection"}
        </h2>
        <p className="mt-2 mb-5 text-sm text-slate-600 leading-relaxed">
          {thermal
            ? "Use an infrared image of one module to screen for 12 patterns, including hot spots, shading and normal operation."
            : "Use an electroluminescence image of one cell to screen for three outcomes: no defect, suspected defect or confirmed defect."}
        </p>
        <div className="mt-auto border-t border-slate-100 pt-4 text-xs text-slate-600">
          {report ? (
            <div className="flex flex-wrap gap-x-5 gap-y-2">
              <span>Test accuracy <strong>{(report.accuracy * 100).toFixed(2)}%</strong></span>
              <span>Macro F1 <strong>{report.f1.toFixed(4)}</strong></span>
              <span>{report.samples.toLocaleString()} test images</span>
            </div>
          ) : report === null ? "Evaluation unavailable" : "Loading evaluation…"}
        </div>
        <button onClick={() => onNavigate(mode)} className="mt-5 inline-flex justify-between items-center bg-slate-900 hover:bg-slate-800 text-white rounded-lg px-4 py-3 font-medium text-sm cursor-pointer">
          {thermal ? "Open thermal inspection" : "Open EL inspection"} <ArrowRight size={16} />
        </button>
      </div>
    </article>
  );
}

export function OverviewPage(props: OverviewProps) {
  const [counts, setCounts] = useState<Partial<Record<InspectionMode, number>>>();
  useEffect(() => {
    fetch("/api/v1/inspections/summary").then(async response => {
      if (response.ok) setCounts(await response.json());
    }).catch(() => setCounts(undefined));
  }, []);
  return (
    <div className="max-w-6xl mx-auto space-y-6 sm:pt-4">
      <header>
        <h1 className="text-3xl font-semibold tracking-tight">Solar panel inspection</h1>
        <p className="mt-2 text-sm text-slate-600 max-w-2xl leading-relaxed">
          Choose the camera type used to capture your image. SolarShield screens each image independently, highlights areas of interest and saves the result for review.
        </p>
      </header>
      <div className="grid md:grid-cols-2 gap-5">
        <InspectionCard mode="thermal" {...props} />
        <InspectionCard mode="el" {...props} />
      </div>
      <div className="grid sm:grid-cols-2 gap-5 text-sm">
        <button className="overview-link" onClick={() => props.onNavigate("history")}>
          <ClipboardList size={18} /> Inspection Log
          {counts && <span className="text-xs text-slate-500">{counts.thermal ?? 0} thermal · {counts.el ?? 0} EL</span>}
          <ArrowRight className="ml-auto" size={16} />
        </button>
        <button className="overview-link" onClick={() => props.onNavigate("benchmarks")}>
          <BarChart3 size={18} /> Model Benchmarks <ArrowRight className="ml-auto" size={16} />
        </button>
      </div>
      <details className="text-sm text-slate-600 leading-relaxed">
        <summary className="cursor-pointer font-medium text-slate-800">About SolarShield and its limits</summary>
        <p className="mt-2">Team Mentalists built SolarShield for preliminary PV screening. An inspection shows the predicted class, its probability and an optional map of model attention. A technician can flag or sign off a case in the log. The models cannot measure power loss, temperature or crack size. A regular phone photo may give misleading results.</p>
      </details>
    </div>
  );
}
