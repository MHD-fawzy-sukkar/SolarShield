import { useState } from "react";
import { inspectElFile } from "../api/client";
import { ResultsPanel } from "../components/ResultsPanel";
import { UploadZone } from "../components/UploadZone";
import type { GenAIConfig, InspectionDetail } from "../types/inspection";

interface ElInspectPageProps {
  elReady: boolean;
  genaiConfig: GenAIConfig;
  onOpenGenAISettings: () => void;
}

export function ElInspectPage({
  elReady,
  genaiConfig,
  onOpenGenAISettings,
}: ElInspectPageProps) {
  const [includeXai, setIncludeXai] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<InspectionDetail | null>(null);

  const handleRunFile = async (file: File) => {
    setResult(null);
    setLoading(true);
    setError(null);
    try {
      const data = await inspectElFile(file, includeXai);
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "EL screening failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2 pb-4 border-b border-slate-200">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight text-slate-900">
            Electroluminescence (EL) Cell Inspection
          </h1>
          <p className="text-[13px] text-slate-600 mt-0.5">
            Model 5 screens individual cells for three classes: No Defect, Suspected Defect, and Confirmed Defect.
          </p>
        </div>
        <div className="text-[11px] font-mono text-slate-500 bg-white border border-slate-200 rounded px-2.5 py-1 self-start sm:self-auto">
          Input: Grayscale 300×300 · Module-Level Split
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="xl:col-span-5">
          <UploadZone
            title="Upload EL Solar Cell Image"
            specLines={[
              "Designed for grayscale 300×300 electroluminescence cell images (ZAE Bayern ELPV domain).",
              "The two intermediate ELPV labels (1/3 and 2/3) both map to Suspected Defect.",
              "Grad-CAM++ highlights regions that influenced the prediction.",
            ]}
            disabled={!elReady}
            disabledReason="EL inspection is unavailable. Check the model files and restart the backend."
            loading={loading}
            error={error}
            includeXai={includeXai}
            onToggleXai={setIncludeXai}
            onRunFile={handleRunFile}
          />
        </div>

        <div className="xl:col-span-7">
          <ResultsPanel
            result={result}
            onResultUpdated={setResult}
            genaiConfig={genaiConfig}
            onOpenGenAISettings={onOpenGenAISettings}
          />
        </div>
      </div>
    </div>
  );
}
