import { useState } from "react";
import { inspectElFile } from "../api/client";
import { ResultsPanel } from "../components/ResultsPanel";
import { UploadZone } from "../components/UploadZone";
import type { GenAIConfig, InspectionDetail } from "../types/inspection";

const examples = [
  { sample_id: "1566", label: "Cell 1566", expected_behavior: "Reference: No Defect" },
  { sample_id: "0421", label: "Cell 0421", expected_behavior: "Reference: Confirmed Defect" },
].map(item => ({ ...item, filename: `cell${item.sample_id}.png`, description: "ELPV" }));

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

  const [activeSampleId, setActiveSampleId] = useState<string | null>(null);

  const handleRunFile = async (input: File | string) => {
    setResult(null);
    setLoading(true);
    setError(null);
    try {
      let file: File;
      if (typeof input === "string") {
        setActiveSampleId(input);
        const filename = `cell${input}.png`;
        let response = await fetch(`/api/v1/samples/el/${input}/image`);
        if (response.status === 404) {
          response = await fetch(`https://raw.githubusercontent.com/zae-bayern/elpv-dataset/93e82ae507c36b3f2c8227eade8b792fcbefcca6/src/elpv_dataset/data/images/${filename}`);
        }
        if (!response.ok) throw new Error("Sample unavailable. Upload a cell image instead.");
        file = new File([await response.blob()], filename, { type: "image/png" });
      } else {
        file = input;
      }
      const data = await inspectElFile(file, includeXai);
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "EL screening failed.");
    } finally {
      setLoading(false);
      setActiveSampleId(null);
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
          Grayscale · 300 × 300 px · 3 classes
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="xl:col-span-5">
          <UploadZone
            mode="el"
            onFileChange={() => { setResult(null); setError(null); }}
            title="Upload EL Solar Cell Image"
            specLines={[
              "Designed for grayscale 300×300 electroluminescence cell images (ZAE Bayern ELPV domain).",
              "The two intermediate ELPV labels (1/3 and 2/3) both map to Suspected Defect.",
              "Two Swin-T and two DINOv3 models vote together. Grad-CAM++ shows areas of attention.",
            ]}
            disabled={!elReady}
            disabledReason="EL inspection is unavailable. Check the model files and restart the backend."
            loading={loading}
            error={error}
            includeXai={includeXai}
            onToggleXai={setIncludeXai}
            onRunFile={handleRunFile}
            samples={examples}
            activeSampleId={activeSampleId}
            onRunSample={handleRunFile}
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
