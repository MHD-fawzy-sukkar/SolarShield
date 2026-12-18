import { useEffect, useState } from "react";
import {
  fetchThermalSamples,
  inspectThermalFile,
  inspectThermalSample,
} from "../api/client";
import { ResultsPanel } from "../components/ResultsPanel";
import { UploadZone } from "../components/UploadZone";
import type { GenAIConfig, InspectionDetail, SampleItem } from "../types/inspection";

interface ThermalInspectPageProps {
  thermalReady: boolean;
  genaiConfig: GenAIConfig;
  onOpenGenAISettings: () => void;
}

export function ThermalInspectPage({
  thermalReady,
  genaiConfig,
  onOpenGenAISettings,
}: ThermalInspectPageProps) {
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [includeXai, setIncludeXai] = useState(true);
  const [loading, setLoading] = useState(false);
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<InspectionDetail | null>(null);

  useEffect(() => {
    fetchThermalSamples()
      .then(setSamples)
      .catch(() => setSamples([]));
  }, []);

  const handleRunFile = async (file: File) => {
    setResult(null);
    setLoading(true);
    setActiveSampleId(null);
    setError(null);
    try {
      const data = await inspectThermalFile(file, includeXai);
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Thermal screening failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleRunSample = async (sampleId: string) => {
    setResult(null);
    setLoading(true);
    setActiveSampleId(sampleId);
    setError(null);
    try {
      const data = await inspectThermalSample(sampleId, includeXai);
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Sample screening failed.");
    } finally {
      setLoading(false);
      setActiveSampleId(null);
    }
  };

  return (
    <div className="space-y-5">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2 pb-4 border-b border-slate-200">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight text-slate-900">
            Thermal Module Inspection
          </h1>
          <p className="text-[13px] text-slate-600 mt-0.5">
            Upload an infrared crop of one solar module to screen for heat patterns such as hot spots, shading or diode faults.
          </p>
        </div>
        <div className="text-[11px] font-mono text-slate-500 bg-white border border-slate-200 rounded px-2.5 py-1 self-start sm:self-auto">
          Grayscale · 24 × 40 px · 12 classes
        </div>
      </div>

      {/* Asymmetric Two-Column Workbench */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="xl:col-span-5">
          <UploadZone
            mode="thermal"
            onFileChange={() => { setResult(null); setError(null); }}
            title="Upload Thermal Module Crop"
            specLines={[
              "Trained on single-channel grayscale thermal crops (native 24×40 px, 3:5 aspect ratio).",
              "Bicubic aspect-preserving resize to 96×160 with exact training normalization.",
              "The classifier combines EfficientNet-B0, DenseNet121 and MobileNetV3-Large. HiResCAM shows areas of attention.",
            ]}
            disabled={!thermalReady}
            disabledReason="Thermal model artifacts are not loaded on the backend."
            loading={loading}
            error={error}
            includeXai={includeXai}
            onToggleXai={setIncludeXai}
            onRunFile={handleRunFile}
            samples={samples}
            onRunSample={handleRunSample}
            activeSampleId={activeSampleId}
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
