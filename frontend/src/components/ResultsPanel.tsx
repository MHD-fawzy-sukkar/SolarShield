import { imageHint } from "./UploadZone";
import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  Eye,
  FileCheck2,
  Info,
  KeyRound,
  Loader2,
  ShieldAlert,
  SlidersHorizontal,
  Wand2,
} from "lucide-react";
import { generateGenAINote, submitInspectorReview } from "../api/client";
import type { GenAIConfig, InspectionDetail, InspectorStatus } from "../types/inspection";
import { GENAI_PRESETS } from "./GenAISettingsModal";

interface ResultsPanelProps {
  result: InspectionDetail | null;
  onResultUpdated?: (updated: InspectionDetail) => void;
  genaiConfig: GenAIConfig;
  onOpenGenAISettings: () => void;
}

type ResultTab = "overview" | "xai" | "review";
type VisualView = "panel" | "overlay" | "original";

function severityStyle(sev: string): { badge: string; label: string } {
  switch (sev.toLowerCase()) {
    case "normal":
      return {
        badge: "bg-emerald-50 text-emerald-800 border-emerald-200",
        label: "Normal",
      };
    case "low":
      return {
        badge: "bg-sky-50 text-sky-800 border-sky-200",
        label: "Low Priority",
      };
    case "medium":
      return {
        badge: "bg-amber-50 text-amber-800 border-amber-200",
        label: "Medium Priority",
      };
    case "high":
      return {
        badge: "bg-orange-50 text-orange-800 border-orange-200",
        label: "High Priority",
      };
    case "critical":
      return {
        badge: "bg-red-50 text-red-800 border-red-200",
        label: "Critical Priority",
      };
    default:
      return {
        badge: "bg-slate-100 text-slate-700 border-slate-200",
        label: sev,
      };
  }
}

function statusStyle(status: InspectorStatus): { badge: string; label: string } {
  switch (status) {
    case "approved":
      return { badge: "bg-emerald-50 text-emerald-800 border-emerald-200", label: "Approved" };
    case "needs_onsite":
      return { badge: "bg-amber-50 text-amber-800 border-amber-200", label: "Needs On-Site Check" };
    case "rejected":
      return { badge: "bg-red-50 text-red-800 border-red-200", label: "Rejected" };
    default:
      return { badge: "bg-slate-100 text-slate-700 border-slate-200", label: "Pending Review" };
  }
}

export function ResultsPanel({
  result,
  onResultUpdated,
  genaiConfig,
  onOpenGenAISettings,
}: ResultsPanelProps) {
  const [tab, setTab] = useState<ResultTab>("overview");
  const [visualView, setVisualView] = useState<VisualView>("panel");
  const [showAllClasses, setShowAllClasses] = useState(false);

  // BYOK GenAI drafting state
  const [draftingNote, setDraftingNote] = useState(false);
  const [genaiError, setGenaiError] = useState<string | null>(null);

  // Inspector review form state
  const [inspectorName, setInspectorName] = useState("");
  const [inspectorStatus, setInspectorStatus] = useState<InspectorStatus>("approved");
  const [inspectorNotes, setInspectorNotes] = useState("");
  const [savingReview, setSavingReview] = useState(false);
  const [reviewError, setReviewError] = useState<string | null>(null);
  const [reviewSavedMsg, setReviewSavedMsg] = useState(false);

  useEffect(() => {
    if (!result) return;
    setTab("overview");
    setVisualView(result.comparison_panel_base64 ? "panel" : "original");
    setShowAllClasses(false);
    setInspectorName(result.inspector_name ?? "");
    setInspectorStatus(
      result.inspector_status === "pending" ? "approved" : result.inspector_status
    );
    setInspectorNotes(result.inspector_notes ?? "");
    setReviewError(null);
    setReviewSavedMsg(false);
    setGenaiError(null);
  }, [result?.id]);

  if (!result) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-10 flex flex-col items-center justify-center text-center min-h-[460px]">
        <div className="w-11 h-11 rounded-md bg-slate-100 border border-slate-200 flex items-center justify-center mb-3.5">
          <Eye className="w-5 h-5 text-slate-500" strokeWidth={1.6} />
        </div>
        <h3 className="text-[14px] font-semibold text-slate-900">
          No Inspection Loaded
        </h3>
        <p className="text-[13px] text-slate-500 max-w-sm mt-1.5 leading-relaxed">
          Run an inspection to see class probabilities and review the result.
        </p>
      </div>
    );
  }

  const sev = severityStyle(result.severity);
  const revStatus = statusStyle(result.inspector_status);
  const probEntries = Object.entries(result.calibrated_probabilities);
  const { width, height } = result.image_metadata;
  const hint = width && height ? imageHint(result.inspection_mode, width, height) : "";
  const warnings = result.input_warnings.length ? result.input_warnings : hint ? [hint] : [];
  const isEl = result.inspection_mode === "el";
  const displayedProbs = showAllClasses ? probEntries : probEntries.slice(0, 6);

  const exportJson = () => {
    const clean = { ...result };
    delete clean.original_image_base64;
    delete clean.attention_map_base64;
    delete clean.comparison_panel_base64;
    const blob = new Blob([JSON.stringify(clean, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `solarshield_inspection_${result.id}_${result.predicted_class}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleReviewSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (inspectorName.trim().length < 2) {
      setReviewError("Enter the reviewing inspector's name (at least 2 characters).");
      return;
    }
    setSavingReview(true);
    setReviewError(null);
    setReviewSavedMsg(false);
    try {
      const updated = await submitInspectorReview(result.id, {
        inspector_status: inspectorStatus,
        inspector_name: inspectorName.trim(),
        inspector_notes: inspectorNotes.trim(),
      });
      onResultUpdated?.(updated);
      setReviewSavedMsg(true);
    } catch (err) {
      setReviewError(err instanceof Error ? err.message : "Failed to save review.");
    } finally {
      setSavingReview(false);
    }
  };

  const handleDraftWithGenAI = async () => {
    if (!genaiConfig.apiKey) {
      onOpenGenAISettings();
      return;
    }
    setDraftingNote(true);
    setGenaiError(null);
    try {
      const updated = await generateGenAINote(result.id, genaiConfig);
      onResultUpdated?.(updated);
    } catch (err) {
      setGenaiError(err instanceof Error ? err.message : "Failed to draft GenAI note.");
    } finally {
      setDraftingNote(false);
    }
  };

  const hasKey = Boolean(genaiConfig.apiKey);
  const activeProviderLabel = GENAI_PRESETS[genaiConfig.provider]?.label ?? "GenAI";
  const isLlmNote =
    result.ai_inspection_note?.source &&
    result.ai_inspection_note.source !== "structured-rule-template";

  return (
    <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
      {/* Top Verdict Header */}
      <div className="px-5 py-4 border-b border-slate-200 flex flex-col sm:flex-row sm:items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-slate-500 mb-1.5">
            <span>RECORD #{result.id}</span>
            <span>·</span>
            <span className="uppercase">{result.inspection_mode}</span>
            <span>·</span>
            <span className="truncate max-w-[220px]">{result.filename}</span>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="text-[20px] font-semibold tracking-tight text-slate-900">
              {result.predicted_class}
            </h2>
            <span
              className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium border ${sev.badge}`}
            >
              Review priority · {sev.label}
            </span>
            <span
              className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium border ${revStatus.badge}`}
            >
              {revStatus.label}
            </span>
          </div>
        </div>

        <div className="flex items-center gap-4 shrink-0">
          <div className="text-right">
            <div className="text-[11px] uppercase tracking-wider font-medium text-slate-500">
              Class probability
            </div>
            <div className="font-mono text-[22px] font-semibold text-slate-900 tabular-nums leading-tight">
              {(result.calibrated_confidence * 100).toFixed(1)}%
            </div>
          </div>
          <button
            type="button"
            onClick={exportJson}
            title="Download structured JSON report"
            className="p-2 rounded-md border border-slate-200 text-slate-600 hover:text-slate-900 hover:bg-slate-50 cursor-pointer"
          >
            <Download className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Layer-1 Warnings & Layer-2 Review Flag Banners */}
      {(warnings.length > 0 || result.review_flag) && (
        <div className="px-5 py-3 bg-amber-50/70 border-b border-amber-200/80 space-y-2">
          {result.review_flag && (
            <div className="flex items-start gap-2.5 text-[12px] text-amber-950">
              <ShieldAlert className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" />
              <div>
                <span className="font-semibold">
                  Flagged for Qualified Inspector Review:{" "}
                </span>
                <span>{result.review_reasons.join(" · ")}</span>
              </div>
            </div>
          )}
          {warnings.map((w) => (
            <div
              key={w}
              className="flex items-start gap-2.5 text-[12px] text-amber-900"
            >
              <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
              <span>{w}</span>
            </div>
          ))}
        </div>
      )}

      {warnings.length > 0 && (
        <p className="px-5 py-3 text-sm text-amber-950 bg-amber-50">
          Predictions may be unreliable for this input. Confirm the image type before using the result.
        </p>
      )}

      {/* Segmented Navigation Bar */}
      <div className="px-5 border-b border-slate-200 bg-slate-50/60 flex items-center gap-1 overflow-x-auto">
        {(
          [
            { id: "overview", label: "Probabilities & Note", icon: SlidersHorizontal },
            { id: "xai", label: `Visual Attribution (${result.xai_method ?? "Preview"})`, icon: Eye },
            { id: "review", label: "Inspector Sign-Off", icon: FileCheck2 },
          ] as const
        ).map((item) => {
          const Icon = item.icon;
          const active = tab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setTab(item.id)}
              className={`inline-flex items-center gap-1.5 px-3.5 py-2.5 text-[12.5px] font-medium border-b-2 transition-colors whitespace-nowrap cursor-pointer ${
                active
                  ? "border-slate-900 text-slate-900"
                  : "border-transparent text-slate-500 hover:text-slate-800"
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              {item.label}
            </button>
          );
        })}
      </div>

      {/* Tab Body */}
      <div className="p-5">
        {tab === "overview" && (
          <div className="space-y-6">
            {/* Calibrated Probability Distribution */}
            <div>
              <div className="flex items-center justify-between mb-3">
                <div>
                  <h3 className="text-[13px] font-semibold text-slate-900">
                    Calibrated Class Probabilities
                  </h3>
                  <p className="text-[11.5px] text-slate-500">
                    {isEl
                      ? "Model 5 gives Suspected Defect a 1.3× weight when choosing a class. The bars show the original probabilities."
                      : "Three models combine temperature-adjusted probabilities. The highest probability determines the class."}
                  </p>
                </div>
                {probEntries.length > 6 && (
                  <button
                    type="button"
                    onClick={() => setShowAllClasses((v) => !v)}
                    className="text-[12px] font-medium text-slate-600 hover:text-slate-900 underline underline-offset-2 cursor-pointer"
                  >
                    {showAllClasses
                      ? "Show top 6"
                      : `Show all ${probEntries.length}`}
                  </button>
                )}
              </div>

              <div className="space-y-2">
                {displayedProbs.map(([cls, prob]) => {
                  const pct = Math.max(0, Math.min(100, prob * 100));
                  const selected = cls === result.predicted_class;
                  return (
                    <div key={cls} className="grid grid-cols-12 items-center gap-3 text-[12px]">
                      <div
                        className={`col-span-5 break-words ${
                          selected ? "font-semibold text-slate-900" : "text-slate-600"
                        }`}
                      >
                        {cls}{selected && <span className="ml-1 text-amber-800"> · Selected</span>}
                      </div>
                      <div className="col-span-4 sm:col-span-5 h-2 bg-slate-100 rounded-sm overflow-hidden">
                        <div
                          className={`h-full rounded-sm transition-all ${
                            selected ? "bg-amber-600" : "bg-slate-400"
                          }`}
                          style={{ width: `${Math.max(pct, pct > 0.2 ? 1.5 : 0)}%` }}
                        />
                      </div>
                      <div
                        className={`col-span-3 sm:col-span-2 text-right font-mono tabular-nums ${
                          selected ? "font-semibold text-slate-900" : "text-slate-600"
                        }`}
                      >
                        {pct.toFixed(1)}%
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Compact Telemetry Strip */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 pt-1">
              <div className="border border-slate-200 rounded-md px-3 py-2 bg-slate-50/60">
                <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-medium">
                  Entropy Ratio
                </div>
                <div className="font-mono text-[14px] font-semibold text-slate-900 tabular-nums mt-0.5">
                  {result.entropy_ratio.toFixed(3)}
                </div>
              </div>
              <div className="border border-slate-200 rounded-md px-3 py-2 bg-slate-50/60">
                <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-medium">
                  Ensemble Spread
                </div>
                <div className="font-mono text-[14px] font-semibold text-slate-900 tabular-nums mt-0.5">
                  {result.ensemble_disagreement.toFixed(3)}
                </div>
              </div>
              <div className="border border-slate-200 rounded-md px-3 py-2 bg-slate-50/60">
                <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-medium">
                  CPU Latency
                </div>
                <div className="font-mono text-[14px] font-semibold text-slate-900 tabular-nums mt-0.5">
                  {result.inference_ms.toFixed(1)} ms
                </div>
              </div>
              <div className="border border-slate-200 rounded-md px-3 py-2 bg-slate-50/60">
                <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-medium">
                  Input Frame
                </div>
                <div className="font-mono text-[14px] font-semibold text-slate-900 tabular-nums mt-0.5">
                  {result.image_metadata.width && result.image_metadata.height
                    ? `${result.image_metadata.width}×${result.image_metadata.height}`
                    : "—"}
                </div>
              </div>
            </div>

            {/* Structured AI Inspection Note */}
            <div className="border border-slate-200 rounded-md p-4 bg-slate-50/50">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
                <div className="flex flex-wrap items-center gap-2">
                  <h3 className="text-[13px] font-semibold text-slate-900">
                    Draft Inspection Note
                  </h3>
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-slate-200/80 text-slate-700 text-[11px] font-medium">
                    <Info className="w-3 h-3" />
                    {isLlmNote ? "GenAI draft" : "Rule-based draft"} · Review required
                  </span>
                </div>

                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={draftingNote}
                    onClick={handleDraftWithGenAI}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border border-slate-300 bg-white text-[11.5px] font-medium text-slate-800 hover:bg-slate-100 disabled:opacity-50 cursor-pointer"
                  >
                    {draftingNote ? (
                      <>
                        <Loader2 className="w-3.5 h-3.5 animate-spin text-amber-700" />
                        Drafting...
                      </>
                    ) : hasKey ? (
                      <>
                        <Wand2 className="w-3.5 h-3.5 text-amber-700" />
                        {isLlmNote
                          ? `Regenerate (${activeProviderLabel})`
                          : `Draft with ${activeProviderLabel}`}
                      </>
                    ) : (
                      <>
                        <KeyRound className="w-3.5 h-3.5 text-amber-700" />
                        Connect GenAI Key
                      </>
                    )}
                  </button>
                  {hasKey && (
                    <button
                      type="button"
                      onClick={onOpenGenAISettings}
                      title="Change GenAI provider or API key"
                      className="p-1.5 rounded-md border border-slate-200 bg-white text-slate-500 hover:text-slate-900 hover:bg-slate-100 cursor-pointer"
                    >
                      <KeyRound className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>
              </div>

              {genaiError && (
                <div className="mb-3 p-2.5 rounded-md bg-red-50 border border-red-200 text-[12px] text-red-800">
                  <span className="font-semibold">GenAI Error: </span>
                  {genaiError}
                </div>
              )}

              <p className="mb-3 text-xs text-slate-600">
                Priority follows a class-based rule. It does not measure physical damage or power loss.
              </p>
              {warnings.length === 0 && result.ai_inspection_note?.plain_summary && (
                <p className="text-[13px] text-slate-800 leading-relaxed">
                  {result.ai_inspection_note.plain_summary}
                </p>
              )}

              {result.ai_inspection_note?.observations &&
                result.ai_inspection_note.observations.length > 0 && (
                  <div className="mt-3">
                    <div className="text-[11px] uppercase tracking-wider font-semibold text-slate-500 mb-1.5">
                      Grounded Observations
                    </div>
                    <ul className="space-y-1 text-[12.5px] text-slate-700">
                      {result.ai_inspection_note.observations.map((obs) => (
                        <li key={obs} className="flex items-start gap-2">
                          <span className="text-slate-400">•</span>
                          <span>{obs}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

              {result.ai_inspection_note?.confidence_note && (
                <p className="text-[12px] text-slate-600 mt-2.5">
                  {result.ai_inspection_note.confidence_note.replaceAll("_", " ")}
                </p>
              )}

              {warnings.length === 0 && result.ai_inspection_note?.recommended_actions &&
                result.ai_inspection_note.recommended_actions.length > 0 && (
                  <div className="mt-3">
                    <div className="text-[11px] uppercase tracking-wider font-semibold text-slate-500 mb-1.5">
                      Recommended Follow-Up
                    </div>
                    <ul className="space-y-1 text-[12.5px] text-slate-700">
                      {result.ai_inspection_note.recommended_actions.map((act) => (
                        <li key={act} className="flex items-start gap-2">
                          <span className="text-amber-700 font-bold">›</span>
                          <span>{act}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

              <div className="mt-3 pt-2.5 border-t border-slate-200/80 text-[11px] text-slate-500 flex flex-wrap items-center justify-between gap-2">
                <span>
                  {isLlmNote && result.ai_inspection_note?.disclaimer ||
                    "Preliminary AI screening aid only; final maintenance decisions require a qualified PV inspector."}
                </span>
                <span className="font-mono text-[10.5px] text-slate-500">
                  Source: {result.ai_inspection_note?.source ?? "template"} · Models:{" "}
                  {isEl && result.models_used.length === 4 ? "2 × Swin-T, 2 × DINOv3 Small" : result.models_used.join(", ")}
                </span>
              </div>
            </div>
          </div>
        )}

        {tab === "xai" && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-[13px] font-semibold text-slate-900">
                  {result.xai_method ?? "Model"} Spatial Attribution
                </h3>
                <p className="text-[12px] text-slate-500">
                  Highlights regions driving the{" "}
                  <span className="font-medium text-slate-700">
                    {result.predicted_class}
                  </span>{" "}
                  prediction ({result.xai_model ?? "primary model"}). Model attention is an
                  interpretability aid, not pixel-accurate defect segmentation.
                </p>
              </div>
              <div className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-0.5 text-[12px]">
                {(
                  [
                    { id: "panel", label: "Side-by-Side", ok: !!result.comparison_panel_base64 },
                    { id: "overlay", label: "Overlay", ok: !!result.attention_map_base64 },
                    { id: "original", label: "Original", ok: !!result.original_image_base64 },
                  ] as const
                ).map((v) => (
                  <button
                    key={v.id}
                    type="button"
                    disabled={!v.ok}
                    onClick={() => setVisualView(v.id)}
                    className={`px-2.5 py-1 rounded text-[12px] font-medium transition-colors cursor-pointer disabled:opacity-40 ${
                      visualView === v.id
                        ? "bg-white text-slate-900 shadow-2xs"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    {v.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Dark Matte Inspection Viewport */}
            <div className="rounded-md bg-[#11151C] border border-slate-800 p-6 flex flex-col items-center justify-center min-h-[340px]">
              {visualView === "panel" && result.comparison_panel_base64 ? (
                <img
                  src={`data:image/png;base64,${result.comparison_panel_base64}`}
                  alt="Original and attention overlay"
                  className="max-h-[340px] w-auto object-contain rounded-xs"
                />
              ) : visualView === "overlay" && result.attention_map_base64 ? (
                <img
                  src={`data:image/png;base64,${result.attention_map_base64}`}
                  alt="Model attention overlay"
                  className="max-h-[340px] w-auto object-contain rounded-xs"
                />
              ) : result.original_image_base64 ? (
                <img
                  src={`data:image/png;base64,${result.original_image_base64}`}
                  alt="Original uploaded frame"
                  className="max-h-[340px] w-auto object-contain rounded-xs"
                />
              ) : (
                <p className="text-[12.5px] text-slate-400">
                  Visual attribution was disabled for this run.
                </p>
              )}

              {visualView === "panel" && result.comparison_panel_base64 && (
                <div className="mt-3 flex items-center gap-8 text-[11px] font-mono text-slate-400">
                  <span>LEFT: GRAYSCALE THERMAL FRAME</span>
                  <span>RIGHT: HIRESCAM INFERNO OVERLAY</span>
                </div>
              )}
            </div>

            {/* Focus Regions Table */}
            {result.focus_regions.length > 0 && (
              <div>
                <div className="text-[11px] uppercase tracking-wider font-semibold text-slate-500 mb-2">
                  Detected High-Attention Regions
                </div>
                <div className="border border-slate-200 rounded-md overflow-hidden">
                  <table className="w-full text-[12px] text-left">
                    <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                      <tr>
                        <th className="px-3 py-2 font-medium">Region</th>
                        <th className="px-3 py-2 font-medium">Normalized BBox [x0, y0, x1, y1]</th>
                        <th className="px-3 py-2 font-medium text-right">Peak Attn.</th>
                        <th className="px-3 py-2 font-medium text-right">Area Share</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                      {result.focus_regions.map((r) => (
                        <tr key={r.id}>
                          <td className="px-3 py-2 font-semibold text-teal-800">#{r.id}</td>
                          <td className="px-3 py-2 text-slate-700">
                            [{r.bbox_norm.map((v) => v.toFixed(2)).join(", ")}]
                          </td>
                          <td className="px-3 py-2 text-right text-slate-900">
                            {(r.peak_attention * 100).toFixed(0)}%
                          </td>
                          <td className="px-3 py-2 text-right text-slate-700">
                            {(r.area_fraction * 100).toFixed(1)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}

        {tab === "review" && (
          <form onSubmit={handleReviewSubmit} className="space-y-4 max-w-xl">
            <div>
              <h3 className="text-[13px] font-semibold text-slate-900">
                Qualified Inspector Sign-Off
              </h3>
              <p className="text-[12px] text-slate-500 mt-0.5">
                Record human verification for Record #{result.id}. All decisions are persisted
                in the inspection log.
              </p>
            </div>

            {result.reviewed_at && (
              <div className="p-3 rounded-md bg-slate-50 border border-slate-200 text-[12px] text-slate-700 flex items-center justify-between gap-2">
                <span>
                  Last signed by{" "}
                  <strong className="text-slate-900">{result.inspector_name}</strong> as{" "}
                  <strong className="text-slate-900">{revStatus.label}</strong>
                </span>
                <span className="font-mono text-[11px] text-slate-500">
                  {new Date(result.reviewed_at).toLocaleString()}
                </span>
              </div>
            )}

            <div>
              <label
                htmlFor="inspector-name"
                className="block text-[12px] font-medium text-slate-700 mb-1"
              >
                Inspector Name
              </label>
              <input
                id="inspector-name"
                type="text"
                required
                value={inspectorName}
                onChange={(e) => setInspectorName(e.target.value)}
                placeholder="e.g. Eng. Obada Khamayseh"
                className="w-full px-3 py-2 text-[13px] rounded-md border border-slate-300 bg-white focus:outline-none focus:border-slate-900"
              />
            </div>

            <div>
              <span className="block text-[12px] font-medium text-slate-700 mb-1.5">
                Verification Outcome
              </span>
              <div className="grid grid-cols-3 gap-2">
                {(
                  [
                    { id: "approved", label: "Approve Screening" },
                    { id: "needs_onsite", label: "Needs On-Site Check" },
                    { id: "rejected", label: "Reject / False Alarm" },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setInspectorStatus(opt.id)}
                    className={`px-3 py-2 rounded-md border text-[12px] font-medium transition-colors cursor-pointer ${
                      inspectorStatus === opt.id
                        ? "border-slate-900 bg-slate-900 text-white"
                        : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label
                htmlFor="inspector-notes"
                className="block text-[12px] font-medium text-slate-700 mb-1"
              >
                Field / Maintenance Notes (Optional)
              </label>
              <textarea
                id="inspector-notes"
                rows={3}
                value={inspectorNotes}
                onChange={(e) => setInspectorNotes(e.target.value)}
                placeholder="Add string ID, inverter notes, or follow-up work order reference..."
                className="w-full px-3 py-2 text-[13px] rounded-md border border-slate-300 bg-white focus:outline-none focus:border-slate-900"
              />
            </div>

            {reviewError && (
              <p className="text-[12px] text-red-700">{reviewError}</p>
            )}
            {reviewSavedMsg && (
              <div className="inline-flex items-center gap-1.5 text-[12px] text-emerald-700 font-medium">
                <CheckCircle2 className="w-4 h-4" />
                Inspector review saved to database.
              </div>
            )}

            <div>
              <button
                type="submit"
                disabled={savingReview}
                className="px-4 py-2 rounded-md bg-slate-900 text-white text-[13px] font-medium hover:bg-slate-800 disabled:bg-slate-400 cursor-pointer"
              >
                {savingReview ? "Saving Sign-Off..." : "Save Inspector Sign-Off"}
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
}
