import { useCallback, useEffect, useState } from "react";
import { RefreshCw, ShieldAlert } from "lucide-react";
import { fetchInspectionDetail, fetchInspections } from "../api/client";
import { ResultsPanel } from "../components/ResultsPanel";
import type { GenAIConfig, InspectionDetail, InspectionSummary } from "../types/inspection";

interface HistoryPageProps {
  genaiConfig: GenAIConfig;
  onOpenGenAISettings: () => void;
}

export function HistoryPage({
  genaiConfig,
  onOpenGenAISettings,
}: HistoryPageProps) {
  const [rows, setRows] = useState<InspectionSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [modeFilter, setModeFilter] = useState("all");
  const [statusFilter, setStatusFilter] = useState("all");
  const [flaggedOnly, setFlaggedOnly] = useState(false);

  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<InspectionDetail | null>(null);

  const loadList = useCallback(async () => {
    setSelectedDetail(null);
    setSelectedId(null);
    setLoading(true);
    try {
      const data = await fetchInspections({
        mode: modeFilter,
        status: statusFilter,
        flaggedOnly,
      });
      setRows(data);
    } finally {
      setLoading(false);
    }
  }, [modeFilter, statusFilter, flaggedOnly]);

  useEffect(() => {
    loadList();
  }, [loadList]);

  useEffect(() => {
    if (selectedId === null) return;
    let current = true;
    fetchInspectionDetail(selectedId).then(detail => {
      if (current) setSelectedDetail(detail);
    });
    return () => { current = false; };
  }, [selectedId]);

  const openRow = (id: number) => {
    if (id === selectedId) return;
    setSelectedDetail(null);
    setSelectedId(id);
  };

  const handleUpdated = (updated: InspectionDetail) => {
    setSelectedDetail(updated);
    setRows((prev) =>
      prev.map((r) =>
        r.id === updated.id
          ? {
              ...r,
              inspector_status: updated.inspector_status,
              inspector_name: updated.inspector_name,
            }
          : r
      )
    );
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3 pb-4 border-b border-slate-200">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight text-slate-900">
            Inspection Log
          </h1>
          <p className="text-[13px] text-slate-600 mt-0.5">
            Persisted screening records, flagged cases, and qualified inspector sign-offs.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={modeFilter}
            onChange={(e) => setModeFilter(e.target.value)}
            className="px-2.5 py-1.5 text-[12px] rounded-md border border-slate-300 bg-white text-slate-700"
          >
            <option value="all">All Modes</option>
            <option value="thermal">Thermal</option>
            <option value="el">EL Cell</option>
          </select>

          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="px-2.5 py-1.5 text-[12px] rounded-md border border-slate-300 bg-white text-slate-700"
          >
            <option value="all">All Statuses</option>
            <option value="pending">Pending Review</option>
            <option value="approved">Approved</option>
            <option value="needs_onsite">Needs On-Site</option>
            <option value="rejected">Rejected</option>
          </select>

          <label className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border border-slate-300 bg-white text-[12px] text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              checked={flaggedOnly}
              onChange={(e) => setFlaggedOnly(e.target.checked)}
              className="rounded border-slate-300 text-amber-600"
            />
            Flagged Only
          </label>

          <button
            type="button"
            onClick={loadList}
            className="p-1.5 rounded-md border border-slate-300 bg-white text-slate-600 hover:text-slate-900 cursor-pointer"
            title="Refresh log"
          >
            <RefreshCw className={`w-4 h-4 ${loading ? "animate-spin" : ""}`} />
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="xl:col-span-5 bg-white border border-slate-200 rounded-lg overflow-hidden">
          {rows.length === 0 ? (
            <div className="p-8 text-center text-[13px] text-slate-500">
              {loading
                ? "Loading inspection records..."
                : "No inspection records match the selected filters."}
            </div>
          ) : (
            <div className="divide-y divide-slate-100 max-h-[680px] overflow-y-auto">
              {rows.map((r) => {
                const isSelected = r.id === selectedId;
                return (
                  <button
                    key={r.id}
                    type="button"
                    onClick={() => openRow(r.id)}
                    className={`w-full text-left px-4 py-3 transition-colors cursor-pointer ${
                      isSelected ? "bg-slate-900 text-white" : "hover:bg-slate-50"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        <span
                          className={`font-mono text-[11px] ${
                            isSelected ? "text-slate-300" : "text-slate-500"
                          }`}
                        >
                          #{r.id} · {r.inspection_mode === "el" ? "EL" : "Thermal"}
                        </span>
                        <span className="text-[13px] font-semibold truncate">
                          {r.predicted_class}
                        </span>
                        {r.review_flag && (
                          <ShieldAlert
                            className={`w-3.5 h-3.5 shrink-0 ${
                              isSelected ? "text-amber-400" : "text-amber-600"
                            }`}
                          />
                        )}
                      </div>
                      <span className="font-mono text-[12px] tabular-nums font-medium shrink-0">
                        {(r.calibrated_confidence * 100).toFixed(1)}%
                      </span>
                    </div>

                    <div
                      className={`mt-1 flex items-center justify-between gap-2 text-[11px] ${
                        isSelected ? "text-slate-300" : "text-slate-500"
                      }`}
                    >
                      <span className="truncate">{r.filename}</span>
                      <span className="font-mono uppercase shrink-0">
                        {r.inspector_status.replace("_", " ")}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <div className="xl:col-span-7">
          <ResultsPanel
            result={selectedDetail}
            onResultUpdated={handleUpdated}
            genaiConfig={genaiConfig}
            onOpenGenAISettings={onOpenGenAISettings}
          />
        </div>
      </div>
    </div>
  );
}
