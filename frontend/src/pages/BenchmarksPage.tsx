import { useEffect, useState } from "react";
import { fetchThermalBenchmarks } from "../api/client";
import type { ThermalBenchmarksPayload } from "../types/inspection";

export function BenchmarksPage() {
  const [data, setData] = useState<ThermalBenchmarksPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchThermalBenchmarks()
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load benchmarks."))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-8 text-[13px] text-slate-500">
        Loading verified evaluation artifacts...
      </div>
    );
  }

  if (error || !data?.available || !data.test_report) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-8 text-[13px] text-slate-600">
        {error ?? "Held-out evaluation artifacts are not available on the server."}
      </div>
    );
  }

  const results = data.test_report.results;
  const ensemble = results[0];
  const perClassEntries = Object.entries(ensemble.per_class).sort(
    (a, b) => b[1].f1 - a[1].f1
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2 pb-4 border-b border-slate-200">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight text-slate-900">
            Model Benchmarks &amp; Calibration
          </h1>
          <p className="text-[13px] text-slate-600 mt-0.5">
            Verified single-pass evaluation on the held-out InfraredSolarModules test split (
            {data.test_report.test_samples.toLocaleString()} unseen images, 12 classes).
          </p>
        </div>
        <div className="text-[11px] font-mono text-slate-500 bg-white border border-slate-200 rounded px-2.5 py-1">
          Source: thermal/model/artifacts/04_test_evaluation
        </div>
      </div>

      {/* Key Summary Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-[11px] uppercase tracking-wider font-medium text-slate-500">
            Ensemble Test Macro-F1
          </div>
          <div className="font-mono text-[24px] font-semibold text-slate-900 tabular-nums mt-1">
            {ensemble.test_macro_f1.toFixed(4)}
          </div>
          <div className="text-[11.5px] text-emerald-700 font-medium mt-0.5">
            Target ≥ 0.7000 (+{((ensemble.test_macro_f1 - 0.7) * 100).toFixed(2)} pts)
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-[11px] uppercase tracking-wider font-medium text-slate-500">
            Ensemble Test Accuracy
          </div>
          <div className="font-mono text-[24px] font-semibold text-slate-900 tabular-nums mt-1">
            {(ensemble.test_acc * 100).toFixed(2)}%
          </div>
          <div className="text-[11.5px] text-slate-500 mt-0.5">
            Across 2,996 held-out images
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-[11px] uppercase tracking-wider font-medium text-slate-500">
            Calibrated Test ECE
          </div>
          <div className="font-mono text-[24px] font-semibold text-slate-900 tabular-nums mt-1">
            {ensemble.test_ece.toFixed(4)}
          </div>
          <div className="text-[11.5px] text-slate-500 mt-0.5">
            Down from {ensemble.test_ece_uncalibrated.toFixed(4)} raw
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-[11px] uppercase tracking-wider font-medium text-slate-500">
            CPU Inference / Size
          </div>
          <div className="font-mono text-[24px] font-semibold text-slate-900 tabular-nums mt-1">
            {ensemble.cpu_inference_ms.toFixed(1)} ms
          </div>
          <div className="text-[11.5px] text-slate-500 mt-0.5">
            {ensemble.weights_size_mb.toFixed(1)} MB combined weights
          </div>
        </div>
      </div>

      {/* Architecture Benchmark Table */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200">
          <h2 className="text-[14px] font-semibold text-slate-900">
            Architecture Comparison (Identical Splits &amp; Training Conditions)
          </h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-[12.5px] text-left">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
              <tr>
                <th className="px-4 py-2.5 font-medium">Model</th>
                <th className="px-4 py-2.5 font-medium text-right">Test Macro-F1</th>
                <th className="px-4 py-2.5 font-medium text-right">Test Acc</th>
                <th className="px-4 py-2.5 font-medium text-right">ECE (Raw → Cal)</th>
                <th className="px-4 py-2.5 font-medium text-right">Brier</th>
                <th className="px-4 py-2.5 font-medium text-right">CPU (ms)</th>
                <th className="px-4 py-2.5 font-medium text-right">Size (MB)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {results.map((r) => {
                const isEns = r.type === "soft_voting_ensemble";
                return (
                  <tr key={r.name} className={isEns ? "bg-amber-50/50 font-medium" : ""}>
                    <td className="px-4 py-2.5 text-slate-900">
                      <span className="font-mono text-[12px]">{r.name}</span>
                      {isEns && (
                        <span className="ml-2 inline-flex px-1.5 py-0.5 rounded bg-slate-900 text-white text-[10px] font-sans uppercase tracking-wider">
                          Deployed
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono font-semibold text-slate-900">
                      {r.test_macro_f1.toFixed(4)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-700">
                      {(r.test_acc * 100).toFixed(2)}%
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-700">
                      {r.test_ece_uncalibrated.toFixed(4)} → {r.test_ece.toFixed(4)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-700">
                      {r.test_brier.toFixed(4)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-700">
                      {r.cpu_inference_ms.toFixed(2)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-700">
                      {r.weights_size_mb.toFixed(2)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Per-Class & Resolution Comparison Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-7 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200">
            <h2 className="text-[14px] font-semibold text-slate-900">
              Per-Class Held-Out Performance (Deployed Ensemble)
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-[12px] text-left">
              <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                <tr>
                  <th className="px-4 py-2 font-medium">Anomaly Class</th>
                  <th className="px-4 py-2 font-medium text-right">Precision</th>
                  <th className="px-4 py-2 font-medium text-right">Recall</th>
                  <th className="px-4 py-2 font-medium text-right">F1-Score</th>
                  <th className="px-4 py-2 font-medium text-right">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {perClassEntries.map(([cls, m]) => (
                  <tr key={cls}>
                    <td className="px-4 py-2 font-sans font-medium text-slate-900">{cls}</td>
                    <td className="px-4 py-2 text-right text-slate-700">{m.precision.toFixed(4)}</td>
                    <td className="px-4 py-2 text-right text-slate-700">{m.recall.toFixed(4)}</td>
                    <td className="px-4 py-2 text-right font-semibold text-slate-900">{m.f1.toFixed(4)}</td>
                    <td className="px-4 py-2 text-right text-slate-500">{m.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {data.resolution_comparison && (
          <div className="xl:col-span-5 bg-white border border-slate-200 rounded-lg overflow-hidden self-start">
            <div className="px-5 py-3.5 border-b border-slate-200">
              <h2 className="text-[14px] font-semibold text-slate-900">
                Input Resolution Study (`96×160` vs `224×224`)
              </h2>
              <p className="text-[12px] text-slate-500 mt-0.5">
                Aspect-ratio-preserving Bicubic scaling (zero geometric distortion).
              </p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-[12px] text-left">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <tr>
                    <th className="px-4 py-2 font-medium">Configuration</th>
                    <th className="px-4 py-2 font-medium text-right">Val F1</th>
                    <th className="px-4 py-2 font-medium text-right">Test F1</th>
                    <th className="px-4 py-2 font-medium text-right">CPU (ms)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {data.resolution_comparison.map((row) => (
                    <tr key={row.config}>
                      <td className="px-4 py-2.5 font-sans text-slate-800">{row.config}</td>
                      <td className="px-4 py-2.5 text-right text-slate-700">{row.val_macro_f1.toFixed(4)}</td>
                      <td className="px-4 py-2.5 text-right font-semibold text-slate-900">{row.test_macro_f1.toFixed(4)}</td>
                      <td className="px-4 py-2.5 text-right text-slate-700">{row.cpu_ms.toFixed(1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
