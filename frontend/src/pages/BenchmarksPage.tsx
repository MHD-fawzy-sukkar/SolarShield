import { useState } from "react";
import { useReport, type ModelReport } from "../api/reports";
import type { InspectionMode, ThermalBenchmarksPayload } from "../types/inspection";

const methods = {
  thermal: {
    dataset: "InfraredSolarModules · 12 classes",
    split: "19,972 grayscale module crops. The class-stratified split contains 13,980 training, 2,996 validation and 2,996 test images.",
    input: "A 24 × 40 module crop scales to 96 × 160 pixels. The model uses one channel and normalization statistics computed on the training set.",
    training: "The team tested six architectures with class-weighted loss. The selected ensemble combines EfficientNet-B0, DenseNet121 and MobileNetV3-Large.",
    decision: "Each network uses temperature scaling fitted on validation images. The model averages the three probability vectors, recalibrates the average and selects the highest class.",
    review: "Review triggers include confidence below 65%, high uncertainty, disagreement or an unusual input. HiResCAM uses EfficientNet-B0 to highlight relevant areas.",
    limitation: "Soiling and Cell-Multi have the lowest F1 scores. Check subtle surface patterns and multi-cell faults carefully.",
  },
  el: {
    dataset: "ELPV · 3 classes",
    split: "2,624 cells from 44 modules. Development used 2,223 cells from 37 modules. All 401 test cells came from seven separate modules.",
    input: "For a typical 300 × 300 cell, preprocessing trims the outer 8 pixels and adjusts contrast. Swin-T receives 224 × 224 inputs and DINOv3 receives 304 × 304.",
    training: "Experiments progressed from a four-class baseline through ordinal learning, cross-validation and cell-type specialists. Model 5 combines two Swin-T and two DINOv3 Small checkpoints.",
    decision: "The intermediate ELPV labels 1/3 and 2/3 form one suspected class. Swin-T uses temperature scaling and DINOv3 retains its original probabilities. The decision gives the suspected class a 1.3× weight after averaging. This changed 16 of 401 decisions.",
    review: "Suspected defects always go to review. Uncertain predictions, model disagreement and input warnings also trigger review. Grad-CAM++ shows areas of attention.",
    limitation: "Only 28 of 102 suspected predictions matched the reference label. Review flagged 91 of 101 errors, while 10 errors went unflagged.",
  },
};

export function BenchmarksPage() {
  const [mode, setMode] = useState<InspectionMode>("thermal");
  return (
    <div className="space-y-5">
      <h1 className="text-2xl font-semibold tracking-tight">Model benchmarks</h1>
      <div className="inline-flex bg-slate-200/70 rounded-lg p-1 gap-1">
        {(["thermal", "el"] as const).map(key => (
          <button key={key} type="button" aria-pressed={mode === key} onClick={() => setMode(key)}
            className={`rounded-md text-sm font-medium px-5 py-2 cursor-pointer ${mode === key ? "bg-slate-900 text-white" : "text-slate-700"}`}>
            {key === "thermal" ? "Thermal" : "EL Model 5"}
          </button>
        ))}
      </div>
      <ReportPanel key={mode} mode={mode} />
    </div>
  );
}

function ReportPanel({ mode }: { mode: InspectionMode }) {
  const data = useReport(mode);
  const method = methods[mode];
  if (!data) return <p role="status">{data === null ? "Evaluation unavailable. Check the backend reports." : "Loading evaluation…"}</p>;
  const aboveTarget = data.f1 >= data.target;
  return (
    <section className="space-y-5">
      <div>
        <h2 className="font-semibold">{method.dataset}</h2>
        <p className="mt-1 text-sm text-slate-600">{method.split}</p>
      </div>
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        {[
          ["Test accuracy", (data.accuracy * 100).toFixed(2) + "%", "Correct predictions"],
          ["Macro F1", data.f1.toFixed(4), (aboveTarget ? "Meets" : "Below") + " target of " + data.target.toFixed(2)],
          ["Calibration error", data.ece.toFixed(4), "Decision ECE · lower is better"],
          ["Test images", data.samples.toLocaleString(), "Held out from training"],
        ].map(([title, value, note]) => (
          <div key={title} className="rounded-lg border border-slate-200 bg-white p-4">
            <h3 className="text-xs font-medium text-slate-600">{title}</h3>
            <div className="my-1 text-2xl font-semibold tabular-nums">{value}</div>
            <div className={`text-xs ${note.startsWith("Below") ? "text-amber-800" : "text-slate-500"}`}>{note}</div>
          </div>
        ))}
      </div>
      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <h3 className="font-semibold">Performance by class</h3>
        <p className="my-2 text-sm text-slate-600">{method.limitation}</p>
        <div className="overflow-x-auto">
          <table className="text-sm text-right w-full tabular-nums whitespace-nowrap">
            <thead><tr className="text-xs text-slate-500">
              <th className="text-left py-3 pr-4">Class</th>
              {["Precision", "Recall", "F1", "Images"].map(label => <th className="pl-5" key={label}>{label}</th>)}
            </tr></thead>
            <tbody>{data.labels.map(label => {
              const row = data.metrics[label];
              return (
                <tr key={label} className="border-t border-slate-100">
                  <th className="text-left font-medium py-2 pr-3">{label}</th>
                  <td>{row.precision.toFixed(4)}</td><td>{row.recall.toFixed(4)}</td>
                  <td className="pl-5"><div className="flex gap-2 items-center justify-end">
                    <div className="hidden sm:block h-2 w-24 bg-slate-100 rounded">
                      <div className="h-full rounded bg-teal-600" style={{width: row.f1 * 100 + "%"}} />
                    </div>{row.f1.toFixed(4)}
                  </div></td>
                  <td>{row.support}</td>
                </tr>
              );
            })}</tbody>
          </table>
        </div>
        <p className="text-xs text-slate-500 mt-3">Precision measures how often a prediction is correct. Recall measures how many real cases are found. F1 balances both. Macro F1 gives each class equal weight.</p>
      </div>
      <details className="rounded-lg border border-slate-200 bg-white p-5">
        <summary className="cursor-pointer font-semibold">How the model works</summary>
        <dl className="text-sm leading-relaxed">
          {[["Image preparation", method.input], ["Training", method.training], ["Decision", method.decision], ["Review", method.review]].map(([title, text]) => (
            <div key={title} className="mt-3"><dt className="font-medium">{title}</dt><dd className="text-slate-600">{text}</dd></div>
          ))}
        </dl>
      </details>
      <ConfusionMatrix data={data} />
      {data.experiments && (
        <details className="rounded-lg border border-slate-200 bg-white p-5">
          <summary className="cursor-pointer font-semibold">Architecture experiments</summary>
          <p className="my-3 text-sm text-slate-600">Cross-validation on the development cells. The final ensemble was tested separately on the 401 cells above.</p>
          <div className="overflow-x-auto">
            <table className="text-sm text-right tabular-nums w-full whitespace-nowrap">
              <thead><tr><th className="text-left">Model</th><th>Accuracy</th><th className="pl-4">Macro F1</th><th className="pl-4">Suspected F1</th></tr></thead>
              <tbody>{data.experiments.map(row => (
                <tr key={row.model_name} className="border-t border-slate-100">
                  <td className="py-2 pr-4 text-left">{row.model_name}</td>
                  <td>{(Number(row.oof_accuracy) * 100).toFixed(2)}%</td>
                  <td>{row.oof_macro_f1}</td><td>{row.oof_suspected_f1}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        </details>
      )}
      {data.thermal && <ThermalComparison data={data.thermal} />}
    </section>
  );
}

function ConfusionMatrix({ data }: { data: ModelReport }) {
  return (
    <details className="rounded-lg border border-slate-200 bg-white p-5">
      <summary className="cursor-pointer font-semibold">Confusion matrix</summary>
      <p className="my-3 text-sm text-slate-600">Rows show reference labels. Columns show predictions. Green cells count correct decisions and amber cells count errors.</p>
      <div className="overflow-x-auto">
        <table className="text-xs text-center tabular-nums border-separate border-spacing-1">
          <thead><tr><th>Actual ↓</th>{data.labels.map(label => <th key={label} className="px-2">{label}</th>)}</tr></thead>
          <tbody>{data.matrix.map((row, i) => (
            <tr key={data.labels[i]}>
              <th className="text-left whitespace-nowrap pr-2">{data.labels[i]}</th>
              {row.map((count, j) => (
                <td key={j} className={`p-2 rounded ${i === j ? "bg-teal-100 text-teal-950" : count ? "bg-amber-100 text-amber-950" : "bg-slate-50 text-slate-400"}`}>
                  {count}
                </td>
              ))}
            </tr>
          ))}</tbody>
        </table>
      </div>
    </details>
  );
}

function ThermalComparison({ data }: { data: ThermalBenchmarksPayload }) {
  const results = data.test_report?.results ?? [];
  return (
    <details className="space-y-4 rounded-lg border border-slate-200 bg-white p-5">
      <summary className="cursor-pointer font-semibold">Architecture and resolution experiments</summary>
      {/* Architecture Benchmark Table */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200">
          <h2 className="text-[14px] font-semibold text-slate-900">
            Thermal architecture comparison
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

        {data.resolution_comparison && (
          <div className="xl:col-span-5 bg-white border border-slate-200 rounded-lg overflow-hidden self-start">
            <div className="px-5 py-3.5 border-b border-slate-200">
              <h2 className="text-[14px] font-semibold text-slate-900">
                Input Resolution Study (96×160 vs 224×224)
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
    </details>
  );
}
