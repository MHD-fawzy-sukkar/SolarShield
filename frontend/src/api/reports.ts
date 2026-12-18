import { useEffect, useState } from "react";
import type { InspectionMode, PerClassMetric, ThermalBenchmarksPayload } from "../types/inspection";
import { fetchThermalBenchmarks } from "./client";

type Experiment = { model_name: string; oof_macro_f1: string; oof_accuracy: string; oof_suspected_f1: string };

interface ElReport {
  development_comparison?: Experiment[];
  dataset: { total_images: number; total_modules: number };
  overall_metrics: { accuracy: number; macro_f1: number; ece_decision: number };
  per_class_metrics: Record<string, Omit<PerClassMetric, "f1"> & { "f1-score": number }>;
  confusion_matrix: number[][];
  matrix_order: string[];
  target_evaluation: { target_macro_f1: number };
}

export interface ModelReport {
  samples: number;
  accuracy: number;
  f1: number;
  target: number;
  ece: number;
  labels: string[];
  matrix: number[][];
  metrics: Record<string, PerClassMetric>;
  thermal?: ThermalBenchmarksPayload;
  experiments?: Experiment[];
}

async function loadReport(mode: InspectionMode): Promise<ModelReport> {
  if (mode === "thermal") {
    const thermal = await fetchThermalBenchmarks();
    const test = thermal.test_report;
    const model = test?.results.find(row => row.type === "soft_voting_ensemble");
    if (!model || !test) throw new Error("Thermal evaluation unavailable");
    return {
      samples: test.test_samples, accuracy: model.test_acc, f1: model.test_macro_f1,
      target: 0.7, ece: model.test_ece, labels: Object.keys(model.per_class),
      matrix: model.confusion_matrix, metrics: model.per_class, thermal,
    };
  }

  const response = await fetch("/api/v1/benchmarks/el");
  if (!response.ok) throw new Error("EL evaluation unavailable");
  const report: ElReport = await response.json();
  const metrics = Object.fromEntries(report.matrix_order.map(label => {
    const row = report.per_class_metrics[label];
    return [label, { ...row, f1: row["f1-score"] }];
  }));
  return {
    samples: report.dataset.total_images, accuracy: report.overall_metrics.accuracy,
    f1: report.overall_metrics.macro_f1, target: report.target_evaluation.target_macro_f1,
    ece: report.overall_metrics.ece_decision, labels: report.matrix_order,
    matrix: report.confusion_matrix, metrics, experiments: report.development_comparison,
  };
}

export function useReport(mode: InspectionMode) {
  const [report, setReport] = useState<ModelReport | null>();
  useEffect(() => {
    let current = true;
    setReport(undefined);
    loadReport(mode).then(data => {
      if (current) setReport(data);
    }).catch(() => {
      if (current) setReport(null);
    });
    return () => { current = false; };
  }, [mode]);
  return report;
}
