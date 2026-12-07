import type {
  GenAIConfig,
  HealthStatus,
  InspectionDetail,
  InspectionSummary,
  InspectorStatus,
  SampleItem,
  ThermalBenchmarksPayload,
} from "../types/inspection";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") {
        detail = body.detail;
      } else if (Array.isArray(body?.detail) && body.detail[0]?.msg) {
        detail = body.detail[0].msg;
      }
    } catch {
      // Fallback to default message
    }
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch("/health");
  return handleResponse<HealthStatus>(res);
}

export async function inspectThermalFile(
  file: File,
  includeXai = true
): Promise<InspectionDetail> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`/api/v1/inspect/thermal?include_xai=${includeXai}`, {
    method: "POST",
    body: form,
  });
  return handleResponse<InspectionDetail>(res);
}

export async function inspectElFile(
  file: File,
  includeXai = true
): Promise<InspectionDetail> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`/api/v1/inspect/el?include_xai=${includeXai}`, {
    method: "POST",
    body: form,
  });
  return handleResponse<InspectionDetail>(res);
}

export async function fetchThermalSamples(): Promise<SampleItem[]> {
  const res = await fetch("/api/v1/samples/thermal");
  return handleResponse<SampleItem[]>(res);
}

export async function inspectThermalSample(
  sampleId: string,
  includeXai = true
): Promise<InspectionDetail> {
  const res = await fetch(
    `/api/v1/samples/thermal/${encodeURIComponent(sampleId)}/inspect?include_xai=${includeXai}`,
    { method: "POST" }
  );
  return handleResponse<InspectionDetail>(res);
}

export async function fetchInspections(params?: {
  mode?: string;
  status?: string;
  flaggedOnly?: boolean;
}): Promise<InspectionSummary[]> {
  const qs = new URLSearchParams();
  if (params?.mode && params.mode !== "all") qs.set("mode", params.mode);
  if (params?.status && params.status !== "all") qs.set("status", params.status);
  if (params?.flaggedOnly) qs.set("flagged_only", "true");
  const query = qs.toString() ? `?${qs.toString()}` : "";
  const res = await fetch(`/api/v1/inspections${query}`);
  return handleResponse<InspectionSummary[]>(res);
}

export async function fetchInspectionDetail(id: number): Promise<InspectionDetail> {
  const res = await fetch(`/api/v1/inspections/${id}`);
  return handleResponse<InspectionDetail>(res);
}

export async function submitInspectorReview(
  id: number,
  payload: {
    inspector_status: InspectorStatus;
    inspector_name: string;
    inspector_notes: string;
  }
): Promise<InspectionDetail> {
  const res = await fetch(`/api/v1/inspections/${id}/review`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleResponse<InspectionDetail>(res);
}

export async function generateGenAINote(
  id: number,
  config: GenAIConfig
): Promise<InspectionDetail> {
  const res = await fetch(`/api/v1/inspections/${id}/generate-note`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      provider: config.provider,
      api_key: config.apiKey,
      model: config.model || undefined,
      custom_base_url: config.provider === "custom" ? config.customBaseUrl : undefined,
    }),
  });
  return handleResponse<InspectionDetail>(res);
}

export async function fetchThermalBenchmarks(): Promise<ThermalBenchmarksPayload> {
  const res = await fetch("/api/v1/benchmarks/thermal");
  return handleResponse<ThermalBenchmarksPayload>(res);
}
