import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  FileImage,
  Loader2,
  Play,
  Upload,
  X,
} from "lucide-react";
import type { SampleItem } from "../types/inspection";

export function imageHint(mode: "thermal" | "el", width: number, height: number) {
  const ratio = width / height;
  if (mode === "thermal" && (ratio < 0.45 || ratio > 0.8)) {
    return "Check the image type. Thermal expects a portrait infrared module crop. For a square EL cell, choose EL Cell Inspection.";
  }
  if (mode === "el" && (ratio < 0.7 || ratio > 1.4 || Math.min(width, height) < 32)) {
    return "Check the image type. EL expects a single square cell. For an infrared module, choose Thermal Inspection.";
  }
  return "";
}

interface UploadZoneProps {
  title: string;
  mode: "thermal" | "el";
  onFileChange: () => void;
  specLines: string[];
  accept?: string;
  disabled?: boolean;
  disabledReason?: string;
  loading: boolean;
  error: string | null;
  includeXai: boolean;
  onToggleXai: (val: boolean) => void;
  onRunFile: (file: File) => void;
  samples?: SampleItem[];
  onRunSample?: (sampleId: string) => void;
  activeSampleId?: string | null;
}

export function UploadZone({
  title,
  mode,
  onFileChange,
  specLines,
  accept = "image/jpeg,image/png,image/bmp,image/tiff,image/webp",
  disabled = false,
  disabledReason,
  loading,
  error,
  includeXai,
  onToggleXai,
  onRunFile,
  samples,
  onRunSample,
  activeSampleId,
}: UploadZoneProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [imgDims, setImgDims] = useState<{ w: number; h: number } | null>(null);

  const hint = imgDims && imageHint(mode, imgDims.w, imgDims.h);
  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  const pickFile = (file: File | undefined) => {
    if (!file || loading) return;
    onFileChange();
    const url = URL.createObjectURL(file);
    setSelectedFile(file);
    setPreviewUrl(url);
    setImgDims(null);
  };

  const clearFile = () => {
    onFileChange();
    setSelectedFile(null);
    setPreviewUrl(null);
    setImgDims(null);
    if (inputRef.current) inputRef.current.value = "";
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    if (disabled || loading) return;
    pickFile(e.dataTransfer.files?.[0]);
  };

  return (
    <div className="space-y-4">
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-[14px] font-semibold text-slate-900">{title}</h2>
          <span className="font-mono text-[11px] text-slate-500">Max 15 MB</span>
        </div>

        {/* Dropzone */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            if (!disabled && !loading) setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={handleDrop}
          onClick={() => {
            if (!disabled && !loading && !selectedFile) inputRef.current?.click();
          }}
          className={`relative border border-dashed rounded-md p-5 transition-colors ${
            disabled
              ? "border-slate-200 bg-slate-50 cursor-not-allowed opacity-70"
              : dragOver
              ? "border-amber-600 bg-amber-50/50"
              : selectedFile
              ? "border-slate-300 bg-slate-50/50"
              : "border-slate-300 hover:border-slate-400 bg-slate-50/40 cursor-pointer"
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept={accept}
            disabled={disabled || loading}
            onChange={(e) => pickFile(e.target.files?.[0])}
            className="hidden"
          />

          {!selectedFile ? (
            <div className="py-5 text-center">
              <div className="w-10 h-10 rounded-md bg-white border border-slate-200 mx-auto mb-3 flex items-center justify-center">
                <Upload className="w-4 h-4 text-slate-600" strokeWidth={1.8} />
              </div>
              <p className="text-[13px] font-medium text-slate-800">
                Drop an inspection image here, or{" "}
                <span className="text-amber-700 underline underline-offset-2">
                  browse files
                </span>
              </p>
              <p className="text-[12px] text-slate-500 mt-1">
                JPEG, PNG, BMP, TIFF or WebP
              </p>
            </div>
          ) : (
            <div className="flex items-start gap-4">
              <div className="w-20 h-24 rounded bg-slate-900 border border-slate-200 overflow-hidden shrink-0 flex items-center justify-center">
                {previewUrl ? (
                  <img
                    key={previewUrl}
                    onLoad={({ currentTarget }) => setImgDims({ w: currentTarget.naturalWidth, h: currentTarget.naturalHeight })}
                    src={previewUrl}
                    alt="Selected preview"
                    className="w-full h-full object-contain"
                  />
                ) : (
                  <FileImage className="w-6 h-6 text-slate-400" />
                )}
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex items-start justify-between gap-2">
                  <p className="text-[13px] font-medium text-slate-900 truncate">
                    {selectedFile.name}
                  </p>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      clearFile();
                    }}
                    className="p-1 text-slate-400 hover:text-slate-700 rounded cursor-pointer"
                    disabled={loading}
                    aria-label="Remove selected file"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
                <div className="mt-2 grid grid-cols-2 gap-2 text-[11px] font-mono text-slate-600">
                  <div className="bg-white border border-slate-200 rounded px-2 py-1">
                    Size: {(selectedFile.size / 1024).toFixed(1)} KB
                  </div>
                  <div className="bg-white border border-slate-200 rounded px-2 py-1">
                    Dims: {imgDims ? `${imgDims.w}×${imgDims.h}` : "Reading..."}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    inputRef.current?.click();
                  }}
                  disabled={loading}
                  className="mt-2.5 text-[12px] font-medium text-slate-600 hover:text-slate-900 underline underline-offset-2 cursor-pointer"
                >
                  Choose a different file
                </button>
              </div>
            </div>
          )}
        </div>

        {hint && (
          <p role="status" className="mt-3 rounded-md bg-amber-50 p-3 text-xs leading-relaxed text-amber-950">
            {hint} You can still run the inspection.
          </p>
        )}

        {/* Options & Primary CTA */}
        <div className="mt-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <label className="inline-flex items-center gap-2 text-[12px] text-slate-700 select-none cursor-pointer">
            <input
              type="checkbox"
              checked={includeXai}
              onChange={(e) => onToggleXai(e.target.checked)}
              disabled={disabled || loading}
              className="rounded border-slate-300 text-amber-600 focus:ring-amber-600"
            />
            Generate attention overlay
          </label>

          <button
            type="button"
            disabled={disabled || loading || !selectedFile}
            onClick={() => selectedFile && onRunFile(selectedFile)}
            className="inline-flex items-center justify-center gap-2 px-4 py-2 rounded-md text-[13px] font-medium bg-slate-900 text-white hover:bg-slate-800 disabled:bg-slate-300 disabled:text-slate-500 disabled:cursor-not-allowed transition-colors cursor-pointer"
          >
            {loading ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Running Screening...
              </>
            ) : (
              <>
                <Play className="w-3.5 h-3.5 fill-current" />
                Run Inspection
              </>
            )}
          </button>
        </div>

        {disabled && disabledReason && (
          <div className="mt-3 p-3 rounded-md bg-slate-100 border border-slate-200 text-[12px] text-slate-700">
            {disabledReason}
          </div>
        )}

        {error && (
          <div
            role="alert"
            className="mt-3 p-3 rounded-md bg-red-50 border border-red-200 flex items-start gap-2.5 text-[12px] text-red-800"
          >
            <AlertCircle className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
            <div>
              <span className="font-semibold">Inspection failed: </span>
              {error}
            </div>
          </div>
        )}

        {/* Technical Input Spec */}
        <div className="mt-4 pt-3.5 border-t border-slate-100">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-1.5">
            Supported Input Specification
          </div>
          <ul className="space-y-1 text-[12px] text-slate-600">
            {specLines.map((line) => (
              <li key={line} className="flex items-start gap-2">
                <span className="text-slate-400 select-none">•</span>
                <span>{line}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      {/* Quick Held-Out Test Samples */}
      {samples && samples.length > 0 && onRunSample && (
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h3 className="text-[13px] font-semibold text-slate-900">
                Try a sample
              </h3>
              <p className="text-[12px] text-slate-500 mt-0.5">
                Select an example to run the model and save the result.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {samples.map((s) => {
              const isThisLoading = loading && activeSampleId === s.sample_id;
              const isOod = s.sample_id === "non_pv_warning";
              return (
                <button
                  key={s.sample_id}
                  type="button"
                  disabled={disabled || loading}
                  onClick={() => { clearFile(); onRunSample(s.sample_id); }}
                  className={`text-left p-2.5 rounded-md border transition-colors cursor-pointer disabled:opacity-50 ${
                    isOod
                      ? "border-amber-200 bg-amber-50/40 hover:bg-amber-50"
                      : "border-slate-200 hover:border-slate-300 hover:bg-slate-50"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[12px] font-semibold text-slate-900">
                      {s.label}
                    </span>
                    {isThisLoading && (
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-amber-700 shrink-0" />
                    )}
                  </div>
                  <p className="text-[11px] text-slate-500 mt-0.5 line-clamp-2">
                    {s.expected_behavior}
                  </p>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
