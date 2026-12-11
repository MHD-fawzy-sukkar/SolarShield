import { useEffect, useState } from "react";
import { Eye, EyeOff, KeyRound, Lock, Trash2, X } from "lucide-react";
import type { GenAIConfig, GenAIProvider } from "../types/inspection";

export const GENAI_PRESETS: Record<
  GenAIProvider,
  { label: string; baseUrl: string; defaultModel: string; keyHint: string }
> = {
  xai: {
    label: "xAI Grok",
    baseUrl: "https://api.x.ai/v1",
    defaultModel: "grok-3-mini",
    keyHint: "xai-...",
  },
  groq: {
    label: "Groq",
    baseUrl: "https://api.groq.com/openai/v1",
    defaultModel: "llama-3.3-70b-versatile",
    keyHint: "gsk_...",
  },
  gemini: {
    label: "Google Gemini",
    baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
    defaultModel: "gemini-2.5-flash",
    keyHint: "AIza...",
  },
  openai: {
    label: "OpenAI",
    baseUrl: "https://api.openai.com/v1",
    defaultModel: "gpt-4o-mini",
    keyHint: "sk-...",
  },
  custom: {
    label: "Custom OpenAI-Compatible",
    baseUrl: "",
    defaultModel: "",
    keyHint: "Bearer token",
  },
};

interface GenAISettingsModalProps {
  open: boolean;
  config: GenAIConfig;
  onSave: (cfg: GenAIConfig) => void;
  onClear: () => void;
  onClose: () => void;
}

export function GenAISettingsModal({
  open,
  config,
  onSave,
  onClear,
  onClose,
}: GenAISettingsModalProps) {
  const [provider, setProvider] = useState<GenAIProvider>(config.provider);
  const [apiKey, setApiKey] = useState(config.apiKey);
  const [model, setModel] = useState(config.model);
  const [customBaseUrl, setCustomBaseUrl] = useState(config.customBaseUrl);
  const [showKey, setShowKey] = useState(false);

  useEffect(() => {
    if (!open) return;
    setProvider(config.provider);
    setApiKey(config.apiKey);
    setModel(config.model || GENAI_PRESETS[config.provider].defaultModel);
    setCustomBaseUrl(config.customBaseUrl);
    setShowKey(false);
  }, [open, config]);

  if (!open) return null;

  const preset = GENAI_PRESETS[provider];

  const handleProviderChange = (next: GenAIProvider) => {
    setProvider(next);
    setModel(GENAI_PRESETS[next].defaultModel);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onSave({
      provider,
      apiKey: apiKey.trim(),
      model: model.trim() || preset.defaultModel,
      customBaseUrl: customBaseUrl.trim(),
    });
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-900/45 flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="genai-modal-title"
    >
      <div className="bg-white border border-slate-200 rounded-lg w-full max-w-lg shadow-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <KeyRound className="w-4 h-4 text-amber-700" />
            <h2 id="genai-modal-title" className="text-[15px] font-semibold text-slate-900">
              GenAI Inspection Note Provider (BYOK)
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1 text-slate-400 hover:text-slate-700 rounded cursor-pointer"
            aria-label="Close"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-5 space-y-4">
          <p className="text-[12.5px] text-slate-600 leading-relaxed">
            Connect your own LLM API key (e.g., <strong>xAI Grok</strong>,{" "}
            <strong>Groq</strong>, <strong>Gemini</strong>, or <strong>OpenAI</strong>) to
            draft structured technician notes from validated screening outputs.
          </p>

          {/* Provider Selection */}
          <div>
            <label
              htmlFor="genai-provider"
              className="block text-[12px] font-medium text-slate-700 mb-1"
            >
              API Provider
            </label>
            <select
              id="genai-provider"
              value={provider}
              onChange={(e) => handleProviderChange(e.target.value as GenAIProvider)}
              className="w-full px-3 py-2 text-[13px] rounded-md border border-slate-300 bg-white focus:outline-none focus:border-slate-900"
            >
              {(Object.keys(GENAI_PRESETS) as GenAIProvider[]).map((k) => (
                <option key={k} value={k}>
                  {GENAI_PRESETS[k].label}
                </option>
              ))}
            </select>
          </div>

          {/* Model ID */}
          <div>
            <label
              htmlFor="genai-model"
              className="block text-[12px] font-medium text-slate-700 mb-1"
            >
              Model Name
            </label>
            <input
              id="genai-model"
              type="text"
              required
              value={model}
              onChange={(e) => setModel(e.target.value)}
              placeholder={preset.defaultModel || "e.g. grok-3-mini"}
              className="w-full px-3 py-2 text-[13px] font-mono rounded-md border border-slate-300 bg-white focus:outline-none focus:border-slate-900"
            />
          </div>

          {/* Endpoint URL */}
          {provider === "custom" ? (
            <div>
              <label
                htmlFor="genai-base-url"
                className="block text-[12px] font-medium text-slate-700 mb-1"
              >
                OpenAI-Compatible Base URL
              </label>
              <input
                id="genai-base-url"
                type="url"
                required
                value={customBaseUrl}
                onChange={(e) => setCustomBaseUrl(e.target.value)}
                placeholder="https://api.example.com/v1"
                className="w-full px-3 py-2 text-[13px] font-mono rounded-md border border-slate-300 bg-white focus:outline-none focus:border-slate-900"
              />
            </div>
          ) : (
            <div className="text-[11.5px] font-mono text-slate-500 bg-slate-50 border border-slate-200 rounded px-3 py-1.5">
              Endpoint: {preset.baseUrl}/chat/completions
            </div>
          )}

          {/* API Key */}
          <div>
            <label
              htmlFor="genai-key"
              className="block text-[12px] font-medium text-slate-700 mb-1"
            >
              API Key
            </label>
            <div className="relative">
              <input
                id="genai-key"
                type={showKey ? "text" : "password"}
                required
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder={preset.keyHint}
                autoComplete="off"
                className="w-full pl-3 pr-10 py-2 text-[13px] font-mono rounded-md border border-slate-300 bg-white focus:outline-none focus:border-slate-900"
              />
              <button
                type="button"
                onClick={() => setShowKey((s) => !s)}
                className="absolute right-2.5 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-700 cursor-pointer"
                aria-label={showKey ? "Hide API key" : "Show API key"}
              >
                {showKey ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
              </button>
            </div>
          </div>

          {/* Privacy & Grounding Notice */}
          <div className="p-3 rounded-md bg-slate-50 border border-slate-200 flex items-start gap-2.5 text-[11.5px] text-slate-600 leading-relaxed">
            <Lock className="w-3.5 h-3.5 text-slate-500 shrink-0 mt-0.5" />
            <span>
              Your API key is stored in this browser tab&apos;s{" "}
              <code className="font-mono text-[11px]">sessionStorage</code> only and is
              never saved to the backend database. Only validated JSON model outputs are
              sent to the LLM under a fixed schema forbidding fabricated measurements.
            </span>
          </div>

          <div className="pt-1 flex items-center justify-between gap-2">
            {config.apiKey ? (
              <button
                type="button"
                onClick={() => {
                  onClear();
                  onClose();
                }}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-md border border-red-200 text-red-700 text-[12.5px] font-medium hover:bg-red-50 cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Clear Key
              </button>
            ) : (
              <span />
            )}

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onClose}
                className="px-3.5 py-2 rounded-md border border-slate-200 text-[12.5px] font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="px-4 py-2 rounded-md bg-slate-900 text-white text-[12.5px] font-medium hover:bg-slate-800 cursor-pointer"
              >
                Save for Session
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
