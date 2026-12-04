import { useEffect, useRef, useState } from "react";
import { Database, Upload, RefreshCw, RotateCcw, X } from "lucide-react";
import { useAnalysis } from "../context/AnalysisContext";
import { useLocale, useT } from "../i18n";

export default function DatasetScopeControl() {
  const {
    fields,
    datasetMode,
    datasetLabel,
    importGeoJsonFields,
    syncCropStressDataset,
    resetToFallbackDataset,
  } = useAnalysis();
  const t = useT();
  const { fmt } = useLocale();

  const [open, setOpen] = useState(false);
  const [urlInput, setUrlInput] = useState("http://127.0.0.1:8000");
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onMouseDown = (ev: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(ev.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onMouseDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onMouseDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  const modeLabel = t(`dataset.mode.${datasetMode}`);

  async function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrMsg(null);
    setStatusMsg(null);
    try {
      const text = await file.text();
      const json = JSON.parse(text);
      const count = importGeoJsonFields(file.name, json);
      setStatusMsg(t("dataset.fieldsCount", { fields: fmt.integer(count) }));
      setOpen(false);
    } catch (err) {
      setErrMsg(
        t("dataset.errorInvalid", {
          err: err instanceof Error ? err.message : String(err),
        })
      );
    } finally {
      e.target.value = "";
    }
  }

  async function handleSync() {
    setErrMsg(null);
    setStatusMsg(null);
    setBusy(true);
    try {
      const res = await syncCropStressDataset(urlInput);
      setStatusMsg(
        `${t("dataset.fieldsCount", { fields: fmt.integer(res.fieldsCount) })} · ${fmt.integer(res.scenesCount)} scenes`
      );
      setOpen(false);
    } catch (err) {
      setErrMsg(
        t("dataset.errorInvalid", {
          err: err instanceof Error ? err.message : String(err),
        })
      );
    } finally {
      setBusy(false);
    }
  }

  function handleReset() {
    setErrMsg(null);
    setStatusMsg(null);
    resetToFallbackDataset();
    setOpen(false);
  }

  return (
    <div ref={containerRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen(v => !v)}
        aria-expanded={open}
        title={datasetLabel}
        className="h-7 px-2 border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 text-[11px] flex items-center gap-1.5 text-slate-700 dark:text-slate-200 whitespace-nowrap"
      >
        <Database size={12} className="text-teal-700 dark:text-teal-400 shrink-0" />
        <span>
          {t("dataset.scopeButton", {
            fields: fmt.integer(fields.length),
            mode: modeLabel,
          })}
        </span>
      </button>

      {open && (
        <div
          role="dialog"
          aria-label={t("dataset.title")}
          className="absolute end-0 top-9 z-[1200] w-80 sm:w-96 border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 shadow-lg p-3.5 text-[12px] space-y-3"
        >
          <div className="flex items-start justify-between gap-2 border-b border-slate-200 dark:border-slate-800 pb-2">
            <div>
              <div className="font-semibold text-slate-900 dark:text-slate-100">{t("dataset.title")}</div>
              <div className="text-[11px] text-slate-500 leading-snug mt-0.5">{t("dataset.subtitle")}</div>
            </div>
            <button
              type="button"
              onClick={() => setOpen(false)}
              aria-label={t("app.dismissBanner")}
              className="text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 p-0.5"
            >
              <X size={14} />
            </button>
          </div>

          <div className="bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-800 px-2.5 py-2 text-[11px] space-y-0.5">
            <div className="flex justify-between gap-2">
              <span className="text-slate-500">{t("dataset.activeLabel")}</span>
              <span className="font-mono text-slate-800 dark:text-slate-200 truncate">{datasetLabel}</span>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-slate-500">{t("overview.stat.fields")}</span>
              <span className="font-semibold text-teal-700 dark:text-teal-400">
                {t("dataset.fieldsCount", { fields: fmt.integer(fields.length) })}
              </span>
            </div>
          </div>

          {/* Upload custom GeoJSON (e.g. Farms_subset.geojson with 32 fields) */}
          <div className="space-y-1.5">
            <input
              ref={fileRef}
              type="file"
              accept=".geojson,.json,application/geo+json,application/json"
              onChange={handleFileChange}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="w-full h-8 px-2.5 border border-teal-700 bg-teal-50 dark:bg-teal-950/40 text-teal-900 dark:text-teal-200 hover:bg-teal-100 dark:hover:bg-teal-900/50 flex items-center justify-center gap-1.5 text-[11px] font-medium"
            >
              <Upload size={13} />
              {t("dataset.uploadGeojson")}
            </button>
            <p className="text-[10px] text-slate-500 leading-snug">{t("dataset.uploadHint")}</p>
          </div>

          {/* Sync from live cropstress_agent */}
          <div className="space-y-1.5 pt-2 border-t border-slate-200 dark:border-slate-800">
            <div className="text-[11px] font-medium text-slate-700 dark:text-slate-300">
              {t("dataset.syncAgent")}
            </div>
            <div className="flex gap-1.5" dir="ltr">
              <input
                type="url"
                value={urlInput}
                onChange={e => setUrlInput(e.target.value)}
                placeholder="http://127.0.0.1:8000"
                className="flex-1 h-8 px-2 border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 text-[11px] font-mono outline-none focus:border-teal-600"
              />
              <button
                type="button"
                onClick={handleSync}
                disabled={busy}
                className="h-8 px-2.5 bg-teal-700 text-white text-[11px] font-medium flex items-center gap-1 disabled:opacity-50"
              >
                <RefreshCw size={12} className={busy ? "animate-spin" : ""} />
                {busy ? t("dataset.syncing") : t("dataset.syncBtn")}
              </button>
            </div>
          </div>

          {errMsg && (
            <div className="text-[11px] text-rose-700 dark:text-rose-400 bg-rose-50 dark:bg-rose-950/40 border border-rose-200 dark:border-rose-900 px-2 py-1.5">
              {errMsg}
            </div>
          )}
          {statusMsg && !errMsg && (
            <div className="text-[11px] text-teal-800 dark:text-teal-300 bg-teal-50 dark:bg-teal-950/40 border border-teal-200 dark:border-teal-900 px-2 py-1.5">
              {statusMsg}
            </div>
          )}

          {datasetMode !== "legacy_fallback" && (
            <button
              type="button"
              onClick={handleReset}
              className="w-full h-7 border border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 text-[11px] flex items-center justify-center gap-1.5"
            >
              <RotateCcw size={11} />
              {t("dataset.resetLegacy")}
            </button>
          )}
        </div>
      )}
    </div>
  );
}
