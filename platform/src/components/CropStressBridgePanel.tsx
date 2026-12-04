// CropStressBridgePanel — optional live connection to a local cropstress_agent
// FastAPI server (`http://127.0.0.1:8000`).
//
// Displays:
//   - Whole-timeseries Persistent Farm Rankings (`/api/benchmark/persistent-farms`)
//   - Disjoint Field-Split Calibration & Held-Out Blind Evaluation (`/api/benchmark/calibrate` & `/evaluate`)
//   - Pixel-level Expert Labels count & recent records (`/api/annotations?entity_type=pixel`)
//
// When disconnected or unconfigured, displays explicit offline/absent state
// with zero fabricated metrics.
import { useState } from "react";
import { useAnalysis } from "../context/AnalysisContext";
import { useLocale, useT } from "../i18n";
import {
  normalizePixelAnomalies,
  rankPersistentFarms,
  validateCropStressBaseUrl,
  type BenchmarkEvalRow,
  type LiveFieldTimelinePoint,
  type PersistentFarmSummary,
  type PixelAnomalyPoint,
} from "../utils/deskBenchmark";
import type { QaMode } from "./DeskMap";

export interface CropStressBridgeState {
  connectedUrl: string | null;
  configured: boolean;
  scenes: Array<{ date: string; sensor?: string }>;
  farms: PersistentFarmSummary[];
  fieldTimeline: LiveFieldTimelinePoint[];
  pixelPoints: PixelAnomalyPoint[];
}

export function CropStressBridgePanel({
  activeFieldId,
  qaMode,
  onQaModeChange,
  onBridgeUpdate,
  onPickField,
}: {
  activeFieldId: string;
  qaMode: QaMode;
  onQaModeChange: (m: QaMode) => void;
  onBridgeUpdate: (state: CropStressBridgeState) => void;
  onPickField?: (fieldId: string) => void;
}) {
  const { syncCropStressDataset } = useAnalysis();
  const t = useT();
  const { fmt } = useLocale();

  const [urlInput, setUrlInput] = useState("http://127.0.0.1:8000");
  const [connectedUrl, setConnectedUrl] = useState<string | null>(null);
  const [status, setStatus] = useState<"offline" | "connecting" | "connected" | "unconfigured">("offline");
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [cropType, setCropType] = useState<"sugarcane" | "wheat" | "rice">("sugarcane");
  const [tab, setTab] = useState<"farms" | "eval" | "labels">("farms");
  const [blindOnly, setBlindOnly] = useState(true);

  const [farms, setFarms] = useState<PersistentFarmSummary[]>([]);
  const [evalRes, setEvalRes] = useState<{
    status?: string;
    cal_fields?: string[];
    eval_fields?: string[];
    per_method?: Record<string, BenchmarkEvalRow>;
  } | null>(null);
  const [pixelLabels, setPixelLabels] = useState<
    Array<{ id: string; field_id?: string | null; pixel_row?: number | null; pixel_col?: number | null; label: string; blind_review?: boolean; date_start?: string | null }>
  >([]);

  async function syncFromServer(baseUrl: string, crop: string, qa: QaMode, fid: string) {
    const [scenesRes, farmsRes, labelsRes, pxRes, fieldRes] = await Promise.all([
      fetch(`${baseUrl}/api/scenes`).then(r => (r.ok ? r.json() : Promise.reject(new Error(`scenes ${r.status}`)))),
      fetch(`${baseUrl}/api/benchmark/persistent-farms?qa_mode=${encodeURIComponent(qa)}&crop_type=${encodeURIComponent(crop)}`)
        .then(r => (r.ok ? r.json() : { configured: false, farms: [] }))
        .catch(() => ({ configured: false, farms: [] })),
      fetch(`${baseUrl}/api/annotations?entity_type=pixel&limit=100`)
        .then(r => (r.ok ? r.json() : { annotations: [] }))
        .catch(() => ({ annotations: [] })),
      fetch(`${baseUrl}/api/benchmark/pixel-anomalies?qa_mode=${encodeURIComponent(qa)}&crop_type=${encodeURIComponent(crop)}&limit=400`)
        .then(r => (r.ok ? r.json() : { records: [] }))
        .catch(() => ({ records: [] })),
      fid
        ? fetch(`${baseUrl}/api/fields/${encodeURIComponent(fid)}/persistent-anomalies?qa_mode=${encodeURIComponent(qa)}&crop_type=${encodeURIComponent(crop)}`)
            .then(r => (r.ok ? r.json() : { timeline: [] }))
            .catch(() => ({ timeline: [] }))
        : Promise.resolve({ timeline: [] }),
    ]);

    const configured = scenesRes?.configured !== false;
    const ranked = rankPersistentFarms(farmsRes?.farms || []);
    const pts = normalizePixelAnomalies(pxRes?.records || []);
    const timeline = Array.isArray(fieldRes?.timeline) ? (fieldRes.timeline as LiveFieldTimelinePoint[]) : [];

    setFarms(ranked);
    setPixelLabels(Array.isArray(labelsRes?.annotations) ? labelsRes.annotations : []);
    setStatus(configured ? "connected" : "unconfigured");

    onBridgeUpdate({
      connectedUrl: baseUrl,
      configured,
      scenes: Array.isArray(scenesRes?.scenes) ? scenesRes.scenes : [],
      farms: ranked,
      fieldTimeline: timeline,
      pixelPoints: pts,
    });
    return configured;
  }

  async function handleConnect() {
    const v = validateCropStressBaseUrl(urlInput);
    if (!v.ok) {
      setErrMsg(t("desk.bridge.invalidUrl"));
      return;
    }
    setErrMsg(null);
    setStatus("connecting");
    try {
      const configured = await syncFromServer(v.url, cropType, qaMode, activeFieldId);
      setConnectedUrl(v.url);
      if (configured) {
        void syncCropStressDataset(v.url, { cropType, qaMode }).catch(() => {});
      }
    } catch (e) {
      setConnectedUrl(null);
      setStatus("offline");
      setErrMsg(e instanceof Error ? e.message : String(e));
      onBridgeUpdate({
        connectedUrl: null,
        configured: false,
        scenes: [],
        farms: [],
        fieldTimeline: [],
        pixelPoints: [],
      });
    }
  }

  function handleDisconnect() {
    setConnectedUrl(null);
    setStatus("offline");
    setErrMsg(null);
    setFarms([]);
    setEvalRes(null);
    setPixelLabels([]);
    onBridgeUpdate({
      connectedUrl: null,
      configured: false,
      scenes: [],
      farms: [],
      fieldTimeline: [],
      pixelPoints: [],
    });
  }

  async function handleCalibrate() {
    if (!connectedUrl) return;
    setErrMsg(null);
    try {
      await fetch(`${connectedUrl}/api/benchmark/calibrate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ qa_mode: qaMode, crop_type: cropType, cal_fraction: 0.4 }),
      });
      await handleEvaluate();
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : String(e));
    }
  }

  async function handleEvaluate() {
    if (!connectedUrl) return;
    setErrMsg(null);
    try {
      const res = await fetch(
        `${connectedUrl}/api/benchmark/evaluate?qa_mode=${encodeURIComponent(qaMode)}&crop_type=${encodeURIComponent(cropType)}&blind_only=${blindOnly}`,
      ).then(r => r.json());
      setEvalRes(res);
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : String(e));
    }
  }

  const badgeText =
    status === "connected"
      ? t("desk.bridge.connected")
      : status === "unconfigured"
        ? t("desk.bridge.unconfigured")
        : status === "connecting"
          ? t("desk.bridge.connecting")
          : t("desk.bridge.offline");

  return (
    <section
      className="flex flex-col gap-3 rounded-2xl border border-[var(--desk-line)] bg-[var(--desk-card)] p-4"
      data-cropstress-bridge
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="desk-serif text-lg text-[var(--desk-ink)]">{t("desk.bridge.title")}</h2>
          <p className="text-xs text-[var(--desk-muted)]">{t("desk.bridge.subtitle")}</p>
        </div>
        <span className="border border-[var(--desk-line)] bg-[var(--desk-paper)] px-2.5 py-1 text-xs font-medium text-[var(--desk-ink)]">
          {badgeText}
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <input
          type="url"
          dir="ltr"
          value={urlInput}
          onChange={e => setUrlInput(e.target.value)}
          placeholder={t("desk.bridge.urlPlaceholder")}
          aria-label={t("desk.bridge.urlPlaceholder")}
          className="min-w-60 flex-1 border border-[var(--desk-line)] bg-[var(--desk-paper)] px-3 py-1.5 text-xs font-mono text-[var(--desk-ink)]"
        />
        <label className="flex items-center gap-1.5 text-xs text-[var(--desk-muted)]">
          {t("desk.bridge.cropLabel")}
          <select
            value={cropType}
            onChange={e => {
              const next = e.target.value as "sugarcane" | "wheat" | "rice";
              setCropType(next);
              if (connectedUrl) void syncFromServer(connectedUrl, next, qaMode, activeFieldId);
            }}
            className="border border-[var(--desk-line)] bg-[var(--desk-paper)] px-2 py-1.5 text-xs text-[var(--desk-ink)]"
          >
            <option value="sugarcane">Sugarcane</option>
            <option value="wheat">Wheat</option>
            <option value="rice">Rice</option>
          </select>
        </label>
        <select
          value={qaMode}
          onChange={e => {
            const next = e.target.value as QaMode;
            onQaModeChange(next);
            if (connectedUrl) void syncFromServer(connectedUrl, cropType, next, activeFieldId);
          }}
          aria-label={t("desk.map.qaModeLabel")}
          className="border border-[var(--desk-line)] bg-[var(--desk-paper)] px-2 py-1.5 text-xs text-[var(--desk-ink)]"
        >
          <option value="flags_only">{t("desk.map.qa.flags_only")}</option>
          <option value="strict_cloud">{t("desk.map.qa.strict_cloud")}</option>
          <option value="spatial_outlier_cloud">{t("desk.map.qa.spatial_outlier_cloud")}</option>
        </select>
        {!connectedUrl ? (
          <button
            type="button"
            onClick={handleConnect}
            className="min-h-9 bg-[var(--desk-cane)] px-3.5 text-xs font-medium text-[var(--desk-card)]"
          >
            {t("desk.bridge.connect")}
          </button>
        ) : (
          <button
            type="button"
            onClick={handleDisconnect}
            className="min-h-9 border border-[var(--desk-line)] bg-[var(--desk-paper)] px-3.5 text-xs font-medium text-[var(--desk-ink)]"
          >
            {t("desk.bridge.disconnect")}
          </button>
        )}
      </div>

      {errMsg && <p className="text-xs text-[var(--desk-slip)]">{errMsg}</p>}

      {connectedUrl && (
        <div className="space-y-3 border-t border-[var(--desk-line)] pt-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex gap-2">
              {(
                [
                  ["farms", t("desk.bridge.tabFarms")],
                  ["eval", t("desk.bridge.tabEval")],
                  ["labels", t("desk.bridge.tabLabels")],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setTab(id)}
                  aria-pressed={tab === id}
                  className={
                    tab === id
                      ? "bg-[var(--desk-ink)] px-3 py-1.5 text-xs text-[var(--desk-paper)]"
                      : "border border-[var(--desk-line)] bg-[var(--desk-paper)] px-3 py-1.5 text-xs text-[var(--desk-ink)]"
                  }
                >
                  {label}
                </button>
              ))}
            </div>
            <a
              href={`${connectedUrl}/api/export/pixel-anomalies?qa_mode=${encodeURIComponent(qaMode)}&crop_type=${encodeURIComponent(cropType)}`}
              target="_blank"
              rel="noreferrer"
              className="border border-[var(--desk-line)] bg-[var(--desk-paper)] px-3 py-1.5 text-xs text-[var(--desk-ink)] hover:underline"
            >
              {t("desk.bridge.exportPixelCsv")}
            </a>
          </div>

          {tab === "farms" && (
            farms.length === 0 ? (
              <p className="text-xs text-[var(--desk-muted)]">{t("desk.bridge.noFarms")}</p>
            ) : (
              <div className="max-h-56 overflow-auto">
                <table className="w-full text-xs">
                  <thead className="border-b border-[var(--desk-line)] text-[var(--desk-muted)]">
                    <tr>
                      <th className="py-1.5 text-start font-medium">{t("comparison.fieldLevel.field")}</th>
                      <th className="py-1.5 text-end font-medium">{t("desk.bridge.persistentRate")}</th>
                      <th className="py-1.5 text-end font-medium">{t("desk.bridge.maxStreak")}</th>
                      <th className="py-1.5 text-end font-medium">{t("desk.bridge.hotspots")}</th>
                      <th className="py-1.5 text-end font-medium">{t("desk.bridge.dominantMethod")}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {farms.map(f => (
                      <tr key={f.field_id} className="border-b border-[var(--desk-line)]/50">
                        <td className="py-1.5 font-mono">
                          <button
                            type="button"
                            onClick={() => onPickField?.(f.field_id)}
                            className="text-[var(--desk-cane)] hover:underline"
                          >
                            {f.field_id}
                          </button>
                        </td>
                        <td className="py-1.5 text-end font-mono">{fmt.number(f.persistent_anomaly_rate * 100, 1)}%</td>
                        <td className="py-1.5 text-end font-mono">{fmt.integer(f.max_consecutive_flagged)}</td>
                        <td className="py-1.5 text-end font-mono">{fmt.integer(f.persistent_hotspot_pixel_count)}</td>
                        <td className="py-1.5 text-end font-mono">{f.dominant_method ?? "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )
          )}

          {tab === "eval" && (
            <div className="space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={handleCalibrate}
                  className="border border-[var(--desk-line)] bg-[var(--desk-paper)] px-3 py-1 text-xs font-medium text-[var(--desk-ink)]"
                >
                  {t("desk.bridge.calibrate")}
                </button>
                <button
                  type="button"
                  onClick={handleEvaluate}
                  className="bg-[var(--desk-cane)] px-3 py-1 text-xs font-medium text-[var(--desk-card)]"
                >
                  {t("desk.bridge.evaluate")}
                </button>
                <label className="flex items-center gap-1 text-xs text-[var(--desk-muted)]">
                  <input type="checkbox" checked={blindOnly} onChange={e => setBlindOnly(e.target.checked)} />
                  {t("desk.bridge.blindOnly")}
                </label>
              </div>
              {!evalRes ? (
                <p className="text-xs text-[var(--desk-muted)]">{t("desk.bridge.noEvalYet")}</p>
              ) : (
                <div className="space-y-2">
                  <div className="flex flex-wrap gap-3 text-[11px] font-mono text-[var(--desk-muted)]">
                    <span>{t("desk.bridge.calFields")}: {(evalRes.cal_fields || []).join(", ") || "—"}</span>
                    <span>{t("desk.bridge.evalFields")}: {(evalRes.eval_fields || []).join(", ") || "—"}</span>
                  </div>
                  {evalRes.per_method && (
                    <div className="overflow-auto">
                      <table className="w-full text-xs font-mono">
                        <thead className="border-b border-[var(--desk-line)] text-[var(--desk-muted)]">
                          <tr>
                            <th className="py-1.5 text-start font-medium">Method</th>
                            <th className="py-1.5 text-end font-medium">{t("desk.bridge.aucPr")}</th>
                            <th className="py-1.5 text-end font-medium">{t("desk.bridge.ci95")}</th>
                            <th className="py-1.5 text-end font-medium">{t("desk.bridge.rocAuc")}</th>
                            <th className="py-1.5 text-end font-medium">{t("desk.bridge.f1")}</th>
                            <th className="py-1.5 text-end font-medium">{t("desk.bridge.nSamples")}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {Object.entries(evalRes.per_method).map(([m, row]) => (
                            <tr key={m} className="border-b border-[var(--desk-line)]/50">
                              <td className="py-1.5">{m}</td>
                              <td className="py-1.5 text-end">{row.auc_pr != null ? fmt.number(row.auc_pr, 3) : "absent"}</td>
                              <td className="py-1.5 text-end">
                                {row.auc_pr_ci95 && row.auc_pr_ci95[0] != null && row.auc_pr_ci95[1] != null
                                  ? `[${fmt.number(row.auc_pr_ci95[0], 3)}, ${fmt.number(row.auc_pr_ci95[1], 3)}]`
                                  : "—"}
                              </td>
                              <td className="py-1.5 text-end">{row.roc_auc != null ? fmt.number(row.roc_auc, 3) : "—"}</td>
                              <td className="py-1.5 text-end">{row.f1_at_threshold != null ? fmt.number(row.f1_at_threshold, 3) : "—"}</td>
                              <td className="py-1.5 text-end">{row.n_eval_samples ?? 0}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {tab === "labels" && (
            <div className="space-y-1.5 text-xs">
              <div className="font-medium text-[var(--desk-ink)]">
                {t("desk.bridge.pixelLabelsCount", { n: fmt.integer(pixelLabels.length) })}
              </div>
              {pixelLabels.length === 0 ? (
                <p className="text-[var(--desk-muted)]">{t("desk.bridge.noPixelLabels")}</p>
              ) : (
                <div className="max-h-40 overflow-auto font-mono text-[11px]">
                  {pixelLabels.slice(0, 30).map(a => (
                    <div key={a.id} className="flex justify-between border-b border-[var(--desk-line)]/40 py-1">
                      <span>{a.id} · {a.field_id ?? "—"} ({a.pixel_row ?? "—"}/{a.pixel_col ?? "—"})</span>
                      <span>{a.label}{a.blind_review ? " · blind" : ""}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
