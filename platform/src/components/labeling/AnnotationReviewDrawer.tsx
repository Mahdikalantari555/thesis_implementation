// AnnotationReviewDrawer — Table of annotated ground-truth records, criteria inspector, export & backend sync
import { useState, useMemo } from "react";
import {
  type AnnotationRecord,
  PRIMARY_LABELS,
} from "../../utils/labelingTypes";
import {
  exportAnnotationsToCsv,
  exportAnnotationsToGeoJson,
  downloadFile,
} from "../../utils/labelingStorage";
import { useT } from "../../i18n";
import {
  Trash2,
  Filter,
  ShieldCheck,
  ShieldAlert,
  Eye,
  FileSpreadsheet,
  Globe,
  RefreshCw,
  X,
} from "lucide-react";

interface AnnotationReviewDrawerProps {
  open: boolean;
  onClose: () => void;
  annotations: AnnotationRecord[];
  onDeleteAnnotation: (id: string) => void;
  onClearAll: () => void;
  cropStressUrl?: string | null;
  onRefreshBackend?: () => void;
}

export default function AnnotationReviewDrawer({
  open,
  onClose,
  annotations,
  onDeleteAnnotation,
  onClearAll,
  cropStressUrl = null,
  onRefreshBackend,
}: AnnotationReviewDrawerProps) {
  const t = useT();
  const [filterLabel, setFilterLabel] = useState<string>("all");
  const [filterField, setFilterField] = useState<string>("all");
  const [inspectRecord, setInspectRecord] = useState<AnnotationRecord | null>(null);
  const [syncStatus, setSyncStatus] = useState<string | null>(null);
  const [syncing, setSyncing] = useState(false);

  // Unique fields for filter
  const uniqueFields = useMemo(() => {
    return Array.from(new Set(annotations.map(a => a.field_id))).sort();
  }, [annotations]);

  // Filtered rows
  const filteredRows = useMemo(() => {
    return annotations.filter(a => {
      if (filterLabel !== "all" && a.label !== filterLabel) return false;
      if (filterField !== "all" && a.field_id !== filterField) return false;
      return true;
    });
  }, [annotations, filterLabel, filterField]);

  // Class distribution counts
  const countsByClass = useMemo(() => {
    const map: Record<string, number> = {};
    for (const item of PRIMARY_LABELS) map[item.id] = 0;
    for (const a of annotations) {
      map[a.label] = (map[a.label] || 0) + 1;
    }
    return map;
  }, [annotations]);

  const blindCount = useMemo(
    () => annotations.filter(a => a.blind_review).length,
    [annotations]
  );

  // CSV Export
  const handleExportCsv = () => {
    const csv = exportAnnotationsToCsv(annotations);
    const dateStr = new Date().toISOString().slice(0, 10);
    downloadFile(csv, `cropstress_annotations_${dateStr}.csv`, "text/csv");
  };

  // GeoJSON Export
  const handleExportGeoJson = () => {
    const gj = exportAnnotationsToGeoJson(annotations);
    const dateStr = new Date().toISOString().slice(0, 10);
    downloadFile(
      JSON.stringify(gj, null, 2),
      `cropstress_annotations_${dateStr}.geojson`,
      "application/geo+json"
    );
  };

  // Sync with CropStress Agent Backend if reachable
  const handleSyncBackend = async () => {
    if (!cropStressUrl) {
      setSyncStatus(t("labeling.review.noBackendUrl"));
      return;
    }
    setSyncing(true);
    setSyncStatus(null);
    try {
      const payload = {
        pixels: annotations.slice(0, 200).map(a => ({
          pixel_row: a.pixel_row,
          pixel_col: a.pixel_col,
          lon: a.lon,
          lat: a.lat,
          field_id: a.field_id,
        })),
        label: annotations[0]?.label || "normal",
        annotator: annotations[0]?.annotator || "expert",
        date_start: annotations[0]?.date_start,
        blind_review: annotations[0]?.blind_review ?? true,
      };

      const res = await fetch(`${cropStressUrl}/api/annotations/batch`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }

      const data = await res.json();
      setSyncStatus(t("labeling.review.syncSuccess", { count: data.count || annotations.length }));
      if (onRefreshBackend) onRefreshBackend();
    } catch (err) {
      setSyncStatus(`Sync error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSyncing(false);
    }
  };

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-label={t("labeling.review.modalTitle")}
      className="fixed inset-0 z-[1300] bg-slate-900/50 backdrop-blur-sm flex items-center justify-center p-3 sm:p-6"
    >
      <div className="bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 rounded-xl shadow-2xl w-full max-w-5xl max-h-[90vh] flex flex-col overflow-hidden text-[12px]">
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-3 border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/60">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-slate-900 dark:text-slate-100 text-[13px]">
              {t("labeling.review.modalTitle")}
            </span>
            <span className="px-2 py-0.5 rounded-full bg-teal-100 dark:bg-teal-900/50 text-teal-800 dark:text-teal-300 font-mono font-medium text-[11px]">
              {annotations.length} {t("labeling.review.annotationsCount")}
            </span>
            <span className="text-slate-400 text-[11px]">
              ({blindCount} {t("labeling.review.blindCount")})
            </span>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 p-1 rounded"
          >
            <X size={16} />
          </button>
        </div>

        {/* Toolbar: Stats, Filters, Exports */}
        <div className="p-3 border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-2">
          {/* Class Breakdown Chips */}
          <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
            {PRIMARY_LABELS.map(lbl => {
              const count = countsByClass[lbl.id] || 0;
              return (
                <div
                  key={lbl.id}
                  className={`flex items-center gap-1 px-2 py-0.5 rounded-full border text-[10px] ${lbl.badgeBg} ${lbl.badgeBorder} ${lbl.badgeText}`}
                >
                  <span className="w-1.5 h-1.5 rounded-full" style={{ backgroundColor: lbl.color }} />
                  <span>{t(lbl.nameKey)}:</span>
                  <span className="font-mono font-bold">{count}</span>
                </div>
              );
            })}
          </div>

          {/* Action Row */}
          <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px]">
            {/* Filters */}
            <div className="flex items-center gap-2">
              <Filter size={13} className="text-slate-400" />
              <select
                value={filterLabel}
                onChange={e => setFilterLabel(e.target.value)}
                className="px-2 py-1 text-[11px] rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800"
              >
                <option value="all">{t("labeling.review.allLabels")}</option>
                {PRIMARY_LABELS.map(l => (
                  <option key={l.id} value={l.id}>{t(l.nameKey)}</option>
                ))}
              </select>

              {uniqueFields.length > 0 && (
                <select
                  value={filterField}
                  onChange={e => setFilterField(e.target.value)}
                  className="px-2 py-1 text-[11px] rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800"
                >
                  <option value="all">{t("labeling.review.allFields")}</option>
                  {uniqueFields.map(f => (
                    <option key={f} value={f}>{f}</option>
                  ))}
                </select>
              )}
            </div>

            {/* Exports & Sync */}
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={handleExportCsv}
                disabled={!annotations.length}
                className="px-2.5 py-1 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 hover:bg-slate-50 text-[11px] flex items-center gap-1 text-slate-700 dark:text-slate-300 disabled:opacity-40"
              >
                <FileSpreadsheet size={12} className="text-teal-600" />
                <span>{t("labeling.review.exportCsv")}</span>
              </button>

              <button
                type="button"
                onClick={handleExportGeoJson}
                disabled={!annotations.length}
                className="px-2.5 py-1 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 hover:bg-slate-50 text-[11px] flex items-center gap-1 text-slate-700 dark:text-slate-300 disabled:opacity-40"
              >
                <Globe size={12} className="text-teal-600" />
                <span>{t("labeling.review.exportGeoJson")}</span>
              </button>

              {cropStressUrl && (
                <button
                  type="button"
                  onClick={handleSyncBackend}
                  disabled={syncing || !annotations.length}
                  className="px-2.5 py-1 rounded border border-teal-600 bg-teal-50 dark:bg-teal-950/40 text-teal-800 dark:text-teal-200 text-[11px] flex items-center gap-1 font-medium disabled:opacity-40"
                >
                  <RefreshCw size={12} className={syncing ? "animate-spin" : ""} />
                  <span>{t("labeling.review.syncBackend")}</span>
                </button>
              )}

              {annotations.length > 0 && (
                <button
                  type="button"
                  onClick={onClearAll}
                  className="px-2 py-1 rounded text-rose-600 hover:bg-rose-50 dark:hover:bg-rose-950/40 text-[11px] flex items-center gap-1"
                >
                  <Trash2 size={12} />
                  <span>{t("labeling.review.clearLocal")}</span>
                </button>
              )}
            </div>
          </div>

          {syncStatus && (
            <div className="text-[11px] text-teal-800 dark:text-teal-300 bg-teal-50 dark:bg-teal-950/40 px-2 py-1 rounded border border-teal-200 dark:border-teal-800">
              {syncStatus}
            </div>
          )}
        </div>

        {/* Table Area */}
        <div className="flex-1 overflow-auto p-3">
          {filteredRows.length > 0 ? (
            <table className="w-full text-start text-[11px] border-collapse">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 font-medium bg-slate-50 dark:bg-slate-800/40">
                  <th className="p-2 text-start">{t("labeling.review.thLabel")}</th>
                  <th className="p-2 text-start">{t("labeling.review.thField")}</th>
                  <th className="p-2 text-start">{t("labeling.review.thDate")}</th>
                  <th className="p-2 text-start">{t("labeling.review.thEntity")}</th>
                  <th className="p-2 text-start">{t("labeling.review.thCoords")}</th>
                  <th className="p-2 text-start">{t("labeling.review.thEvidence")}</th>
                  <th className="p-2 text-start">{t("labeling.review.thBlind")}</th>
                  <th className="p-2 text-end">{t("labeling.review.thActions")}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {filteredRows.map(row => {
                  const meta = PRIMARY_LABELS.find(l => l.id === row.label) || PRIMARY_LABELS[0];
                  return (
                    <tr
                      key={row.id}
                      className="hover:bg-slate-50 dark:hover:bg-slate-800/40 transition-colors"
                    >
                      {/* Label badge */}
                      <td className="p-2">
                        <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full border text-[10px] font-medium ${meta.badgeBg} ${meta.badgeBorder} ${meta.badgeText}`}>
                          <span className="w-1.5 h-1.5 rounded-full" style={{ backgroundColor: meta.color }} />
                          <span>{t(meta.nameKey)}</span>
                        </span>
                      </td>

                      {/* Field */}
                      <td className="p-2 font-mono font-semibold text-slate-800 dark:text-slate-200">
                        {row.field_id}
                      </td>

                      {/* Date */}
                      <td className="p-2 font-mono text-slate-600 dark:text-slate-400">
                        {row.date_start}
                      </td>

                      {/* Entity */}
                      <td className="p-2">
                        <span className="capitalize font-mono text-[10px] text-slate-500">
                          {row.entity_type} {row.patch_size > 1 ? `(${row.patch_size}px)` : ""}
                        </span>
                      </td>

                      {/* Coordinates */}
                      <td className="p-2 font-mono text-[10px] text-slate-500">
                        {row.lon}, {row.lat}
                      </td>

                      {/* Evidence Tags */}
                      <td className="p-2">
                        <div className="flex flex-wrap gap-0.5 max-w-xs">
                          {row.evidence_tags.slice(0, 3).map(tg => (
                            <span key={tg} className="px-1.5 py-0.2 rounded bg-slate-100 dark:bg-slate-800 text-[9px] text-slate-600 dark:text-slate-400">
                              {tg}
                            </span>
                          ))}
                          {row.evidence_tags.length > 3 && (
                            <span className="text-[9px] text-slate-400 font-mono">
                              +{row.evidence_tags.length - 3}
                            </span>
                          )}
                        </div>
                      </td>

                      {/* Blind */}
                      <td className="p-2">
                        {row.blind_review ? (
                          <span className="inline-flex items-center gap-0.5 text-teal-700 dark:text-teal-400 text-[10px] font-medium">
                            <ShieldCheck size={12} />
                            <span>Blind</span>
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-0.5 text-amber-600 dark:text-amber-400 text-[10px] font-medium">
                            <ShieldAlert size={12} />
                            <span>Unblind</span>
                          </span>
                        )}
                      </td>

                      {/* Actions */}
                      <td className="p-2 text-end">
                        <div className="inline-flex items-center gap-1">
                          <button
                            type="button"
                            onClick={() => setInspectRecord(row)}
                            title="Inspect Criteria Snapshot"
                            className="p-1 text-teal-700 dark:text-teal-400 hover:bg-teal-50 dark:hover:bg-teal-950/40 rounded"
                          >
                            <Eye size={13} />
                          </button>
                          <button
                            type="button"
                            onClick={() => onDeleteAnnotation(row.id)}
                            title="Delete"
                            className="p-1 text-rose-600 hover:bg-rose-50 dark:hover:bg-rose-950/40 rounded"
                          >
                            <Trash2 size={13} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          ) : (
            <div className="flex flex-col items-center justify-center py-12 text-slate-400 space-y-1">
              <span>{t("labeling.review.emptyNotice")}</span>
            </div>
          )}
        </div>

        {/* Criteria Snapshot Inspector Modal */}
        {inspectRecord && (
          <div className="p-4 border-t border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/80 text-[11px] space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-800 dark:text-slate-200">
                {t("labeling.review.criteriaSnapshotHeading")}: {inspectRecord.id}
              </span>
              <button
                type="button"
                onClick={() => setInspectRecord(null)}
                className="text-slate-400 hover:text-slate-600"
              >
                <X size={14} />
              </button>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[10px] font-mono">
              <div className="p-2 bg-white dark:bg-slate-900 rounded border">
                <span className="text-slate-400 block font-sans">Rule:</span>
                <span className="font-bold text-slate-800 dark:text-slate-200">{inspectRecord.criteria_rule.rule_id} (v{inspectRecord.criteria_rule.rule_version})</span>
              </div>
              <div className="p-2 bg-white dark:bg-slate-900 rounded border">
                <span className="text-slate-400 block font-sans">Phenology:</span>
                <span className="font-bold text-slate-800 dark:text-slate-200">DSH {inspectRecord.phenological_stage.dsh ?? "—"} · τ {inspectRecord.phenological_stage.tau?.toFixed(2) ?? "—"}</span>
              </div>
              <div className="p-2 bg-white dark:bg-slate-900 rounded border">
                <span className="text-slate-400 block font-sans">Baseline Delta:</span>
                <span className="font-bold text-rose-600">{inspectRecord.temporal_statistics.delta?.toFixed(3) ?? "—"}</span>
              </div>
              <div className="p-2 bg-white dark:bg-slate-900 rounded border">
                <span className="text-slate-400 block font-sans">Confidence:</span>
                <span className="font-bold text-teal-700">{(inspectRecord.confidence * 100).toFixed(0)}%</span>
              </div>
            </div>

            <div className="p-2 bg-white dark:bg-slate-900 rounded border text-[10px] space-y-1">
              <div className="font-semibold text-slate-700 dark:text-slate-300">Recorded Indicator Values:</div>
              <div className="grid grid-cols-3 sm:grid-cols-6 gap-1 font-mono text-slate-600 dark:text-slate-400">
                {Object.entries(inspectRecord.indicator_values).map(([k, v]) => (
                  <div key={k}>
                    {k}: <span className="font-bold text-slate-900 dark:text-slate-100">{v != null ? v.toFixed(3) : "absent"}</span>
                  </div>
                ))}
              </div>
            </div>

            {inspectRecord.notes && (
              <div className="text-[11px] text-slate-600 dark:text-slate-300 italic">
                "{inspectRecord.notes}" — {inspectRecord.annotator}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
