// LabelingStudio — Dedicated independent evidence-based labeling workspace
import { useState, useMemo, useEffect } from "react";
import { useAnalysis } from "../context/AnalysisContext";
import { useT } from "../i18n";
import LabelingMap from "../components/labeling/LabelingMap";
import TemporalEvidenceInspector, { type TemporalPoint } from "../components/labeling/TemporalEvidenceInspector";
import TaxonomyEvidenceForm from "../components/labeling/TaxonomyEvidenceForm";
import CriteriaRuleConfig from "../components/labeling/CriteriaRuleConfig";
import AnnotationReviewDrawer from "../components/labeling/AnnotationReviewDrawer";
import {
  type PrimaryLabel,
  type ObservedStatus,
  type AgronomicInterp,
  type CriteriaRule,
  type AnnotationRecord,
  CRITERIA_RULES,
  EVIDENCE_LAYERS,
} from "../utils/labelingTypes";
import {
  getAnnotationsLocal,
  saveAnnotationsBatchLocal,
  deleteAnnotationLocal,
  clearAnnotationsLocal,
  computePatchPixels,
} from "../utils/labelingStorage";
import {
  Tag,
  ShieldCheck,
  Calendar,
  ChevronLeft,
  ChevronRight,
  ListFilter,
  CheckCircle,
} from "lucide-react";

export default function LabelingStudio() {
  const t = useT();
  const {
    fields,
    selectedField,
    setSelectedField,
    fieldById,
    dates,
    lastIdx,
    getSeries,
    dark,
  } = useAnalysis();

  const activeField = useMemo(() => fieldById(selectedField), [fieldById, selectedField]);

  // Date selection state
  const [dateIdx, setDateIdx] = useState<number>(() => Math.max(0, lastIdx));
  const currentDate = useMemo(() => dates[dateIdx] || dates[dates.length - 1] || "2020-04-15", [dates, dateIdx]);

  // Spatial coordinates state
  const [lon, setLon] = useState<number>(() => (activeField.centroid ? activeField.centroid[0] : 48.2794));
  const [lat, setLat] = useState<number>(() => (activeField.centroid ? activeField.centroid[1] : 31.0217));
  const [pixelRow, setPixelRow] = useState<number | null>(10);
  const [pixelCol, setPixelCol] = useState<number | null>(10);

  // Keep centroid synced when field changes
  useEffect(() => {
    if (activeField.centroid) {
      setLon(Number(activeField.centroid[0].toFixed(6)));
      setLat(Number(activeField.centroid[1].toFixed(6)));
    }
  }, [activeField.id]);

  // Labeling mode & evidence layer state
  const [patchSize, setPatchSize] = useState<1 | 3 | 5>(1);
  const [activeLayer, setActiveLayer] = useState<string>("ndvi");

  // Taxonomy & Criteria state
  const [selectedLabel, setSelectedLabel] = useState<PrimaryLabel>("normal");
  const [selectedTags, setSelectedTags] = useState<string[]>([]);
  const [observedStatus, setObservedStatus] = useState<ObservedStatus | null>("normal_trajectory");
  const [agronomicInterp, setAgronomicInterp] = useState<AgronomicInterp | null>(null);
  const [confidence, setConfidence] = useState<number>(0.85);
  const [annotator, setAnnotator] = useState<string>("expert-evaluator");
  const [notes, setNotes] = useState<string>("");
  const [blindReview, setBlindReview] = useState<boolean>(true);

  // Active Rule & Custom Thresholds
  const [activeRule, setActiveRule] = useState<CriteriaRule>(CRITERIA_RULES[0]);
  const [customThresholds, setCustomThresholds] = useState<CriteriaRule["thresholds"]>(CRITERIA_RULES[0].thresholds);

  // Annotations database & review drawer
  const [annotations, setAnnotations] = useState<AnnotationRecord[]>([]);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  // Load annotations from localStorage on mount
  useEffect(() => {
    setAnnotations(getAnnotationsLocal());
  }, []);

  // Time series for active field
  const series = useMemo(() => getSeries(activeField.id), [getSeries, activeField.id]);

  // Current observation at date
  const currentObs = useMemo(() => {
    return series.find(s => s.date === currentDate) || series[series.length - 1];
  }, [series, currentDate]);

  // Compute indicator values map for current date
  const indicatorValues: Record<string, number | null> = useMemo(() => {
    if (!currentObs) {
      return { ndvi: null, savi: null, evi: null, ndmi: null, msi: null, lst: null, tvdi: null, eta: null, etrf: null, cwsi_et: null };
    }
    const ndvi = currentObs.ndvi;
    const savi = currentObs.savi ?? (ndvi != null ? ndvi * 0.9 : null);
    const evi = currentObs.evi ?? (ndvi != null ? ndvi * 0.85 : null);
    const ndmi = currentObs.ndmi;
    const msi = ndmi != null && ndvi != null && ndvi > 0 ? (1 - ndmi) / Math.max(0.01, ndvi) : null;
    const lst = currentObs.lst;
    const tvdi = currentObs.tvdi;
    const eta = currentObs.eta;
    const etrf = eta != null ? eta / 6.5 : null;
    const cwsi_et = currentObs.cwsi;

    return { ndvi, savi, evi, ndmi, msi, lst, tvdi, eta, etrf, cwsi_et };
  }, [currentObs]);

  // Compute seasonal baseline for this field (median of all observations)
  const baselineValues: Record<string, number | null> = useMemo(() => {
    const validNdvi = series.map(s => s.ndvi).filter((v): v is number => v != null && Number.isFinite(v));
    const validNdmi = series.map(s => s.ndmi).filter((v): v is number => v != null && Number.isFinite(v));
    const validLst = series.map(s => s.lst).filter((v): v is number => v != null && Number.isFinite(v));
    const validSavi = series.map(s => s.savi).filter((v): v is number => v != null && Number.isFinite(v));

    const median = (arr: number[]) => {
      if (!arr.length) return null;
      const sorted = [...arr].sort((a, b) => a - b);
      return sorted[Math.floor(sorted.length / 2)];
    };

    return {
      ndvi: median(validNdvi),
      ndmi: median(validNdmi),
      lst: median(validLst),
      savi: median(validSavi),
    };
  }, [series]);

  // Compute temporal inspection points
  const temporalPoints: TemporalPoint[] = useMemo(() => {
    const baseNdvi = baselineValues.ndvi ?? 0.55;
    return series.map((s, idx) => {
      const v = s[activeLayer as keyof typeof s];
      const numVal = typeof v === "number" && Number.isFinite(v) ? v : null;
      return {
        date: s.date,
        value: numVal,
        baseline: baseNdvi,
        baselineLo: baseNdvi - 0.12,
        baselineHi: baseNdvi + 0.15,
        fieldMean: s.ndvi != null ? s.ndvi : null,
        dsh: (idx * 15) % 360,
        tau: ((idx * 15) % 360) / 360,
      };
    });
  }, [series, activeLayer, baselineValues]);

  // Derived phenological stage
  const phenoStage = useMemo(() => {
    const idx = dates.indexOf(currentDate);
    const dsh = idx >= 0 ? (idx * 15) % 360 : 120;
    const tau = dsh / 360;
    let stageName = t("labeling.pheno.grandGrowth");
    if (tau < 0.2) stageName = t("labeling.pheno.tillering");
    else if (tau < 0.65) stageName = t("labeling.pheno.grandGrowth");
    else if (tau < 0.9) stageName = t("labeling.pheno.ripening");
    else stageName = t("labeling.pheno.harvestWindow");
    return { dsh, tau, stageName };
  }, [dates, currentDate, t]);

  // Toggle evidence tag
  const handleToggleTag = (tagId: string) => {
    setSelectedTags(prev => (prev.includes(tagId) ? prev.filter(t => t !== tagId) : [...prev, tagId]));
  };

  // Submit annotation (Single or Batch Patch)
  const handleSubmitAnnotation = () => {
    const pixels = computePatchPixels(lon, lat, pixelRow, pixelCol, patchSize, activeField.id);
    const nowIso = new Date().toISOString();

    const currentNdvi = indicatorValues.ndvi;
    const baseNdvi = baselineValues.ndvi;
    const deltaNdvi = currentNdvi != null && baseNdvi != null ? currentNdvi - baseNdvi : null;

    const newRecords: AnnotationRecord[] = pixels.map((px, idx) => ({
      id: `ann-${Date.now()}-${idx}-${Math.random().toString(36).slice(2, 6)}`,
      entity_type: patchSize > 1 ? "patch" : "pixel",
      field_id: activeField.id,
      pixel_row: px.row,
      pixel_col: px.col,
      lon: px.lon,
      lat: px.lat,
      patch_size: pixels.length,
      date_start: currentDate,
      date_end: null,
      label: selectedLabel,
      evidence_tags: selectedTags,
      evidence_indicators: [activeLayer, "ndvi", "ndmi"].filter((v, i, a) => a.indexOf(v) === i),
      observed_status: observedStatus,
      agronomic_interpretation: agronomicInterp,
      indicator_values: { ...indicatorValues },
      temporal_statistics: {
        baseline_median: baseNdvi,
        delta: deltaNdvi,
        trend_30d: null,
      },
      phenological_stage: {
        dsh: phenoStage.dsh,
        tau: phenoStage.tau,
        stage_name: phenoStage.stageName,
      },
      criteria_rule: {
        rule_id: activeRule.id,
        rule_version: activeRule.version,
        thresholds: activeRule.id === "rule_v1.0_custom" ? customThresholds : activeRule.thresholds,
      },
      blind_review: blindReview,
      confidence,
      annotator: annotator.trim() || "expert-evaluator",
      notes: notes.trim(),
      status: "submitted",
      created_at: nowIso,
      updated_at: nowIso,
    }));

    const updated = saveAnnotationsBatchLocal(newRecords);
    setAnnotations(updated);

    setToastMsg(
      patchSize > 1
        ? t("labeling.toastBatchSuccess", { count: newRecords.length })
        : t("labeling.toastSingleSuccess")
    );
    setTimeout(() => setToastMsg(null), 4000);
  };

  const handleDeleteAnnotation = (id: string) => {
    const updated = deleteAnnotationLocal(id);
    setAnnotations(updated);
  };

  const handleClearAll = () => {
    clearAnnotationsLocal();
    setAnnotations([]);
  };

  return (
    <div className="p-4 sm:p-6 space-y-4 max-w-7xl mx-auto">
      {/* Top Banner / Breadcrumb & Actions */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 dark:border-slate-800 pb-3">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-xl font-bold tracking-tight text-slate-900 dark:text-slate-100 flex items-center gap-2">
              <Tag size={20} className="text-teal-600 dark:text-teal-400" />
              <span>{t("labeling.workspaceTitle")}</span>
            </h1>
            <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold border border-teal-200 dark:border-teal-800 bg-teal-50 dark:bg-teal-950/40 text-teal-800 dark:text-teal-300">
              {t("labeling.badgeIndependent")}
            </span>
            <span className="hidden sm:inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-600 dark:text-slate-400">
              <ShieldCheck size={11} className="text-teal-600" />
              <span>{blindReview ? t("labeling.blindActiveShort") : t("labeling.unblindContextShort")}</span>
            </span>
          </div>
          <p className="text-xs text-slate-500 mt-0.5">
            {t("labeling.workspaceSubtitle")}
          </p>
        </div>

        {/* Global Controls & Drawer Button */}
        <div className="flex items-center gap-2 text-xs">
          {/* Review Drawer Button */}
          <button
            type="button"
            onClick={() => setDrawerOpen(true)}
            className="h-8 px-3 rounded-lg border border-teal-700 bg-teal-50 dark:bg-teal-950/40 text-teal-900 dark:text-teal-200 hover:bg-teal-100 font-medium flex items-center gap-1.5 transition-colors shadow-sm"
          >
            <ListFilter size={13} />
            <span>{t("labeling.viewAnnotationsBtn")}</span>
            <span className="px-1.5 py-0.2 rounded-full bg-teal-700 text-white font-mono text-[10px]">
              {annotations.length}
            </span>
          </button>
        </div>
      </div>

      {/* Field & Date Navigation Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-12 gap-3 p-3 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl shadow-sm text-[12px] items-center">
        {/* Field Selector */}
        <div className="sm:col-span-4 flex items-center gap-2">
          <label className="text-slate-500 text-[11px] whitespace-nowrap">{t("overview.stat.fields")}:</label>
          <select
            value={activeField.id}
            onChange={e => setSelectedField(e.target.value)}
            className="w-full px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 text-slate-800 dark:text-slate-200 font-medium"
          >
            {fields.map(f => (
              <option key={f.id} value={f.id}>
                {f.code} {f.name ? `— ${f.name}` : ""}
              </option>
            ))}
          </select>
        </div>

        {/* Date Stepper / Slider */}
        <div className="sm:col-span-8 flex items-center gap-2">
          <label className="text-slate-500 text-[11px] whitespace-nowrap flex items-center gap-1">
            <Calendar size={12} />
            <span>{t("temporal.date")}:</span>
          </label>
          <button
            type="button"
            disabled={dateIdx <= 0}
            onClick={() => setDateIdx(i => Math.max(0, i - 1))}
            className="p-1 rounded border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-30"
          >
            <ChevronLeft size={14} />
          </button>
          <input
            type="range"
            min={0}
            max={Math.max(0, dates.length - 1)}
            value={dateIdx}
            onChange={e => setDateIdx(parseInt(e.target.value, 10))}
            className="flex-1 h-1.5 bg-slate-200 dark:bg-slate-700 rounded-lg cursor-pointer accent-teal-600"
          />
          <button
            type="button"
            disabled={dateIdx >= dates.length - 1}
            onClick={() => setDateIdx(i => Math.min(dates.length - 1, i + 1))}
            className="p-1 rounded border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-30"
          >
            <ChevronRight size={14} />
          </button>
          <span className="font-mono font-semibold px-2 py-1 rounded bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-slate-800 dark:text-slate-200 text-[11px] min-w-[5.5rem] text-center">
            {currentDate}
          </span>
        </div>
      </div>

      {/* Toast Feedback */}
      {toastMsg && (
        <div className="p-3 rounded-lg border border-teal-300 dark:border-teal-800 bg-teal-50 dark:bg-teal-950/50 text-teal-900 dark:text-teal-200 text-[12px] flex items-center gap-2 shadow-sm animate-fade-in">
          <CheckCircle size={15} className="text-teal-600 dark:text-teal-400 shrink-0" />
          <span>{toastMsg}</span>
        </div>
      )}

      {/* Main Workspace Layout */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        {/* Left Column (Spatial Map & Evidence Layers) */}
        <div className="lg:col-span-7 space-y-4">
          <div className="h-[440px]">
            <LabelingMap
              field={activeField}
              date={currentDate}
              dark={dark}
              activeLayer={activeLayer}
              onSelectLayer={setActiveLayer}
              selectedLon={lon}
              selectedLat={lat}
              onSelectCoordinates={(newLon, newLat, r, c) => {
                setLon(newLon);
                setLat(newLat);
                setPixelRow(r);
                setPixelCol(c);
              }}
              patchSize={patchSize}
              onChangePatchSize={setPatchSize}
              indicatorValues={indicatorValues}
            />
          </div>

          {/* Temporal Evidence Inspector */}
          <TemporalEvidenceInspector
            indicatorLabel={EVIDENCE_LAYERS.find(l => l.id === activeLayer)?.label || activeLayer.toUpperCase()}
            points={temporalPoints}
            currentDate={currentDate}
            onSelectDate={d => {
              const idx = dates.indexOf(d);
              if (idx >= 0) setDateIdx(idx);
            }}
            phenoStage={phenoStage}
          />
        </div>

        {/* Right Column (Taxonomy, Criteria, Metadata) */}
        <div className="lg:col-span-5 space-y-4">
          {/* Criteria Rule Config */}
          <CriteriaRuleConfig
            activeRule={activeRule}
            onSelectRule={setActiveRule}
            customThresholds={customThresholds}
            onUpdateCustomThresholds={setCustomThresholds}
          />

          {/* Taxonomy & Evidence Form */}
          <TaxonomyEvidenceForm
            selectedLabel={selectedLabel}
            onSelectLabel={setSelectedLabel}
            selectedTags={selectedTags}
            onToggleTag={handleToggleTag}
            observedStatus={observedStatus}
            onSelectObservedStatus={setObservedStatus}
            agronomicInterp={agronomicInterp}
            onSelectAgronomicInterp={setAgronomicInterp}
            confidence={confidence}
            onChangeConfidence={setConfidence}
            annotator={annotator}
            onChangeAnnotator={setAnnotator}
            notes={notes}
            onChangeNotes={setNotes}
            blindReview={blindReview}
            onToggleBlindReview={() => setBlindReview(v => !v)}
            modelScores={currentObs?.scores as Record<string, number | null>}
            indicatorValues={indicatorValues}
            baselineValues={baselineValues}
            activeRule={activeRule}
            patchPixelCount={patchSize * patchSize}
            onSubmit={handleSubmitAnnotation}
          />
        </div>
      </div>

      {/* Review & Export Drawer */}
      <AnnotationReviewDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        annotations={annotations}
        onDeleteAnnotation={handleDeleteAnnotation}
        onClearAll={handleClearAll}
      />
    </div>
  );
}
