import React, { createContext, useCallback, useContext, useMemo, useState } from "react";
import {
  DATA_PROVENANCE,
  DATES,
  DEFAULT_MODEL_ID,
  FIELDS,
  FIELDS_WITH_SERIES,
  KHUZESTAN_CENTROID,
  MODELS,
  getPairsWithSeries,
  getSeries as getBundledSeries,
  type Field,
  type IndicatorId,
  type ModelId,
  type Obs,
} from "../data/data";
import {
  buildLiveSeriesByField,
  computeCoverage,
  convertAgentFieldsToFields,
  parseGeoJsonFields,
  type AgentFieldItem,
  type AgentSceneItem,
  type AgentTimelineRow,
} from "../utils/datasetLoader";
import { validateCropStressBaseUrl } from "../utils/deskBenchmark";

export interface Experiment {
  id: string;
  /** Model name + indicator name at save time (already localized when saved). */
  name: string;
  created: string;
  model: ModelId;
  indicator: IndicatorId;
  fields: string[];
  range: [number, number];
  note: string;
  stats: string;
}

export type DatasetMode = "legacy_fallback" | "geojson_upload" | "live_agent";

export interface ActiveDataProvenance {
  source: string;
  mode: DatasetMode;
  fieldCount: number;
  datesCount: number;
  scoresAreProxy: boolean;
}

const PLACEHOLDER_FIELD: Field = {
  id: "",
  code: "—",
  name: "—",
  farm: "—",
  municipality: "—",
  block: null,
  areaHa: null,
  variety: null,
  planted: null,
  harvest: null,
  centroid: KHUZESTAN_CENTROID,
  polygon: [],
  baselineHealth: null,
  neighbors: [],
};

interface Ctx {
  view: string;
  setView: (v: string) => void;
  dark: boolean;
  setDark: (d: boolean) => void;

  // Dynamic dataset & flexible field registry
  datasetMode: DatasetMode;
  datasetLabel: string;
  fields: Field[];
  fieldsWithSeries: Field[];
  dates: string[];
  lastIdx: number;
  defaultDateIdx: number;
  coverage: { first: string; last: string; yearStart: string; yearEnd: string };
  dataProvenance: ActiveDataProvenance;
  getSeries: (fieldId: string) => Obs[];
  fieldById: (fieldId: string) => Field;
  getPairs: (
    model: ModelId,
    indicator: IndicatorId,
    fieldIds: string[],
    range: [number, number]
  ) => { xs: number[]; ys: number[]; meta: { field: string; date: string }[] };
  importGeoJsonFields: (fileName: string, raw: unknown) => number;
  syncCropStressDataset: (
    baseUrl: string,
    opts?: { cropType?: string; qaMode?: string }
  ) => Promise<{ fieldsCount: number; scenesCount: number }>;
  resetToFallbackDataset: () => void;

  // Shared analysis selection
  selectedField: string;
  setSelectedField: (id: string) => void;
  selectedFields: string[];
  setSelectedFields: (ids: string[]) => void;
  toggleField: (id: string) => void;
  model: ModelId;
  setModel: (m: ModelId) => void;
  compareModels: ModelId[];
  setCompareModels: (m: ModelId[]) => void;
  indicator: IndicatorId;
  setIndicator: (i: IndicatorId) => void;
  range: [number, number];
  setRange: (r: [number, number]) => void;
  experiments: Experiment[];
  addExperiment: (e: Experiment) => void;
  removeExperiment: (id: string) => void;
  showDemoBanner: boolean;
  setShowDemoBanner: (b: boolean) => void;
}

const AnalysisCtx = createContext<Ctx>(null!);
export const useAnalysis = () => useContext(AnalysisCtx);

const defaultFieldId = FIELDS[0]?.id ?? "";
const defaultSelectedFields = FIELDS.slice(0, 3).map(f => f.id);

function pickDefaultDateIdx(axis: string[]): number {
  if (!axis.length) return 0;
  const last = Math.max(0, axis.length - 1);
  const i = axis.findIndex(d => d.startsWith("2023-06"));
  return i >= 0 ? i : Math.min(last, Math.floor(last / 2));
}

export const DEFAULT_DATE_IDX = pickDefaultDateIdx(DATES);

export function AnalysisProvider({ children }: { children: React.ReactNode }) {
  const [view, setView] = useState("overview");
  const [dark, setDark] = useState(false);

  const [datasetMode, setDatasetMode] = useState<DatasetMode>("legacy_fallback");
  const [datasetLabel, setDatasetLabel] = useState<string>(
    DATA_PROVENANCE.source === "absent" ? "farms_khuzestan.json (fallback)" : DATA_PROVENANCE.source
  );
  const [fields, setFields] = useState<Field[]>(FIELDS);
  const [dates, setDates] = useState<string[]>(DATES);
  const [customSeriesMap, setCustomSeriesMap] = useState<Record<string, Obs[]> | null>(null);

  const [selectedField, setSelectedField] = useState(defaultFieldId);
  const [selectedFields, setSelectedFields] = useState<string[]>(defaultSelectedFields);
  const [model, setModel] = useState<ModelId>(DEFAULT_MODEL_ID);
  const [compareModels, setCompareModels] = useState<ModelId[]>(() => MODELS.map(m => m.id));
  const [indicator, setIndicator] = useState<IndicatorId>("ndvi");
  const [range, setRangeState] = useState<[number, number]>([0, Math.max(0, DATES.length - 1)]);
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [showDemoBanner, setShowDemoBanner] = useState(true);

  const lastIdx = useMemo(() => Math.max(0, dates.length - 1), [dates.length]);
  const defaultDateIdx = useMemo(() => pickDefaultDateIdx(dates), [dates]);
  const coverage = useMemo(() => computeCoverage(dates), [dates]);

  const getSeries = useCallback(
    (fieldId: string): Obs[] => {
      if (!fieldId) return [];
      if (customSeriesMap !== null) {
        return customSeriesMap[fieldId] ?? [];
      }
      return getBundledSeries(fieldId);
    },
    [customSeriesMap]
  );

  const fieldsWithSeries = useMemo(() => {
    if (customSeriesMap !== null) {
      return fields.filter(f => (customSeriesMap[f.id]?.length ?? 0) > 0);
    }
    return FIELDS_WITH_SERIES;
  }, [customSeriesMap, fields]);

  const fieldById = useCallback(
    (fieldId: string): Field => fields.find(f => f.id === fieldId) ?? fields[0] ?? PLACEHOLDER_FIELD,
    [fields]
  );

  const getPairs = useCallback(
    (m: ModelId, ind: IndicatorId, fids: string[], r: [number, number]) =>
      getPairsWithSeries(getSeries, m, ind, fids, r),
    [getSeries]
  );

  const setRange = useCallback(
    (next: [number, number]) => {
      const lo = Math.max(0, Math.min(lastIdx, Math.min(next[0], next[1])));
      const hi = Math.max(0, Math.min(lastIdx, Math.max(next[0], next[1])));
      setRangeState([lo, hi]);
    },
    [lastIdx]
  );

  const toggleField = useCallback((id: string) => {
    if (!id) return;
    setSelectedField(id);
    setSelectedFields(prev => (prev.includes(id) ? prev : [...prev, id].slice(-8)));
  }, []);

  const importGeoJsonFields = useCallback((fileName: string, raw: unknown): number => {
    const parsed = parseGeoJsonFields(raw);
    setFields(parsed);
    setDates([]);
    setCustomSeriesMap({});
    setDatasetMode("geojson_upload");
    setDatasetLabel(fileName || "custom.geojson");
    setSelectedField(parsed[0]?.id ?? "");
    setSelectedFields(parsed.slice(0, 3).map(f => f.id));
    setRangeState([0, 0]);
    return parsed.length;
  }, []);

  const syncCropStressDataset = useCallback(
    async (baseUrl: string, opts?: { cropType?: string; qaMode?: string }) => {
      const check = validateCropStressBaseUrl(baseUrl);
      if (!check.ok) {
        throw new Error(check.error || "Invalid URL");
      }
      const qa = opts?.qaMode || "flags_only";
      const crop = opts?.cropType || "sugarcane";

      const [fieldsRes, scenesRes] = await Promise.all([
        fetch(`${check.url}/api/fields`).then(r => (r.ok ? r.json() : Promise.reject(new Error(`fields ${r.status}`)))),
        fetch(`${check.url}/api/scenes`).then(r => (r.ok ? r.json() : Promise.reject(new Error(`scenes ${r.status}`)))),
      ]);

      const rawFields = Array.isArray(fieldsRes?.fields) ? (fieldsRes.fields as AgentFieldItem[]) : [];
      const converted = convertAgentFieldsToFields(rawFields);
      if (!converted.length) {
        throw new Error("CropStress Agent returned zero field polygons (archive unconfigured).");
      }
      const scenesList = Array.isArray(scenesRes?.scenes) ? (scenesRes.scenes as AgentSceneItem[]) : [];

      // Fetch live multi-method field timelines cleanly (capped at 40 fields in parallel batches)
      const timelinesByField: Record<string, AgentTimelineRow[]> = {};
      const targetFields = converted.slice(0, 40);
      await Promise.all(
        targetFields.map(async f => {
          try {
            const resp = await fetch(
              `${check.url}/api/fields/${encodeURIComponent(f.id)}/persistent-anomalies?qa_mode=${encodeURIComponent(qa)}&crop_type=${encodeURIComponent(crop)}`
            );
            if (resp.ok) {
              const json = await resp.json();
              if (Array.isArray(json?.timeline)) {
                timelinesByField[f.id] = json.timeline as AgentTimelineRow[];
              }
            }
          } catch {
            // Keep uncomputed/offline timeline absent
          }
        })
      );

      const { axis, seriesByField } = buildLiveSeriesByField({
        fields: converted,
        scenes: scenesList,
        timelinesByField,
      });

      setFields(converted);
      setDates(axis);
      setCustomSeriesMap(seriesByField);
      setDatasetMode("live_agent");
      setDatasetLabel(`CropStress (${check.url.replace(/^https?:\/\//, "")})`);
      setSelectedField(converted[0]?.id ?? "");
      setSelectedFields(converted.slice(0, 3).map(f => f.id));
      setRangeState([0, Math.max(0, axis.length - 1)]);

      return { fieldsCount: converted.length, scenesCount: scenesList.length };
    },
    []
  );

  const resetToFallbackDataset = useCallback(() => {
    setFields(FIELDS);
    setDates(DATES);
    setCustomSeriesMap(null);
    setDatasetMode("legacy_fallback");
    setDatasetLabel(
      DATA_PROVENANCE.source === "absent" ? "farms_khuzestan.json (fallback)" : DATA_PROVENANCE.source
    );
    setSelectedField(FIELDS[0]?.id ?? "");
    setSelectedFields(FIELDS.slice(0, 3).map(f => f.id));
    setRangeState([0, Math.max(0, DATES.length - 1)]);
  }, []);

  const dataProvenance: ActiveDataProvenance = useMemo(
    () => ({
      source: datasetMode === "legacy_fallback" ? DATA_PROVENANCE.source : datasetLabel,
      mode: datasetMode,
      fieldCount: fields.length,
      datesCount: dates.length,
      scoresAreProxy: datasetMode === "legacy_fallback" ? DATA_PROVENANCE.scoresAreProxy : false,
    }),
    [datasetMode, datasetLabel, fields.length, dates.length]
  );

  const value = useMemo<Ctx>(
    () => ({
      view,
      setView,
      dark,
      setDark,
      datasetMode,
      datasetLabel,
      fields,
      fieldsWithSeries,
      dates,
      lastIdx,
      defaultDateIdx,
      coverage,
      dataProvenance,
      getSeries,
      fieldById,
      getPairs,
      importGeoJsonFields,
      syncCropStressDataset,
      resetToFallbackDataset,
      selectedField,
      setSelectedField,
      selectedFields,
      setSelectedFields,
      toggleField,
      model,
      setModel,
      compareModels,
      setCompareModels,
      indicator,
      setIndicator,
      range,
      setRange,
      experiments,
      addExperiment: e => setExperiments(p => [e, ...p]),
      removeExperiment: id => setExperiments(p => p.filter(x => x.id !== id)),
      showDemoBanner,
      setShowDemoBanner,
    }),
    [
      view,
      dark,
      datasetMode,
      datasetLabel,
      fields,
      fieldsWithSeries,
      dates,
      lastIdx,
      defaultDateIdx,
      coverage,
      dataProvenance,
      getSeries,
      fieldById,
      getPairs,
      importGeoJsonFields,
      syncCropStressDataset,
      resetToFallbackDataset,
      selectedField,
      selectedFields,
      toggleField,
      model,
      compareModels,
      indicator,
      range,
      setRange,
      experiments,
      showDemoBanner,
    ]
  );

  return <AnalysisCtx.Provider value={value}>{children}</AnalysisCtx.Provider>;
}
