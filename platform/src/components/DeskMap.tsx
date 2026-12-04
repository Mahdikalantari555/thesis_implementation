// DeskMap — multi-layer spatial context for AnomalyDesk.
//
// Supports two non-synthetic tile & overlay sources cleanly:
//  1) Connected CropStress Agent backend (`cropStressUrl`): serves calibrated
//     HLS/S1 layers (`ndvi`, `rgb`, `ndmi`, `ndre`, `lst`, `vv`, `vh`, `fmask`,
//     `anomaly`) + QA filter mode + per-pixel anomaly/hotspot points.
//  2) Local `scripts/serve_tiles.py` fallback (`ndvi`, `rgb` within ±binDays).
//
// When neither server responds or no scene covers the date, degrades explicitly
// to basemap + field polygon with "scene absent" status (never fabricated data).
import { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { DESK, nearestScene, type DeskCase } from "../data/desk";
import { useAnalysis } from "../context/AnalysisContext";
import { useT } from "../i18n";
import { type PixelAnomalyPoint } from "../utils/deskBenchmark";

interface SceneEntry {
  date: string;
  has_rgb: boolean;
  has_ndvi: boolean;
  sensor?: string;
}

type ScenesState =
  | { status: "loading" }
  | { status: "ok"; scenes: SceneEntry[] }
  | { status: "unavailable" };

export type DeskMapLayer =
  | "ndvi"
  | "rgb"
  | "ndmi"
  | "ndre"
  | "lst"
  | "vv"
  | "vh"
  | "anomaly"
  | "persistent"
  | "fmask";

export type QaMode = "flags_only" | "strict_cloud" | "spatial_outlier_cloud";

const LAYER_OPTIONS: DeskMapLayer[] = [
  "ndvi",
  "rgb",
  "ndmi",
  "ndre",
  "lst",
  "vv",
  "vh",
  "anomaly",
  "persistent",
  "fmask",
];

const QA_OPTIONS: QaMode[] = ["flags_only", "strict_cloud", "spatial_outlier_cloud"];

const TILE_DARK = "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png";
const TILE_LIGHT = "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png";
const ATTRIBUTION = "© OpenStreetMap © CARTO";
const TILE_SERVER_BASE = "http://127.0.0.1:8765";
const KHUZESTAN_CENTER: [number, number] = [31.0217, 48.2794];

function scoreColor(score: number | null, flagged: boolean): string {
  if (flagged || (score != null && score >= 0.8)) return "#e11d48";
  if (score != null && score >= 0.6) return "#d97706";
  if (score != null && score >= 0.4) return "#0284c7";
  return "#0f766e";
}

export default function DeskMap({
  item,
  polygon,
  centroid,
  binDate,
  cropStressUrl = null,
  liveScenes = [],
  pixelPoints = [],
  qaMode = "flags_only",
  onQaModeChange,
  height = "360px",
}: {
  item: DeskCase;
  polygon: [number, number][];
  centroid: [number, number] | null;
  binDate: string | null;
  cropStressUrl?: string | null;
  liveScenes?: Array<{ date: string; sensor?: string }>;
  pixelPoints?: PixelAnomalyPoint[];
  qaMode?: QaMode;
  onQaModeChange?: (mode: QaMode) => void;
  height?: string;
}) {
  const { dark } = useAnalysis();
  const t = useT();
  const ref = useRef<HTMLDivElement>(null);
  const mapRef = useRef<L.Map | null>(null);
  const polyLayerRef = useRef<L.LayerGroup | null>(null);
  const pixelLayerRef = useRef<L.LayerGroup | null>(null);
  const baseRef = useRef<L.TileLayer | null>(null);
  const rasterRef = useRef<L.TileLayer | null>(null);

  const [scenes, setScenes] = useState<ScenesState>({ status: "loading" });
  const [layer, setLayer] = useState<DeskMapLayer>("ndvi");
  const [opacity, setOpacity] = useState(0.75);
  const [showPixels, setShowPixels] = useState(true);

  useEffect(() => {
    if (!ref.current || mapRef.current) return;
    const map = L.map(ref.current, { zoomControl: true, attributionControl: true }).setView(KHUZESTAN_CENTER, 11);
    mapRef.current = map;
    polyLayerRef.current = L.layerGroup().addTo(map);
    pixelLayerRef.current = L.layerGroup().addTo(map);
    return () => {
      map.remove();
      mapRef.current = null;
      polyLayerRef.current = null;
      pixelLayerRef.current = null;
      baseRef.current = null;
      rasterRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (baseRef.current) {
      map.removeLayer(baseRef.current);
      baseRef.current = null;
    }
    baseRef.current = L.tileLayer(dark ? TILE_DARK : TILE_LIGHT, { attribution: ATTRIBUTION }).addTo(map);
  }, [dark]);

  // Fallback local tile server (/scenes)
  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();
    fetch(`${TILE_SERVER_BASE}/scenes`, { signal: controller.signal })
      .then(r => (r.ok ? r.json() : Promise.reject(new Error(`scenes ${r.status}`))))
      .then((json: { scenes?: SceneEntry[] }) => {
        if (cancelled) return;
        const list = Array.isArray(json?.scenes) ? json.scenes.filter(s => typeof s?.date === "string") : [];
        setScenes({ status: "ok", scenes: list });
      })
      .catch(() => {
        if (cancelled) return;
        setScenes({ status: "unavailable" });
      });
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, []);

  // Polygon + centroid
  useEffect(() => {
    const grp = polyLayerRef.current;
    const map = mapRef.current;
    if (!grp || !map) return;
    grp.clearLayers();
    if (polygon.length) {
      L.polygon(polygon, {
        color: dark ? "#e2e8f0" : "#1c1915",
        weight: 2,
        fillColor: "#2f6b45",
        fillOpacity: 0.18,
      }).addTo(grp);
      if (centroid) {
        L.circleMarker(centroid, {
          radius: 4.5,
          color: "#1c1915",
          fillColor: "#ffffff",
          fillOpacity: 1,
          weight: 1.5,
        }).addTo(grp);
      }
      map.fitBounds(L.latLngBounds(polygon.map(([lat, lng]) => L.latLng(lat, lng))), { padding: [24, 24], maxZoom: 15 });
    }
  }, [polygon, centroid, item.id, dark]);

  // Per-pixel anomaly / persistent hotspot overlay markers (when returned by CropStress bridge)
  useEffect(() => {
    const grp = pixelLayerRef.current;
    if (!grp) return;
    grp.clearLayers();
    if (!showPixels || !pixelPoints.length) return;
    const usePersistent = layer === "persistent";
    for (const pt of pixelPoints.slice(0, 600)) {
      const val = usePersistent ? pt.persistent_pixel_score : pt.ensemble_score;
      const color = scoreColor(val, !usePersistent && pt.flagged);
      const marker = L.circleMarker([pt.lat, pt.lon], {
        radius: 4,
        color,
        fillColor: color,
        fillOpacity: 0.72,
        weight: 1,
      });
      const lines = [
        `row=${pt.row}, col=${pt.col}${pt.field_id ? ` (${pt.field_id})` : ""}`,
        `date=${pt.date}${pt.tau != null ? ` · tau=${pt.tau.toFixed(2)}` : ""}`,
        `ensemble=${pt.ensemble_score != null ? pt.ensemble_score.toFixed(3) : "absent"} · persistent=${pt.persistent_pixel_score != null ? pt.persistent_pixel_score.toFixed(3) : "absent"}`,
      ];
      marker.bindTooltip(lines.join(" | "));
      marker.addTo(grp);
    }
  }, [pixelPoints, showPixels, layer]);

  const windowDays = DESK.provenance.binDays;

  // Resolve nearest scene from CropStress bridge first, else serve_tiles.py
  const liveMatch = useMemo(() => {
    if (!cropStressUrl || !liveScenes.length || !binDate) return null;
    const binMs = Date.parse(binDate);
    if (!Number.isFinite(binMs)) return null;
    let best: { date: string; delta: number } | null = null;
    for (const s of liveScenes) {
      const iso = s.date.slice(0, 10);
      const delta = Math.abs(Date.parse(iso) - binMs);
      if (delta <= windowDays * 86400000 && (!best || delta < best.delta)) {
        best = { date: s.date, delta };
      }
    }
    return best?.date ?? liveScenes[liveScenes.length - 1]?.date ?? null;
  }, [cropStressUrl, liveScenes, binDate, windowDays]);

  const localResolution = useMemo<{ scene: SceneEntry; layer: "ndvi" | "rgb" } | null>(() => {
    if (cropStressUrl && liveMatch) return null;
    if (scenes.status !== "ok" || !binDate) return null;
    const targetLayer: "ndvi" | "rgb" = layer === "rgb" ? "rgb" : "ndvi";
    const preferred = nearestScene(scenes.scenes, binDate, targetLayer, windowDays);
    if (preferred) return { scene: preferred, layer: targetLayer };
    const other = targetLayer === "ndvi" ? "rgb" : "ndvi";
    const fallback = nearestScene(scenes.scenes, binDate, other, windowDays);
    return fallback ? { scene: fallback, layer: other } : null;
  }, [cropStressUrl, liveMatch, scenes, binDate, layer, windowDays]);

  // Raster overlay
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (rasterRef.current) {
      map.removeLayer(rasterRef.current);
      rasterRef.current = null;
    }
    if (cropStressUrl && liveMatch) {
      const apiLayer = layer === "persistent" ? "anomaly" : layer;
      rasterRef.current = L.tileLayer(
        `${cropStressUrl}/api/tiles/${encodeURIComponent(apiLayer)}/${encodeURIComponent(liveMatch)}/{z}/{x}/{y}.png?qa_mode=${encodeURIComponent(qaMode)}`,
        {
          minNativeZoom: 8,
          maxNativeZoom: 16,
          maxZoom: 18,
          opacity,
          errorTileUrl: "",
          attribution: "HLS / Sentinel-1 (CropStress Agent)",
        },
      ).addTo(map);
      return;
    }
    if (!localResolution) return;
    rasterRef.current = L.tileLayer(
      `${TILE_SERVER_BASE}/tiles/${localResolution.scene.date}/${localResolution.layer}/{z}/{x}/{y}.png`,
      {
        minNativeZoom: 8,
        maxNativeZoom: 14,
        maxZoom: 18,
        opacity,
        errorTileUrl: "",
        attribution: "Landsat Collection-2 Level-2",
      },
    ).addTo(map);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cropStressUrl, liveMatch, localResolution?.scene.date, localResolution?.layer, layer, qaMode]);

  useEffect(() => {
    rasterRef.current?.setOpacity(opacity);
  }, [opacity]);

  const statusText = (() => {
    if (cropStressUrl && liveMatch) {
      return t("desk.map.sceneDate", { scene: liveMatch, bin: binDate ?? "—" });
    }
    if (scenes.status === "loading") return t("desk.map.loading");
    if (scenes.status === "unavailable") return t("desk.map.serverAbsent");
    if (!binDate) return t("desk.map.sceneAbsent", { bin: "—" });
    if (!localResolution) return t("desk.map.sceneAbsent", { bin: binDate });
    return t("desk.map.sceneDate", { scene: localResolution.scene.date, bin: binDate });
  })();

  return (
    <figure className="rounded-2xl border border-[var(--desk-line)] bg-[var(--desk-card)] p-3" data-desk-map>
      <figcaption className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--desk-muted)]">
        <span className="font-medium text-[var(--desk-ink)]">{t("desk.map.title")}</span>
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={layer}
            onChange={e => setLayer(e.target.value as DeskMapLayer)}
            aria-label={t("map.layer.rasterLayer")}
            className="border border-[var(--desk-line)] bg-[var(--desk-card)] px-2 py-1 text-[11px] text-[var(--desk-ink)]"
          >
            {LAYER_OPTIONS.map(opt => (
              <option key={opt} value={opt}>
                {t(`desk.map.layer.${opt}`)}
              </option>
            ))}
          </select>
          <select
            value={qaMode}
            onChange={e => onQaModeChange?.(e.target.value as QaMode)}
            aria-label={t("desk.map.qaModeLabel")}
            className="border border-[var(--desk-line)] bg-[var(--desk-card)] px-2 py-1 text-[11px] text-[var(--desk-ink)]"
          >
            {QA_OPTIONS.map(q => (
              <option key={q} value={q}>
                {t(`desk.map.qa.${q}`)}
              </option>
            ))}
          </select>
          {pixelPoints.length > 0 && (
            <button
              type="button"
              onClick={() => setShowPixels(v => !v)}
              aria-pressed={showPixels}
              className="border border-[var(--desk-line)] bg-[var(--desk-card)] px-2 py-1 text-[11px] text-[var(--desk-ink)]"
            >
              {t("desk.map.pixelOverlayCount", { n: String(pixelPoints.length) })}
            </button>
          )}
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={opacity}
            onChange={e => setOpacity(+e.target.value)}
            aria-label={t("map.layer.rasterOpacity", { value: String(Math.round(opacity * 100) / 100) })}
            className="accent-[#2f6b45]"
          />
        </div>
      </figcaption>
      <div ref={ref} dir="ltr" style={{ height, width: "100%", zIndex: 0 }} className="bg-[#e7e0d4]" />
      <p className="mt-2 text-xs text-[var(--desk-muted)]" dir="auto">
        {statusText}
      </p>
      <p className="mt-1 text-[10px] text-[var(--desk-muted)]" dir="auto">
        {cropStressUrl ? t("desk.map.liveBridgeNote") : t("desk.map.locatorNote")}
      </p>
    </figure>
  );
}
