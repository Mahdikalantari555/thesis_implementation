// LabelingMap — Spatial field context, pixel grid, patch selector & multi-indicator evidence visualizer
import { useEffect, useRef, useState, useMemo } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { type Field } from "../../data/data";
import { EVIDENCE_LAYERS } from "../../utils/labelingTypes";
import { computePatchPixels } from "../../utils/labelingStorage";
import { useT } from "../../i18n";
import { Layers, MapPin, Grid, Crosshair, AlertCircle } from "lucide-react";

const TILE_DARK = "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png";
const TILE_LIGHT = "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png";
const ATTRIBUTION = "© OpenStreetMap © CARTO";

interface LabelingMapProps {
  field: Field;
  date: string;
  dark?: boolean;
  activeLayer: string;
  onSelectLayer: (layerId: string) => void;
  selectedLon: number;
  selectedLat: number;
  onSelectCoordinates: (lon: number, lat: number, row: number | null, col: number | null) => void;
  patchSize: 1 | 3 | 5;
  onChangePatchSize: (size: 1 | 3 | 5) => void;
  indicatorValues: Record<string, number | null>;
  cropStressUrl?: string | null;
}

export default function LabelingMap({
  field,
  date,
  dark = false,
  activeLayer,
  onSelectLayer,
  selectedLon,
  selectedLat,
  onSelectCoordinates,
  patchSize,
  onChangePatchSize,
  indicatorValues,
  cropStressUrl = null,
}: LabelingMapProps) {
  const t = useT();
  const mapContainerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<L.Map | null>(null);
  const baseTileLayerRef = useRef<L.TileLayer | null>(null);
  const fieldPolygonLayerRef = useRef<L.Polygon | null>(null);
  const patchLayerGroupRef = useRef<L.LayerGroup | null>(null);
  const rasterLayerRef = useRef<L.TileLayer | null>(null);

  const [activeCategory, setActiveCategory] = useState<"vegetation" | "moisture" | "energy_water">("vegetation");

  const filteredLayers = useMemo(
    () => EVIDENCE_LAYERS.filter(l => l.category === activeCategory),
    [activeCategory]
  );

  const currentLayerMeta = useMemo(
    () => EVIDENCE_LAYERS.find(l => l.id === activeLayer) || EVIDENCE_LAYERS[0],
    [activeLayer]
  );

  const patchPixels = useMemo(
    () => computePatchPixels(selectedLon, selectedLat, 10, 10, patchSize, field.id),
    [selectedLon, selectedLat, patchSize, field.id]
  );

  // Initialize Map
  useEffect(() => {
    if (!mapContainerRef.current) return;
    if (mapRef.current) {
      mapRef.current.remove();
      mapRef.current = null;
    }

    const center: [number, number] = field.centroid
      ? [field.centroid[1], field.centroid[0]]
      : [31.0217, 48.2794];

    const map = L.map(mapContainerRef.current, {
      center,
      zoom: 15,
      zoomControl: true,
      attributionControl: false,
    });

    const tileUrl = dark ? TILE_DARK : TILE_LIGHT;
    const baseTile = L.tileLayer(tileUrl, { attribution: ATTRIBUTION, maxZoom: 19 }).addTo(map);
    baseTileLayerRef.current = baseTile;

    const patchGroup = L.layerGroup().addTo(map);
    patchLayerGroupRef.current = patchGroup;

    map.on("click", (e: L.LeafletMouseEvent) => {
      onSelectCoordinates(
        Number(e.latlng.lng.toFixed(6)),
        Number(e.latlng.lat.toFixed(6)),
        Math.floor((e.latlng.lat - center[0]) * 1000),
        Math.floor((e.latlng.lng - center[1]) * 1000)
      );
    });

    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // Update base tile when dark changes
  useEffect(() => {
    if (!mapRef.current || !baseTileLayerRef.current) return;
    baseTileLayerRef.current.setUrl(dark ? TILE_DARK : TILE_LIGHT);
  }, [dark]);

  // Update Field Polygon
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    if (fieldPolygonLayerRef.current) {
      fieldPolygonLayerRef.current.remove();
      fieldPolygonLayerRef.current = null;
    }

    if (field.polygon && field.polygon.length > 0) {
      try {
        const poly = L.polygon(field.polygon, {
          color: "#0f766e",
          weight: 2,
          fillColor: "#14b8a6",
          fillOpacity: 0.15,
          dashArray: "4, 4",
        }).addTo(map);
        fieldPolygonLayerRef.current = poly;
        map.fitBounds(poly.getBounds(), { padding: [30, 30] });
      } catch {
        // polygon fallback
      }
    } else if (field.centroid) {
      map.setView(field.centroid, 15);
    }
  }, [field.id, field.polygon, field.centroid]);

  // Update Raster Tile Layer if CropStress Agent backend is available
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    if (rasterLayerRef.current) {
      rasterLayerRef.current.remove();
      rasterLayerRef.current = null;
    }

    if (cropStressUrl && date) {
      const tileUrl = `${cropStressUrl}/api/tile/{z}/{x}/{y}.png?layer=${activeLayer}&date=${date}`;
      const rLayer = L.tileLayer(tileUrl, {
        opacity: 0.75,
        maxZoom: 19,
      }).addTo(map);
      rasterLayerRef.current = rLayer;
    }
  }, [cropStressUrl, activeLayer, date]);

  // Update Patch Pixels on Map
  useEffect(() => {
    const group = patchLayerGroupRef.current;
    if (!group) return;
    group.clearLayers();

    // Draw individual pixels in patch
    const halfStep = 0.000135; // ~15m half pixel width
    patchPixels.forEach((px, idx) => {
      const isCenter = idx === 0 || (px.lon === selectedLon && px.lat === selectedLat);
      const bounds: L.LatLngBoundsExpression = [
        [px.lat - halfStep, px.lon - halfStep],
        [px.lat + halfStep, px.lon + halfStep],
      ];

      L.rectangle(bounds, {
        color: isCenter ? "#e11d48" : "#0284c7",
        weight: isCenter ? 2 : 1,
        fillColor: isCenter ? "#fb7185" : "#38bdf8",
        fillOpacity: isCenter ? 0.6 : 0.35,
      }).addTo(group);
    });

    // Center marker pin
    const centerMarker = L.circleMarker([selectedLat, selectedLon], {
      radius: 4,
      color: "#ffffff",
      weight: 2,
      fillColor: "#e11d48",
      fillOpacity: 1.0,
    });
    centerMarker.addTo(group);
  }, [patchPixels, selectedLon, selectedLat]);

  const activeValue = indicatorValues[activeLayer];
  const isAbsent = activeValue == null;

  return (
    <div className="flex flex-col h-full border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 rounded-xl overflow-hidden shadow-sm">
      {/* Map Control Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/60 text-[11px]">
        {/* Layer category tabs */}
        <div className="flex items-center gap-1 border border-slate-300 dark:border-slate-700 rounded-lg p-0.5 bg-white dark:bg-slate-900">
          <button
            type="button"
            onClick={() => {
              setActiveCategory("vegetation");
              onSelectLayer("ndvi");
            }}
            className={`px-2 py-1 rounded font-medium transition-colors ${
              activeCategory === "vegetation"
                ? "bg-teal-700 text-white"
                : "text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
            }`}
          >
            {t("labeling.layerGroup.vegetation")}
          </button>
          <button
            type="button"
            onClick={() => {
              setActiveCategory("moisture");
              onSelectLayer("ndmi");
            }}
            className={`px-2 py-1 rounded font-medium transition-colors ${
              activeCategory === "moisture"
                ? "bg-teal-700 text-white"
                : "text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
            }`}
          >
            {t("labeling.layerGroup.moisture")}
          </button>
          <button
            type="button"
            onClick={() => {
              setActiveCategory("energy_water");
              onSelectLayer("eta");
            }}
            className={`px-2 py-1 rounded font-medium transition-colors ${
              activeCategory === "energy_water"
                ? "bg-teal-700 text-white"
                : "text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
            }`}
          >
            {t("labeling.layerGroup.energy_water")}
          </button>
        </div>

        {/* Patch size selector */}
        <div className="flex items-center gap-1.5">
          <span className="text-slate-500 flex items-center gap-1">
            <Grid size={12} />
            <span>{t("labeling.selectionMode")}:</span>
          </span>
          <div className="inline-flex border border-slate-300 dark:border-slate-700 rounded-lg overflow-hidden bg-white dark:bg-slate-900">
            <button
              type="button"
              onClick={() => onChangePatchSize(1)}
              className={`px-2 py-0.5 font-mono ${
                patchSize === 1
                  ? "bg-teal-700 text-white"
                  : "text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
              }`}
            >
              1×1
            </button>
            <button
              type="button"
              onClick={() => onChangePatchSize(3)}
              className={`px-2 py-0.5 font-mono border-s border-slate-200 dark:border-slate-700 ${
                patchSize === 3
                  ? "bg-teal-700 text-white"
                  : "text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
              }`}
            >
              3×3 (9px)
            </button>
            <button
              type="button"
              onClick={() => onChangePatchSize(5)}
              className={`px-2 py-0.5 font-mono border-s border-slate-200 dark:border-slate-700 ${
                patchSize === 5
                  ? "bg-teal-700 text-white"
                  : "text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
              }`}
            >
              5×5 (25px)
            </button>
          </div>
        </div>
      </div>

      {/* Layer Pills */}
      <div className="flex items-center gap-1.5 px-3 py-1.5 border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 overflow-x-auto text-[11px]">
        <Layers size={12} className="text-slate-400 shrink-0" />
        {filteredLayers.map(layer => {
          const isSelected = activeLayer === layer.id;
          const val = indicatorValues[layer.id];
          return (
            <button
              key={layer.id}
              type="button"
              onClick={() => onSelectLayer(layer.id)}
              className={`flex items-center gap-1 px-2.5 py-0.5 rounded-full border whitespace-nowrap transition-colors ${
                isSelected
                  ? "bg-teal-50 dark:bg-teal-950/40 border-teal-600 text-teal-800 dark:text-teal-300 font-semibold"
                  : "bg-slate-50 dark:bg-slate-800/40 border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400 hover:bg-slate-100"
              }`}
            >
              <span>{layer.label}</span>
              <span className="font-mono text-[10px] text-slate-400">
                {val != null ? val.toFixed(2) : "—"}
              </span>
            </button>
          );
        })}
      </div>

      {/* Map View Area */}
      <div className="relative flex-1 min-h-[320px] w-full">
        <div ref={mapContainerRef} className="absolute inset-0 z-0" />

        {/* Floating Inspector Card */}
        <div className="absolute start-3 top-3 z-[400] max-w-xs border border-slate-200 dark:border-slate-800 bg-white/95 dark:bg-slate-900/95 backdrop-blur p-2.5 rounded-lg shadow-md text-[11px] space-y-1.5 pointer-events-auto">
          <div className="flex items-center justify-between gap-2 border-b border-slate-200 dark:border-slate-800 pb-1">
            <span className="font-medium text-slate-800 dark:text-slate-200 flex items-center gap-1">
              <Crosshair size={12} className="text-rose-500" />
              <span>{field.code} · {patchSize > 1 ? `Patch (${patchSize * patchSize} px)` : "Pixel"}</span>
            </span>
            <span className="font-mono text-[10px] text-slate-500">{date}</span>
          </div>
          <div className="grid grid-cols-2 gap-x-2 gap-y-0.5 text-slate-600 dark:text-slate-400">
            <div>Lon: <span className="font-mono text-slate-900 dark:text-slate-100">{selectedLon}</span></div>
            <div>Lat: <span className="font-mono text-slate-900 dark:text-slate-100">{selectedLat}</span></div>
          </div>
          <div className="pt-1 border-t border-slate-100 dark:border-slate-800 flex items-center justify-between">
            <span className="text-slate-500">{currentLayerMeta.label}:</span>
            <span className={`font-mono font-semibold ${isAbsent ? "text-slate-400" : "text-teal-700 dark:text-teal-400"}`}>
              {isAbsent ? "absent" : `${activeValue?.toFixed(3)} ${currentLayerMeta.unit || ""}`}
            </span>
          </div>
        </div>

        {/* Missing Observation Warning */}
        {isAbsent && (
          <div className="absolute bottom-3 start-3 end-3 z-[400] border border-amber-300 dark:border-amber-800 bg-amber-50/95 dark:bg-amber-950/90 text-amber-900 dark:text-amber-200 px-3 py-1.5 rounded-lg text-[11px] flex items-center gap-2 shadow-sm pointer-events-auto">
            <AlertCircle size={14} className="shrink-0 text-amber-600 dark:text-amber-400" />
            <span>
              {t("labeling.missingNotice", { layer: currentLayerMeta.label })}
            </span>
          </div>
        )}
      </div>

      {/* Footer Info */}
      <div className="px-3 py-1.5 border-t border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/40 text-[11px] text-slate-500 flex items-center justify-between">
        <span className="flex items-center gap-1">
          <MapPin size={11} className="text-slate-400" />
          <span>{t("labeling.mapInstruction")}</span>
        </span>
        <span className="font-mono text-[10px]">
          {patchPixels.length} {patchPixels.length === 1 ? "pixel" : "pixels"} selected
        </span>
      </div>
    </div>
  );
}
