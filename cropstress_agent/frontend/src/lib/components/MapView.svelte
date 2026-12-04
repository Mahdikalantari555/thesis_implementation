<script lang="ts">
  import { onMount, onDestroy, createEventDispatcher } from 'svelte';
  import { t, locale } from '$lib/i18n';
  import { fieldBoundariesVisible } from '$lib/components/mapUiState';
  const dispatch = createEventDispatcher();
  export let date = '';
  export let layer = 'ndvi';
  export let qaMode = '';
  export let fieldsGeo: any = null;
  export let anomaliesGeo: any = null;
  /** WGS84 (EPSG:4326) [west, south, east, north] — never projected metres. */
  export let sceneBounds: [number, number, number, number] | null = null;
  export let selectedField: string | null = null;
  /** Localized MapLibre control strings (zoom/attribution/scale). */
  export let mapLocale: Record<string, string> = {};
  /** Optional comparison raster (workspace before/after); '' disables it. */
  export let baselineDate = '';
  export let baselineLayer = 'ndvi';
  /** Multi-pixel ROI/patch selection state (used in expert pixel-patch mode). */
  export let batchMode = false;
  export let selectedPixels: Array<{ lon: number; lat: number; field_id?: string | null }> = [];
  /** Currently active inspected pixel in single-pixel mode */
  export let inspectedPixel: { lon: number; lat: number } | null = null;

  let container: HTMLDivElement;
  let map: any = null;
  let ready = false;
  let boundsApplied: string | null = null;
  let lastFitSize = '';
  // Until a scene date arrives, MapLibre must not request
  // /api/tiles/<layer>//z/x/y.png (a guaranteed 404). A transparent 1x1 PNG
  // keeps the raster source valid and shows only the basemap.
  const BLANK_TILE =
    'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGBgAAAABQABpfZFQAAAAABJRU5ErkJggg==';

  const TYPE_COLORS: Record<string, string> = {
    spectral_anomaly: '#fbbf24',
    ndvi_trend_deviation: '#f472b6',
    temporal_growth_anomaly: '#f472b6', // deprecated report alias
    spatial_anomaly: '#a78bfa',
    persistent_anomaly: '#fb7185',
    uncertain_observation: '#94a3b8'
  };

  /** Valid WGS84 extent: finite numbers inside lon/lat limits. */
  function isWgs84Bounds(b: any): b is [number, number, number, number] {
    if (!Array.isArray(b) || b.length !== 4) return false;
    const [w, s, e, n] = b.map(Number);
    return (
      [w, s, e, n].every(Number.isFinite) &&
      w >= -180 && e <= 180 && w <= e &&
      s >= -90 && n <= 90 && s <= n
    );
  }

  /** GeoJSON FeatureCollection extent, used only when scene bounds are absent. */
  function geoExtent(geo: any): [number, number, number, number] | null {
    if (!geo?.features?.length) return null;
    let w = Infinity, s = Infinity, e = -Infinity, n = -Infinity;
    const visit = (c: any) => {
      if (typeof c[0] === 'number') {
        const [x, y] = c;
        if (Number.isFinite(x) && Number.isFinite(y)) {
          w = Math.min(w, x); e = Math.max(e, x);
          s = Math.min(s, y); n = Math.max(n, y);
        }
      } else if (Array.isArray(c)) c.forEach(visit);
    };
    for (const f of geo.features) if (f?.geometry?.coordinates) visit(f.geometry.coordinates);
    return isWgs84Bounds([w, s, e, n]) ? [w, s, e, n] : null;
  }

  function fallbackBounds(): [number, number, number, number] | null {
    return geoExtent(fieldsGeo) || geoExtent(anomaliesGeo);
  }

  function targetBounds(): [number, number, number, number] | null {
    return isWgs84Bounds(sceneBounds) ? sceneBounds : fallbackBounds();
  }

  /** Centre derived from the data extent; neutral world view as last resort. */
  function initialView(): { center: [number, number]; zoom: number } {
    const b = targetBounds();
    if (!b) return { center: [0, 20], zoom: 1.5 };
    return { center: [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], zoom: 10.6 };
  }

  function applyBounds(force = false) {
    if (!map) return;
    const b = targetBounds();
    if (!b) return;
    // A flex/grid parent may not have laid out the map host yet. Fitting to a
    // 0x0 container computes a world-scale zoom that never recovers, which is
    // why the workspace map sometimes opens at world view with no raster.
    const cw = container?.clientWidth ?? 0;
    const ch = container?.clientHeight ?? 0;
    if (!cw || !ch) {
      requestAnimationFrame(() => { if (map && ready) applyBounds(force); });
      return;
    }
    const key = b.join(',');
    const sizeKey = `${cw}x${ch}`;
    if (!force && key === boundsApplied && sizeKey === lastFitSize) return;
    boundsApplied = key;
    lastFitSize = sizeKey;
    map.fitBounds([[b[0], b[1]], [b[2], b[3]]], { padding: 40, duration: 0 });
    // Tiles are served reprojected to EPSG:3857, so no `bounds` is set on the
    // raster source: MapLibre must place each tile at its real XYZ footprint.
    // A `bounds` here would stretch the georeferenced tiles and misalign them
    // with the EPSG:4326 field polygons again.
    if (map.getLayer('overlay') && map.getLayer('field-fill')) {
      map.moveLayer('overlay', 'field-fill');
    }
    syncBaseline();
  }

  function tileTemplate(lyr: string, d: string): string {
    if (!d) return BLANK_TILE;
    return `/api/tiles/${lyr}/${d}/{z}/{x}/{y}.png${qaMode ? `?qa_mode=${encodeURIComponent(qaMode)}` : ''}`;
  }

  /** Second raster layer for before/after NDVI comparison (workspace route). */
  let baselineAdded = false;
  function syncBaseline() {
    if (!map || !baselineDate) return;
    const tiles = [tileTemplate(baselineLayer, baselineDate)];
    const src: any = map.getSource('baseline');
    if (!src) {
      map.addSource('baseline', {
        type: 'raster',
        tiles,
        tileSize: 256,
        minzoom: 8,
        maxzoom: 16
      });
      const before = map.getLayer('overlay') ? 'overlay' : map.getLayer('field-fill') ? 'field-fill' : undefined;
      map.addLayer({
        id: 'baseline',
        type: 'raster',
        source: 'baseline',
        paint: { 'raster-opacity': 0.55, 'raster-fade-duration': 150 }
      }, before);
      baselineAdded = true;
    } else {
      src.setTiles(tiles);
    }
  }

  /** Remove the comparison layer when the route turns comparison off. */
  function clearBaseline() {
    if (!map || baselineAdded === false) return;
    if (map.getLayer('baseline')) map.removeLayer('baseline');
    if (map.getSource('baseline')) map.removeSource('baseline');
    baselineAdded = false;
  }

  onMount(async () => {
    const maplibregl = (await import('maplibre-gl')).default;
    await import('maplibre-gl/dist/maplibre-gl.css');

    const view = initialView();
    map = new maplibregl.Map({
      container,
      style: {
        version: 8,
        sources: {
          basemap: {
            type: 'raster',
            tiles: ['https://tile.openstreetmap.org/{z}/{x}/{y}.png'],
            tileSize: 256,
            attribution: '© OpenStreetMap contributors',
            maxzoom: 19
          },
          overlay: {
            type: 'raster',
            tiles: [tileTemplate(layer, date)],
            tileSize: 256,
            minzoom: 8,
            maxzoom: 16
          },
          fields: { type: 'geojson', data: { type: 'FeatureCollection', features: [] } },
          anomalies: { type: 'geojson', data: { type: 'FeatureCollection', features: [] } },
          selectedPixelsSrc: { type: 'geojson', data: { type: 'FeatureCollection', features: [] } },
          inspectedPixelSrc: { type: 'geojson', data: { type: 'FeatureCollection', features: [] } }
        },
        layers: [
          { id: 'background', type: 'background', paint: { 'background-color': '#0a0f14' } },
          {
            id: 'basemap',
            type: 'raster',
            source: 'basemap',
            paint: {
              'raster-opacity': 0.55,
              'raster-brightness-max': 0.42,
              'raster-saturation': -0.65,
              'raster-contrast': 0.15
            }
          },
          {
            id: 'overlay',
            type: 'raster',
            source: 'overlay',
            paint: { 'raster-opacity': 0.92, 'raster-fade-duration': 150 }
          },
          { id: 'field-fill', type: 'fill', source: 'fields', paint: { 'fill-color': '#35d0a5', 'fill-opacity': 0.06 } },
          {
            id: 'field-line',
            type: 'line',
            source: 'fields',
            paint: { 'line-color': '#35d0a5', 'line-width': 1.4, 'line-opacity': 0.85 }
          },
          {
            id: 'anomaly-fill',
            type: 'fill',
            source: 'anomalies',
            paint: {
              'fill-color': ['match', ['get', 'anomaly_type'],
                'spectral_anomaly', TYPE_COLORS.spectral_anomaly,
                'ndvi_trend_deviation', TYPE_COLORS.ndvi_trend_deviation,
                'temporal_growth_anomaly', TYPE_COLORS.temporal_growth_anomaly,
                'spatial_anomaly', TYPE_COLORS.spatial_anomaly,
                'persistent_anomaly', TYPE_COLORS.persistent_anomaly,
                '#94a3b8'],
              'fill-opacity': 0.28
            }
          },
          {
            id: 'anomaly-line',
            type: 'line',
            source: 'anomalies',
            paint: {
              'line-color': ['match', ['get', 'anomaly_type'],
                'spectral_anomaly', TYPE_COLORS.spectral_anomaly,
                'ndvi_trend_deviation', TYPE_COLORS.ndvi_trend_deviation,
                'temporal_growth_anomaly', TYPE_COLORS.temporal_growth_anomaly,
                'spatial_anomaly', TYPE_COLORS.spatial_anomaly,
                'persistent_anomaly', TYPE_COLORS.persistent_anomaly,
                '#94a3b8'],
              'line-width': 1.8
            }
          },
          {
            id: 'selected-pixels-circle',
            type: 'circle',
            source: 'selectedPixelsSrc',
            paint: {
              'circle-radius': 6,
              'circle-color': '#f59e0b',
              'circle-stroke-width': 2,
              'circle-stroke-color': '#ffffff'
            }
          },
          {
            id: 'inspected-pixel-pulse',
            type: 'circle',
            source: 'inspectedPixelSrc',
            paint: {
              'circle-radius': 11,
              'circle-color': '#06b6d4',
              'circle-opacity': 0.4,
              'circle-stroke-width': 2.5,
              'circle-stroke-color': '#22d3ee'
            }
          },
          {
            id: 'inspected-pixel-dot',
            type: 'circle',
            source: 'inspectedPixelSrc',
            paint: {
              'circle-radius': 4.5,
              'circle-color': '#0891b2',
              'circle-stroke-width': 1.5,
              'circle-stroke-color': '#ffffff'
            }
          }
        ]
      },
      center: view.center,
      zoom: view.zoom,
      attributionControl: { compact: true },
      ...(Object.keys(mapLocale).length ? { locale: mapLocale } : {})
    });

    // Controls stay on the visual top-right/bottom-left in both directions:
    // MapLibre canvas is LTR by spec, so these literals are CSS positions of
    // the map chrome, not translated layout.
    map.addControl(new maplibregl.NavigationControl({ visualizePitch: false }), 'top-right');
    map.addControl(new maplibregl.ScaleControl({ maxWidth: 120 }), 'bottom-left');

    map.on('load', () => {
      ready = true;
      applyBounds(true);
      syncAll();
      dispatch('ready', { hasBounds: targetBounds() !== null });
    });

    // If the host was laid out after the first fit (or its size changed),
    // re-frame instead of leaving the camera at a world-scale zoom.
    map.on('resize', () => {
      if (ready && targetBounds()) applyBounds();
    });

    map.on('error', (e: any) => {
      // Basemap/OSM failures must never hide the data overlay, and their raw
      // browser text is not translated (see the change's non-goals). Report a
      // stable code + source; the route maps it to a localized sentence.
      dispatch('mapError', {
        code: e?.error?.status >= 400 ? 'http_error' : 'unavailable',
        source: e?.sourceId || 'map',
        detail: e?.error?.message ? String(e.error.message) : ''
      });
    });

    map.on('click', 'field-fill', (e: any) => {
      if (e.features?.length) {
        const id = e.features[0].properties.id;
        dispatch('selectField', id);
      }
    });
    map.on('mouseenter', 'field-fill', () => (map.getCanvas().style.cursor = 'pointer'));
    map.on('mouseleave', 'field-fill', () => (map.getCanvas().style.cursor = ''));

    map.on('click', (e: any) => {
      const point = { lon: e.lngLat.lng, lat: e.lngLat.lat };
      if (batchMode || e?.originalEvent?.shiftKey) {
        dispatch('addBatchPixel', point);
      } else {
        dispatch('inspect', point);
      }
    });
    map.on('mousemove', 'anomaly-fill', (e: any) => {
      if (e.features?.length) {
        const p = e.features[0].properties;
        dispatch('hoverAnomaly', p);
        map.getCanvas().style.cursor = 'pointer';
      }
    });
    map.on('mouseleave', 'anomaly-fill', () => {
      dispatch('hoverAnomaly', null);
      map.getCanvas().style.cursor = '';
    });
    map.on('click', 'anomaly-fill', (e: any) => {
      if (e.features?.length) dispatch('selectAnomaly', e.features[0].properties);
    });
  });

  let lastTileKey = '';

  function syncAll() {
    if (!map || !ready) return;
    const key = `${layer}|${date}|${qaMode}`;
    if (key !== lastTileKey) {
      lastTileKey = key;
      const src: any = map.getSource('overlay');
      if (src && layer) {
        src.setTiles([tileTemplate(layer, date)]);
      }
    }
    const f: any = map.getSource('fields');
    if (f && fieldsGeo) f.setData(fieldsGeo);
    const a: any = map.getSource('anomalies');
    if (a && anomaliesGeo) a.setData(anomaliesGeo);
    const sp: any = map.getSource('selectedPixelsSrc');
    if (sp) {
      sp.setData({
        type: 'FeatureCollection',
        features: (selectedPixels || []).map((p, idx) => ({
          type: 'Feature',
          properties: { idx },
          geometry: { type: 'Point', coordinates: [p.lon, p.lat] }
        }))
      });
    }
    const ip: any = map.getSource('inspectedPixelSrc');
    if (ip) {
      ip.setData({
        type: 'FeatureCollection',
        features: inspectedPixel && Number.isFinite(inspectedPixel.lon) && Number.isFinite(inspectedPixel.lat)
          ? [{
              type: 'Feature',
              properties: {},
              geometry: { type: 'Point', coordinates: [inspectedPixel.lon, inspectedPixel.lat] }
            }]
          : []
      });
    }
    for (const id of ['field-fill', 'field-line']) {
      if (map.getLayer(id)) {
        map.setLayoutProperty(id, 'visibility', $fieldBoundariesVisible ? 'visible' : 'none');
      }
    }
    // highlight selected field
    if (map.getLayer('field-line')) {
      map.setPaintProperty('field-line', 'line-color', [
        'case', ['==', ['get', 'id'], selectedField || ''], '#ffffff', '#35d0a5'
      ]);
      map.setPaintProperty('field-fill', 'fill-color', [
        'case', ['==', ['get', 'id'], selectedField || ''], '#35d0a5', '#35d0a5'
      ]);
      map.setPaintProperty('field-fill', 'fill-opacity', [
        'case', ['==', ['get', 'id'], selectedField || ''], 0.16, 0.06
      ]);
    }
  }

  $: if (map && ready) syncAll(), date, layer, qaMode, fieldsGeo, anomaliesGeo, selectedField, selectedPixels, inspectedPixel, $fieldBoundariesVisible;

  // Re-frame when the scene extent arrives (async metadata load) or changes.
  $: if (map && ready && (sceneBounds || fieldsGeo || anomaliesGeo)) applyBounds();
  $: if (map && ready) (baselineDate ? syncBaseline() : clearBaseline());

  onDestroy(() => {
    map?.remove();
    map = null;
  });

  export function getMap() {
    return map;
  }
</script>

<div class="map-shell absolute inset-0 rounded-lg overflow-hidden">
  <div bind:this={container} class="map-host absolute inset-0"></div>
  <button
    type="button"
    class="field-boundary-toggle absolute bottom-12 end-3 z-10 rounded border border-border bg-panel/95 px-3 py-2 text-xs text-txt shadow-lg hover:border-accent focus:outline-none focus:ring-2 focus:ring-accent"
    dir={$locale === 'fa' ? 'rtl' : 'ltr'}
    aria-pressed={$fieldBoundariesVisible}
    aria-label={$fieldBoundariesVisible ? $t('map.hideFieldBoundaries') : $t('map.showFieldBoundaries')}
    title={$fieldBoundariesVisible ? $t('map.hideFieldBoundaries') : $t('map.showFieldBoundaries')}
    on:click={() => fieldBoundariesVisible.update((visible) => !visible)}
  >
    {$fieldBoundariesVisible ? $t('map.hideFieldBoundaries') : $t('map.showFieldBoundaries')}
  </button>
</div>

<style>
  /* maplibre-gl.css sets .maplibregl-map { position: relative } — beat it */
  :global(.map-host.maplibregl-map) {
    position: absolute !important;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
  }
  :global(.maplibregl-ctrl-attrib) {
    background: rgba(7, 11, 16, 0.75) !important;
    color: #8296aa !important;
    font-size: 9px !important;
  }
  :global(.maplibregl-ctrl-attrib a) { color: #8296aa !important; }
</style>