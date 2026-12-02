<script lang="ts">
  import { onMount, onDestroy, createEventDispatcher } from 'svelte';
  const dispatch = createEventDispatcher();
  export let date = '';
  export let layer = 'ndvi';
  export let fieldsGeo: any = null;
  export let anomaliesGeo: any = null;
  export let sceneBounds: [number, number, number, number] | null = null;
  export let selectedField: string | null = null;

  let container: HTMLDivElement;
  let map: any = null;
  let ready = false;

  const TYPE_COLORS: Record<string, string> = {
    spectral_anomaly: '#fbbf24',
    temporal_growth_anomaly: '#f472b6',
    spatial_anomaly: '#a78bfa',
    persistent_anomaly: '#fb7185',
    uncertain_observation: '#94a3b8'
  };

  onMount(async () => {
    const maplibregl = (await import('maplibre-gl')).default;
    await import('maplibre-gl/dist/maplibre-gl.css');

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
            tiles: [`/api/tiles/${layer}/${date}/{z}/{x}/{y}.png`],
            tileSize: 256,
            minzoom: 8,
            maxzoom: 16,
            bounds: sceneBounds || undefined
          },
          fields: { type: 'geojson', data: { type: 'FeatureCollection', features: [] } },
          anomalies: { type: 'geojson', data: { type: 'FeatureCollection', features: [] } }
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
                'temporal_growth_anomaly', TYPE_COLORS.temporal_growth_anomaly,
                'spatial_anomaly', TYPE_COLORS.spatial_anomaly,
                'persistent_anomaly', TYPE_COLORS.persistent_anomaly,
                '#94a3b8'],
              'line-width': 1.8
            }
          }
        ]
      },
      center: [8.51, 50.98],
      zoom: 10.6,
      attributionControl: { compact: true }
    });

    map.addControl(new maplibregl.NavigationControl({ visualizePitch: false }), 'top-right');
    map.addControl(new maplibregl.ScaleControl({ maxWidth: 120 }), 'bottom-left');

    map.on('load', () => {
      ready = true;
      if (sceneBounds) map.fitBounds([[sceneBounds[0], sceneBounds[1]], [sceneBounds[2], sceneBounds[3]]], { padding: 40 });
      syncAll();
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
      dispatch('inspect', { lon: e.lngLat.lng, lat: e.lngLat.lat });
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
    const key = `${layer}|${date}`;
    if (key !== lastTileKey) {
      lastTileKey = key;
      const src: any = map.getSource('overlay');
      if (src && date && layer) src.setTiles([`/api/tiles/${layer}/${date}/{z}/{x}/{y}.png`]);
    }
    const f: any = map.getSource('fields');
    if (f && fieldsGeo) f.setData(fieldsGeo);
    const a: any = map.getSource('anomalies');
    if (a && anomaliesGeo) a.setData(anomaliesGeo);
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

  $: if (map && ready) syncAll(), date, layer, fieldsGeo, anomaliesGeo, selectedField;

  $: if (map && ready && sceneBounds) {
    // no-op placeholder to satisfy lints
  }

  onDestroy(() => {
    map?.remove();
    map = null;
  });

  export function getMap() {
    return map;
  }
</script>

<div bind:this={container} class="map-host absolute inset-0 rounded-lg overflow-hidden"></div>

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
