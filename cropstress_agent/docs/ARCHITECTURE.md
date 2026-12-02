# CropStress Agent — Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│  Frontend  (SvelteKit · TypeScript · Tailwind · MapLibre GL JS)          │
│  Overview │ Discovery Workspace │ Agent Console │ Memory │ History │ Settings │
└────────────────────────────────┬─────────────────────────────────────────┘
                                 │ REST + XYZ tiles (same origin)
┌────────────────────────────────▼─────────────────────────────────────────┐
│  API  (FastAPI)                                                          │
│  /api/health /overview /fields /scenes /tiles/… /inspect /anomalies      │
│  /api/agent/investigate /agent/jobs/{id} /investigations /memory /settings│
└────────────────────────────────┬─────────────────────────────────────────┘
                                 │
        ┌────────────────────────┼───────────────────────────┐
        │                        │                           │
┌───────▼────────┐    ┌──────────▼─────────┐    ┌───────────▼──────────┐
│ Agent          │    │ Detection engine   │    │ Perception           │
│  Planner       │    │  patch features    │    │  evidence bundles    │
│  13 typed tools│───▶│  6 unsupervised    │───▶│  RGB/CIR/NDVI/NDMI/  │
│  Executor      │    │  methods + ranks   │    │  LST/anomaly/ before │
│  Evaluator     │    │  regions+tracklets │    │  -after (PIL)        │
│  Report gen    │    │  persistence/conf  │    │  vision API or       │
└───────┬────────┘    └──────────┬─────────┘    │  local heuristic     │
        │                        │              └───────────┬──────────┘
        │                        │                          │
┌───────▼────────────────────────▼──────────────────────────▼──────────┐
│  Providers (GeoDataProvider ABC)                                      │
│   MockGeoDataProvider  →  demo_data/ manifest.json (synthetic, seeded)│
│   GeoDataEngineAdapter →  future real archive (drop-in)               │
│   windowed lazy reads · band aliases · alignment validation           │
└───────────────────────────────────────────────────────────────────────┘
        │
┌───────▼───────────────────────┐   ┌────────────────────────────────────┐
│ GeoMemory (SQLite)            │   │ LLM (optional, OpenAI/Gemini/      │
│  investigations · trace ·     │   │ OpenRouter) — planning/tool select/│
│  report · memory_records ·    │   │ report polish ONLY. Never sees     │
│  geometry · feedback · kv     │   │ rasters, never fabricates results. │
└───────────────────────────────┘   └────────────────────────────────────┘
```

## Control flow of one investigation

1. **Request** → `Planner` classifies intent (offline keyword planner covering the five
   example intents; an LLM may propose tool order when configured — arguments are then
   validated against real scene dates/field ids and invalid ones are dropped).
2. **Execution controller** (`AgentRunner`) walks the plan with hard limits
   (`MAX_AGENT_STEPS`, no LLM-call dependency offline). Each step:
   pydantic input validation → tool handler → result digest → **trace entry**
   (`kind, tool, args, ok, result, duration_ms, reasoning_summary`).
3. **Observation collector** accumulates the trace; region results are written to
   **GeoMemory** immediately (field, geometry, date, type, score, confidence, sources).
4. **Evidence evaluator** scores coverage of required evidence classes
   (detection / regions / temporal / spatial / visual / memory) → verdict + confidence.
5. **Report generator** assembles the structured report from the *persisted* trace —
   numbers only ever come from local tool results — plus Markdown export.
   Optional LLM polish rewrites narrative text only.
6. Status → `completed`; the UI polls `/api/agent/jobs/{id}` for progress.

## Detection pipeline

```
scene bands (windowed) → 8 px patch grid (median/quantiles, valid/qa/field fractions)
  → per-field robust normalization (median/MAD) for spectral features
  → methods: robust_zscore · isolation_forest · lof · robust_mahalanobis
             temporal_deviation (seasonal-median removed) · spatial_deviation (ring z)
  → percentile ranks → agreement voting (z-gate + spectral agreement, temporal path)
  → connected components → regions (area, score, support, geometry)
  → tracklets across dates (IoU matching) → persistence, trend slope
  → classification: persistent / temporal-growth / spatial / spectral / uncertain
  → confidence = f(method agreement, score, persistence)
  → disk cache keyed on manifest fingerprint
```

Design rules that are load-bearing (do not regress):

- field coverage gate uses a **boolean** field mask (`field_frac ≥ 0.95`) — block-means
  over index-valued masks admit edge/background mixtures;
- spectral methods run on **per-field normalized** features;
- temporal context removes the per-date cross-patch median (seasonal inflation);
- the standalone spatial path is *reported* but not used for flagging (texture FPs);
- flag rule: `z ≥ 4.5 & spectral agreement ≥ 2`, or temporal rank ≥ 0.975 with z-gate.

## Safety properties

| Property | Enforcement |
|---|---|
| No whole-raster LLM uploads | LLM client only receives plan-level text; tools never pass arrays to it |
| No fabricated results | Trace entries are written only by local tool execution; LLM tool args validated against real ids/dates; failures recorded as failures |
| No causal claims | Reports use *hypotheses only* wording; vision output includes limitations; banned-phrase test in suite |
| Synthetic labelling | Overview badge, report disclaimer, evidence bundle `synthetic: true`, footer |
| Credentials | env / `.env` only; `public_dict` redacts keys; settings API rejects unknown keys |
| CPU-only | numpy/scipy/sklearn; MinCovDet capped; windowed reads; no GPU paths |

## Caching & performance

- anomaly regions cached on disk keyed by manifest sha256 (+ warm on startup);
- XYZ tiles: per-tile PNG LRU (384) + per-scene layer PNG LRU (24);
- evidence bundles rendered once, referenced by `bundle_id`;
- investigations run in worker threads (`JobManager`) with progress polling.

## Frontend

SvelteKit SPA (`ssr=false`), dark scientific theme (bg `#070b10`, accent `#35d0a5`),
MapLibre GL with CARTO dark basemap + our XYZ overlay, anomaly colours:
spectral `#fbbf24`, temporal `#f472b6`, spatial `#a78bfa`, persistent `#fb7185`,
uncertain `#94a3b8`. In production the FastAPI app serves `frontend/build/` (SPA fallback);
in development `npm run dev` proxies `/api` → `:8000`.
