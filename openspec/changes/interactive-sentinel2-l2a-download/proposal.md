# Proposal: Interactive Sentinel-2 L2A Download

## Why

The thesis data workflow needs Sentinel-2 L2A acquisitions selected using pixel-level quality over the actual ROI. STAC scene-level cloud metadata is too coarse to decide whether an acquisition is usable for a small agricultural ROI. The legacy `data/Scripts/download_sentinel2_pc.py` checks coverage using the blue band after beginning the download; it does not provide an SCL-based pre-download shortlist.

## What Changes

- Add a terminal-interactive downloader under `scripts/`, using GeoDataEngine's `SentinelPlanetaryComputerFetcher`.
- Search the Planetary Computer `sentinel-2-l2a` collection and retain only scene footprints covering the complete ROI.
- Before downloading reflectance, read only the SCL COG window intersecting the ROI and calculate pixel-level cloud, nodata, and defective-pixel fractions.
- Present qualifying scene dates/tiles with measured SCL cloud fraction and STAC cloud metadata for context.
- Let the user select row numbers, ranges, dates, or all qualifying scenes, then explicitly confirm download.
- Save screening and download manifests with per-scene outcomes.

## Non-Goals

- No changes to GeoDataEngine itself or its download semantics.
- No changes to HLS QA policy.
- No automatic selection or download without interactive confirmation.
- No claim that SCL cloud screening validates agronomic suitability.
