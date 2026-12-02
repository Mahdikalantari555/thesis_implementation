# GDE / Planetary Computer HLS date audit

- ROI: `/home/mahdi/RS/Thesis/Data/RoI/Extent.geojson` (sha256 `660eb13e58e2c06fdad0ff24464e33f3c2f199e748c99a0efd8b3a8cd7f420ff`)
- Range: 2015-01-01 … 2026-12-02
- Cloud rule: GDE `HlsFmaskMasker` on ROI-clipped Fmask ≤ 20 %, footprint covers ROI, Fmask nodata = 0
- GDE MPC items: L30 1032, S30 1427
- Full-ROI footprints: L30 512, S30 474
- Scenes measured: 986; errors: 0
- Qualifying scenes: 738; distinct dates: 672
- Median merged gap: 3 d; max gap: 647 d
- Wall time: 773.586 s; git SHA: c790aab

All values are computed from GDE's MPC search and ROI-clipped Fmask reads; no reflectance band was downloaded.
