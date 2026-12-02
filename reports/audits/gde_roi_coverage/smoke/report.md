# ROI coverage audit

- data_source: `gde`
- root: `/home/mahdi/RS/Thesis/Data/Processed/cropstress_scenes`
- ROI: `/home/mahdi/RS/Thesis/Data/RoI/Extent.geojson` (sha256 `660eb13e58e2…`)
- date range: 2013-01-01 … open
- scenes discovered: 5
- scenes in range: 5
- scenes intersecting ROI: 3
- scenes with cloud-free ROI pixels: 2
- total ROI pixels inspected: 473070
- total cloud-free ROI pixels: 315380
- overall clear fraction: 0.6666666666666666
- unmaskable scenes: 0
- absence_reason: None
- wall time: 0.141 s
- git SHA: 610acc7
- QA rule: Landsat C2 QA_PIXEL bits 0-5 all clear (fill=0, dilated_cloud=0, cirrus=0, cloud=0, cloud_shadow=0, snow=0); water bit 7 remains valid; NaN/invalid QA counted as invalid; confidence bits 8-13 diagnostic only

Generated from `summary.json`; no value in this file was entered by hand.
