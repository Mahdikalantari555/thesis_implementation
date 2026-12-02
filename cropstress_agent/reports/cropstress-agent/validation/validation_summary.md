# Dataset validation summary

- Generated: `2026-12-02T13:37:33Z` · tool `validate_real_dataset.py` v1.1.0
- Dataset: `/home/mahdi/RS/Thesis/Data/Processed/cropstress_scenes` · id: `None` · kind: **real** · product: `landsat_c2_level2`
- Dates checked: 5 (`['2013-03-30', '2013-04-23', '2013-05-18', '2013-05-25', '2013-06-03']`)
- Reproducibility: seed `42` · git `357e75f71f5d2b4675d34f80f1b6631c0a60812e` · n `5000` (pixels sampled for windowed-versus-full export equality on the first checked date) · wall time `3.38` s
- Argv: `['scripts/validate_real_dataset.py', '--root', '/home/mahdi/RS/Thesis/Data/Processed/cropstress_scenes', '--product', 'landsat_c2_level2', '--dates', '30', '--seed', '42', '--out', 'reports/cropstress-agent/validation']`
- Status: **FAIL** — 51 pass / 35 warn / 1 fail
- Performance: 3.38 s total, peak RAM 197.2 MB (Linux-7.3.6-300.fc45.x86_64-x86_64-with-glibc2.44, Python 3.11.18)

> SOFTWARE VALIDATION ONLY. These checks verify that the platform reads, calibrates, masks, aggregates and exports this dataset correctly. Passing them is NOT scientific validation of crop-stress results; scientific conclusions require expert review of real observations.

## Stage timings

| stage | seconds |
|---|---|
| discovery | 0.557 |
| alignment | 0.07 |
| calibration | 0.622 |
| qa | 0.259 |
| indices | 0.763 |
| field_aggregation | 0.594 |
| pixel_roundtrip | 0.008 |
| export_correctness | 0.206 |

## Failures (verbatim)

- **qa_valid_fraction** (2013-04-23): 2013-04-23: QA convention 'landsat_c2_qa_pixel' masks 100% of pixels — convention/config mismatch suspected

## Warnings

- calibration_problem_recorded (2013-03-30): 2013-03-30/blue: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-03-30): 2013-03-30/green: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-03-30): 2013-03-30/red: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-03-30): 2013-03-30/nir: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-03-30): 2013-03-30/swir1: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-03-30): 2013-03-30/swir2: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-03-30): 2013-03-30/lst: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-04-23): 2013-04-23/blue: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-04-23): 2013-04-23/green: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-04-23): 2013-04-23/red: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-04-23): 2013-04-23/nir: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-04-23): 2013-04-23/swir1: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-04-23): 2013-04-23/swir2: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-04-23): 2013-04-23/lst: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-05-18): 2013-05-18/blue: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-05-18): 2013-05-18/green: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-05-18): 2013-05-18/red: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-05-18): 2013-05-18/nir: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-05-18): 2013-05-18/swir1: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-05-18): 2013-05-18/swir2: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-05-18): 2013-05-18/lst: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-05-25): 2013-05-25/blue: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-05-25): 2013-05-25/green: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-05-25): 2013-05-25/red: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-05-25): 2013-05-25/nir: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-05-25): 2013-05-25/swir1: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-05-25): 2013-05-25/swir2: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-05-25): 2013-05-25/lst: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-06-03): 2013-06-03/blue: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-06-03): 2013-06-03/green: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-06-03): 2013-06-03/red: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-06-03): 2013-06-03/nir: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-06-03): 2013-06-03/swir1: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-06-03): 2013-06-03/swir2: scale_offset_not_applied_float_source_double_scaling_guard
- calibration_problem_recorded (2013-06-03): 2013-06-03/lst: scale_offset_not_applied_float_source_double_scaling_guard

## Checks

| id | status | date | detail |
|---|---|---|---|
| scene_discovery | pass |  | 5 scene(s) discovered: ['2013-03-30', '2013-04-23', '2013-05-18', '2013-05-25', '2013-06-03'] |
| field_discovery | pass |  | 490 field polygon(s) |
| grid_alignment | pass | 2013-03-30 | {'aligned': True, 'checked_bands': ['blue', 'green', 'nir', 'qa', 'red', 'swir1', 'swir2', 'lst'], 'problems': []} |
| grid_alignment | pass | 2013-04-23 | {'aligned': True, 'checked_bands': ['blue', 'green', 'nir', 'qa', 'red', 'swir1', 'swir2', 'lst'], 'problems': []} |
| grid_alignment | pass | 2013-05-18 | {'aligned': True, 'checked_bands': ['blue', 'green', 'nir', 'qa', 'red', 'swir1', 'swir2', 'lst'], 'problems': []} |
| grid_alignment | pass | 2013-05-25 | {'aligned': True, 'checked_bands': ['blue', 'green', 'nir', 'qa', 'red', 'swir1', 'swir2', 'lst'], 'problems': []} |
| grid_alignment | pass | 2013-06-03 | {'aligned': True, 'checked_bands': ['blue', 'green', 'nir', 'qa', 'red', 'swir1', 'swir2', 'lst'], 'problems': []} |
| calibration_problem_recorded | warn | 2013-03-30 | 2013-03-30/blue: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-03-30 | 2013-03-30/green: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-03-30 | 2013-03-30/red: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-03-30 | 2013-03-30/nir: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-03-30 | 2013-03-30/swir1: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-03-30 | 2013-03-30/swir2: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-03-30 | 2013-03-30/lst: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-04-23 | 2013-04-23/blue: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-04-23 | 2013-04-23/green: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-04-23 | 2013-04-23/red: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-04-23 | 2013-04-23/nir: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-04-23 | 2013-04-23/swir1: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-04-23 | 2013-04-23/swir2: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-04-23 | 2013-04-23/lst: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-05-18 | 2013-05-18/blue: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-05-18 | 2013-05-18/green: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-05-18 | 2013-05-18/red: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-05-18 | 2013-05-18/nir: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-05-18 | 2013-05-18/swir1: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-05-18 | 2013-05-18/swir2: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-05-18 | 2013-05-18/lst: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-05-25 | 2013-05-25/blue: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-05-25 | 2013-05-25/green: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-05-25 | 2013-05-25/red: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-05-25 | 2013-05-25/nir: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-05-25 | 2013-05-25/swir1: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-05-25 | 2013-05-25/swir2: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-05-25 | 2013-05-25/lst: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-06-03 | 2013-06-03/blue: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-06-03 | 2013-06-03/green: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-06-03 | 2013-06-03/red: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-06-03 | 2013-06-03/nir: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-06-03 | 2013-06-03/swir1: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-06-03 | 2013-06-03/swir2: scale_offset_not_applied_float_source_double_scaling_guard |
| calibration_problem_recorded | warn | 2013-06-03 | 2013-06-03/lst: scale_offset_not_applied_float_source_double_scaling_guard |
| qa_valid_fraction | pass | 2013-03-30 | 2013-03-30: 100.00% valid pixels (convention 'landsat_c2_qa_pixel') |
| qa_bitwise_consistency | pass | 2013-03-30 | 2013-03-30: provider mask == decode_qa_pixel-based mask |
| qa_valid_fraction | fail | 2013-04-23 | 2013-04-23: QA convention 'landsat_c2_qa_pixel' masks 100% of pixels — convention/config mismatch suspected |
| qa_bitwise_consistency | pass | 2013-04-23 | 2013-04-23: provider mask == decode_qa_pixel-based mask |
| qa_valid_fraction | pass | 2013-05-18 | 2013-05-18: 100.00% valid pixels (convention 'landsat_c2_qa_pixel') |
| qa_bitwise_consistency | pass | 2013-05-18 | 2013-05-18: provider mask == decode_qa_pixel-based mask |
| qa_valid_fraction | pass | 2013-05-25 | 2013-05-25: 95.58% valid pixels (convention 'landsat_c2_qa_pixel') |
| qa_bitwise_consistency | pass | 2013-05-25 | 2013-05-25: provider mask == decode_qa_pixel-based mask |
| qa_valid_fraction | pass | 2013-06-03 | 2013-06-03: 100.00% valid pixels (convention 'landsat_c2_qa_pixel') |
| qa_bitwise_consistency | pass | 2013-06-03 | 2013-06-03: provider mask == decode_qa_pixel-based mask |
| index_values | pass | 2013-03-30 | 2013-03-30/ndvi: n=234112, nan=0, raw_min=-0.2928171092967806, raw_max=0.6813212684504679, valid_range=(-1.0, 1.0), clipped=0, preclip_out_of_range_fraction=... |
| index_values | pass | 2013-03-30 | 2013-03-30/savi: n=234112, nan=0, raw_min=-0.14518719982238304, raw_max=0.5050305016844215, valid_range=(-1.5, 1.5), clipped=0, preclip_out_of_range_fraction... |
| index_values | pass | 2013-03-30 | 2013-03-30/ndmi: n=234112, nan=0, raw_min=-0.23472711560194115, raw_max=0.3899924566255971, valid_range=(-1.0, 1.0), clipped=0, preclip_out_of_range_fraction... |
| index_values | pass | 2013-03-30 | 2013-03-30/ndwi: n=234112, nan=0, raw_min=-0.6607518401682438, raw_max=0.29487684116757473, valid_range=(-1.0, 1.0), clipped=0, preclip_out_of_range_fraction... |
| index_values | pass | 2013-03-30 | 2013-03-30/evi: n=234112, nan=0, raw_min=-0.12593880321512635, raw_max=0.5332170143019538, valid_range=(-2.0, 3.0), clipped=0, preclip_out_of_range_fraction=... |
| index_values | pass | 2013-03-30 | 2013-03-30/msi: n=234112, nan=0, raw_min=0.43885672937771353, raw_max=1.6134468380820015, valid_range=(0.0, 15.0), clipped=0, preclip_out_of_range_fraction=0... |
| index_values | pass | 2013-04-23 | 2013-04-23/ndvi: n=234112, nan=234112, raw_min=None, raw_max=None, valid_range=(-1.0, 1.0), clipped=0, preclip_out_of_range_fraction=0.000000 |
| index_values | pass | 2013-04-23 | 2013-04-23/savi: n=234112, nan=234112, raw_min=None, raw_max=None, valid_range=(-1.5, 1.5), clipped=0, preclip_out_of_range_fraction=0.000000 |
| index_values | pass | 2013-04-23 | 2013-04-23/ndmi: n=234112, nan=234112, raw_min=None, raw_max=None, valid_range=(-1.0, 1.0), clipped=0, preclip_out_of_range_fraction=0.000000 |
| index_values | pass | 2013-04-23 | 2013-04-23/ndwi: n=234112, nan=234112, raw_min=None, raw_max=None, valid_range=(-1.0, 1.0), clipped=0, preclip_out_of_range_fraction=0.000000 |
| index_values | pass | 2013-04-23 | 2013-04-23/evi: n=234112, nan=234112, raw_min=None, raw_max=None, valid_range=(-2.0, 3.0), clipped=0, preclip_out_of_range_fraction=0.000000 |
| index_values | pass | 2013-04-23 | 2013-04-23/msi: n=234112, nan=234112, raw_min=None, raw_max=None, valid_range=(0.0, 15.0), clipped=0, preclip_out_of_range_fraction=0.000000 |
| index_values | pass | 2013-05-18 | 2013-05-18/ndvi: n=234112, nan=0, raw_min=-0.5379703322185581, raw_max=0.7323702758376006, valid_range=(-1.0, 1.0), clipped=0, preclip_out_of_range_fraction=... |
| index_values | pass | 2013-05-18 | 2013-05-18/savi: n=234112, nan=0, raw_min=-0.2422896468719495, raw_max=0.5401184897882515, valid_range=(-1.5, 1.5), clipped=0, preclip_out_of_range_fraction=... |
| index_values | pass | 2013-05-18 | 2013-05-18/ndmi: n=234112, nan=0, raw_min=-0.2551107912347058, raw_max=0.6112069277435385, valid_range=(-1.0, 1.0), clipped=0, preclip_out_of_range_fraction=... |
| index_values | pass | 2013-05-18 | 2013-05-18/ndwi: n=234112, nan=0, raw_min=-0.6702389125000655, raw_max=0.47680939499901037, valid_range=(-1.0, 1.0), clipped=0, preclip_out_of_range_fraction... |
| index_values | pass | 2013-05-18 | 2013-05-18/evi: n=234112, nan=0, raw_min=-0.2101830675042696, raw_max=0.5966497270845097, valid_range=(-2.0, 3.0), clipped=0, preclip_out_of_range_fraction=0... |
| index_values | pass | 2013-05-18 | 2013-05-18/msi: n=234112, nan=0, raw_min=0.241305486937645, raw_max=1.68496304747808, valid_range=(0.0, 15.0), clipped=0, preclip_out_of_range_fraction=0.000000 |
| index_values | pass | 2013-05-25 | 2013-05-25/ndvi: n=234112, nan=14009, raw_min=-0.3815038948316454, raw_max=0.8315253169991701, valid_range=(-1.0, 1.0), clipped=0, preclip_out_of_range_fract... |
| index_values | pass | 2013-05-25 | 2013-05-25/savi: n=234112, nan=14009, raw_min=-0.1531417153128627, raw_max=0.6382933533843398, valid_range=(-1.5, 1.5), clipped=0, preclip_out_of_range_fract... |
| index_values | pass | 2013-05-25 | 2013-05-25/ndmi: n=234112, nan=14009, raw_min=-0.2919437809875738, raw_max=0.5906984177720953, valid_range=(-1.0, 1.0), clipped=0, preclip_out_of_range_fract... |
| index_values | pass | 2013-05-25 | 2013-05-25/ndwi: n=234112, nan=14009, raw_min=-0.7397980946964311, raw_max=0.46540657179536205, valid_range=(-1.0, 1.0), clipped=0, preclip_out_of_range_frac... |
| index_values | pass | 2013-05-25 | 2013-05-25/evi: n=234112, nan=14009, raw_min=-0.17278874095458777, raw_max=0.7308433801621637, valid_range=(-2.0, 3.0), clipped=0, preclip_out_of_range_fract... |
| index_values | pass | 2013-05-25 | 2013-05-25/msi: n=234112, nan=14009, raw_min=0.257309353963629, raw_max=1.8246344658755134, valid_range=(0.0, 15.0), clipped=0, preclip_out_of_range_fraction... |
| index_values | pass | 2013-06-03 | 2013-06-03/ndvi: n=234112, nan=0, raw_min=-0.0490411808151973, raw_max=0.5286941210291792, valid_range=(-1.0, 1.0), clipped=0, preclip_out_of_range_fraction=... |
| index_values | pass | 2013-06-03 | 2013-06-03/savi: n=234112, nan=0, raw_min=-0.04166928601312354, raw_max=0.4177472173847202, valid_range=(-1.5, 1.5), clipped=0, preclip_out_of_range_fraction... |
| index_values | pass | 2013-06-03 | 2013-06-03/ndmi: n=234112, nan=0, raw_min=-0.06855853543614754, raw_max=0.3266647435347684, valid_range=(-1.0, 1.0), clipped=0, preclip_out_of_range_fraction... |
| index_values | pass | 2013-06-03 | 2013-06-03/ndwi: n=234112, nan=0, raw_min=-0.5172241615286193, raw_max=-0.0018182184684229846, valid_range=(-1.0, 1.0), clipped=0, preclip_out_of_range_fract... |
| index_values | pass | 2013-06-03 | 2013-06-03/evi: n=234112, nan=0, raw_min=-0.04437858552305789, raw_max=0.4478936440961756, valid_range=(-2.0, 3.0), clipped=0, preclip_out_of_range_fraction=... |
| index_values | pass | 2013-06-03 | 2013-06-03/msi: n=234112, nan=0, raw_min=0.5075398737673511, raw_max=1.147209541435328, valid_range=(0.0, 15.0), clipped=0, preclip_out_of_range_fraction=0.0... |
| index_registry | pass |  | registry version 2.0.0 |
| field_aggregation_summary | pass | 2013-03-30 | 2013-03-30: aggregated 490/490 fields (valid pixels only) |
| pixel_roundtrip | pass |  | 75 pixel(s): row/col -> lon/lat -> row/col round-trip exact; vectorized path agrees; centers follow the true affine transform |
| export_windowed_reads | pass | 2013-03-30 | 2013-03-30: 5000 sampled pixels; chunked windowed reads are bit-identical to full-array reads for red/nir |
