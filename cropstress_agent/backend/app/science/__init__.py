"""Scientific processing primitives: QA decoding, calibration, indices, spatial.

This package is the single source of truth for scientifically load-bearing
transformations in CropStress Agent (see openspec change
``scientific-validation-expert-review``):

- :mod:`app.science.qa`           — sensor-aware QA conventions + bitwise
  Landsat Collection 2 ``QA_PIXEL`` decoding with configurable masking.
- :mod:`app.science.calibration`  — explicit scale/offset handling with a
  double-scaling guard, NoData-first semantics, unit-aware range validation.
- :mod:`app.science.indices`      — versioned spectral index registry with
  NaN (never fabricated) missing-data semantics.
- :mod:`app.science.spatial`      — affine-transform pixel geometry (no
  bounding-box interpolation anywhere).
"""

from .qa import (  # noqa: F401
    QA_CONVENTIONS,
    QAMaskConfig,
    decode_qa_pixel,
    default_config,
    resolve_convention,
    summarize_qa,
    valid_mask,
)
from .calibration import (  # noqa: F401
    LANDSAT_C2_SR_OFFSET,
    LANDSAT_C2_SR_SCALE,
    LANDSAT_C2_ST_OFFSET,
    LANDSAT_C2_ST_SCALE,
    CalibrationResult,
    apply_calibration,
    landsat_c2_defaults,
    normalize_unit,
)
from .indices import (  # noqa: F401
    REGISTRY_VERSION,
    IndexDefinition,
    MissingBandError,
    available_indices,
    compute_index,
    compute_index_unclipped,
    index_definitions,
)
from .spatial import (  # noqa: F401
    lonlat_to_pixel,
    pixel_center_xy,
    pixel_centers_xy,
    pixel_to_lonlat,
    to_affine,
    wgs84_bounds,
)
