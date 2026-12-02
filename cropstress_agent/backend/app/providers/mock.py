"""MockGeoDataProvider — deterministic synthetic demo dataset.

Wraps :class:`GeoDataEngineAdapter` over the generated ``demo_data/`` tree
(the same physical layout the real GeoData Engine will provide) and adds
synthetic-dataset semantics: manifest-driven quality flags, explicit
``synthetic=True`` labelling and the catalogue of injected anomalies used by
tests and documentation (never exposed to the agent's detection tools).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .base import ProviderError, Window
from .geodataengine import GeoDataEngineAdapter
from .models import FieldInfo, ProviderInfo, SceneMetadata

DEFAULT_DEMO_ROOT = Path(__file__).resolve().parents[3] / "demo_data"


class MockGeoDataProvider(GeoDataEngineAdapter):
    name = "mock"
    is_synthetic = True

    def __init__(self, root: Optional[Path | str] = None, manifest: Optional[dict] = None):
        root_path = Path(root) if root else DEFAULT_DEMO_ROOT
        if manifest is None:
            manifest_path = root_path / "manifest.json"
            if not manifest_path.exists():
                raise ProviderError(
                    f"Demo dataset not found at {root_path} (manifest.json missing). "
                    "Run: python -m app.demo.generate"
                )
            try:
                with open(manifest_path, "r", encoding="utf-8") as fh:
                    manifest = json.load(fh)
            except (OSError, json.JSONDecodeError) as exc:
                raise ProviderError(f"Failed to read demo manifest: {exc}") from exc

        fields_path = root_path / manifest.get("fields_file", "fields.geojson")
        super().__init__(
            root=root_path,
            fields_path=fields_path,
            manifest=manifest,
            synthetic=True,
            scene_subdir=manifest.get("scene_subdir", "scenes"),
            # The demo generator writes a categorical QA band (0 clear,
            # 1 cloud, 2 missing, 3 water/road) — never Landsat bit rules.
            qa_convention=str(manifest.get("qa_convention", "demo_categorical")),
            product=manifest.get("product"),
        )
        self.manifest = manifest

    # ------------------------------------------------------------------ #
    def list_scenes(self) -> List[SceneMetadata]:
        scenes = super().list_scenes()
        # Stable chronological order even if the manifest disagrees.
        return sorted(scenes, key=lambda s: s.date)

    def get_field(self, field_id: str) -> FieldInfo:
        for f in self.list_fields():
            if f.id == field_id:
                return f
        known = [f.id for f in self.list_fields()]
        raise KeyError(f"Unknown field id '{field_id}'. Known fields: {known}")

    @property
    def synthetic_injections(self) -> List[Dict[str, Any]]:
        """Catalogue of anomalies injected into the synthetic scenes.

        Used by tests/docs to verify the detector — deliberately NOT part of
        the GeoDataProvider contract used by agent tools.
        """
        return list(self.manifest.get("synthetic_injections", []))

    @property
    def dataset_id(self) -> str:
        return str(self.manifest.get("dataset_id", "cropstress-synthetic-demo"))

    @property
    def seed(self) -> int:
        return int(self.manifest.get("seed", 42))

    def provider_info(self) -> ProviderInfo:
        info = super().provider_info()
        info.description = (
            f"SYNTHETIC demonstration dataset '{self.dataset_id}' "
            f"(seed={self.seed}) — not real crop stress observations."
        )
        return info
