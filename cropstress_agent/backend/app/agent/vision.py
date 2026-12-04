"""Visual evidence inspection: optional vision API + local heuristic.

Returns structured observations — patterns, differences, artifacts,
supporting evidence, limitations, confidence — always labelled as
*HYPOTHESES, not ground truth*. The data-provenance wording (synthetic vs
real imagery) follows the evidence bundle's ``synthetic`` flag, which
reflects the actual provider. When no vision API is configured (or a call
fails), a deterministic local heuristic inspects the rendered panels' pixel
statistics instead, with ``source: local_heuristic``.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, Optional

import httpx

from ..config import Settings, load_settings
from ..logging_conf import get_logger
from ..llm import LLMClient, LLMError

logger = get_logger("vision")

TIMEOUT = 60.0

_PROMPT_HEADER_SYNTHETIC = (
    "You are inspecting SYNTHETIC demonstration satellite field imagery "
    "(seeded simulator) for an anomaly investigation."
)
_PROMPT_HEADER_REAL = (
    "You are inspecting REAL satellite field imagery for an anomaly investigation."
)
_PROMPT_BODY = """
Return ONLY a JSON object with exactly these keys:
{
  "patterns": [str, ...],          // visible spatial/spectral patterns
  "differences": [str, ...],       // differences between panels/dates
  "artifacts": [str, ...],         // imaging artifacts (clouds, stripes, edges)
  "evidence": [str, ...],          // objective observations supporting an anomaly
  "limitations": [str, ...],       // what cannot be concluded from the imagery
  "confidence": float              // 0..1 overall confidence in the observations
}
Rules: describe only what is visible.
Never state a cause (disease, water stress, salinity) — offer hypotheses only.
"""


def structured_prompt(synthetic: bool) -> str:
    """Vision prompt whose data-provenance sentence matches the real bundle.

    The synthetic flag comes from the evidence bundle metadata (which
    reflects the provider) — never hardcoded.
    """
    header = _PROMPT_HEADER_SYNTHETIC if synthetic else _PROMPT_HEADER_REAL
    return header + _PROMPT_BODY


# Kept for backwards compatibility with earlier imports (synthetic wording).
STRUCTURED_PROMPT = structured_prompt(True)


class VisionService:
    def __init__(self, settings: Optional[Settings] = None, evidence_dir: Optional[Path] = None):
        self.settings = settings or load_settings()
        self.client = LLMClient(self.settings)
        self.evidence_dir = Path(evidence_dir) if evidence_dir else self.settings.evidence_dir

    @property
    def enabled(self) -> bool:
        return bool(self.settings.vision_enabled and (self.settings.vision_api_key or self.client.api_key))

    # ------------------------------------------------------------------ #

    def inspect_bundle(self, bundle_id: str, question: Optional[str] = None) -> Dict[str, Any]:
        if not bundle_id or "/" in bundle_id or "\\" in bundle_id or ".." in bundle_id:
            return self._empty(f"invalid evidence bundle id: {bundle_id}", "error")
        base_dir = self.evidence_dir.resolve()
        bundle_dir = (self.evidence_dir / bundle_id).resolve()
        try:
            bundle_dir.relative_to(base_dir)
        except ValueError:
            return self._empty(f"invalid evidence bundle path: {bundle_id}", "error")
        meta_path = bundle_dir / "meta.json"
        if not meta_path.exists():
            return self._empty(f"evidence bundle not found: {bundle_id}", "error")
        meta = json.loads(meta_path.read_text())
        if self.enabled:
            try:
                obs = self._inspect_with_api(meta, question)
                if obs.get("source") == "error":
                    raise LLMError((obs.get("limitations") or ["malformed vision JSON"])[0])
                obs["source"] = "vision_api"
                obs["model"] = self.settings.vision_model or self.settings.llm_model
                return obs
            except Exception as exc:  # noqa: BLE001 — graceful degradation
                logger.warning("vision API failed, falling back to heuristic: %s", exc)
                obs = self._inspect_local(meta, question)
                obs["fallback_reason"] = str(exc)[:300]
                return obs
        obs = self._inspect_local(meta, question)
        obs["note"] = "Vision API not configured — local heuristic used (offline mode)."
        return obs

    # ------------------------------------------------------------------ #
    # API path
    # ------------------------------------------------------------------ #

    def _inspect_with_api(self, meta: Dict[str, Any], question: Optional[str]) -> Dict[str, Any]:
        settings = self.settings
        key = settings.vision_api_key or settings.llm_api_key
        provider = (settings.vision_provider or settings.llm_provider or "openai").lower()
        model = settings.vision_model or settings.llm_model
        if not key or not model:
            raise LLMError("vision not configured")

        # encode up to 3 panels
        images = []
        for panel in (meta.get("panels") or [])[:3]:
            p = self.evidence_dir / meta["bundle_id"] / panel["file"]
            if p.exists():
                images.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()
                        },
                    }
                )
        prompt = structured_prompt(bool(meta.get("synthetic", False))) + (
            f"\nQuestion: {question}" if question else ""
        )
        if provider == "gemini":
            parts: list = [{"text": prompt}]
            for img in images:
                b64 = img["image_url"]["url"].split(",", 1)[1]
                parts.append({"inlineData": {"mimeType": "image/png", "data": b64}})
            payload = {
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1200},
            }
            url = (
                (settings.vision_base_url or "https://generativelanguage.googleapis.com/v1beta")
                .rstrip("/")
                + f"/models/{model}:generateContent"
            )
            headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
        else:
            base = (settings.vision_base_url or settings.llm_base_url or "https://api.openai.com/v1").rstrip("/")
            if "openrouter" in base or provider == "openrouter":
                base = base if "chat" in base else "https://openrouter.ai/api/v1"
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": "You analyze satellite imagery evidence."},
                    {"role": "user", "content": [{"type": "text", "text": prompt}] + images},
                ],
                "temperature": 0.1,
                "max_tokens": 1200,
            }
            url = f"{base}/chat/completions"
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

        with httpx.Client(timeout=TIMEOUT) as client:
            r = client.post(url, headers=headers, json=payload)
            r.raise_for_status()
            data = r.json()

        if provider == "gemini":
            cand = (data.get("candidates") or [{}])[0]
            parts2 = (cand.get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts2 if "text" in p)
        else:
            text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""

        parsed = _parse_json(text)
        if not parsed:
            return self._empty("vision API returned unparseable JSON", "error")
        return _normalize(parsed, source="vision_api")

    # ------------------------------------------------------------------ #
    # Local heuristic path (offline)
    # ------------------------------------------------------------------ #

    def _inspect_local(self, meta: Dict[str, Any], question: Optional[str]) -> Dict[str, Any]:
        from PIL import Image
        import numpy as np

        bundle = self.evidence_dir / meta["bundle_id"]
        patterns, differences, artifacts, evidence, limitations = [], [], [], [], []

        stats_by_layer: Dict[str, Dict[str, float]] = {}
        for panel in meta.get("panels") or []:
            p = bundle / panel["file"]
            if not p.exists():
                continue
            img = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
            lum = img.mean(axis=2)
            stats_by_layer[panel["layer"]] = {
                "mean": float(lum.mean()),
                "std": float(lum.std()),
                "p05": float(np.percentile(lum, 5)),
                "p95": float(np.percentile(lum, 95)),
            }

        ndvi_stats = stats_by_layer.get("ndvi")
        anomaly_stats = stats_by_layer.get("anomaly")
        if ndvi_stats:
            spread = ndvi_stats["p95"] - ndvi_stats["p05"]
            if spread > 0.35:
                patterns.append(
                    "NDVI panel shows strong within-scene contrast (vegetation vs bare/background)."
                )
            if ndvi_stats["std"] < 0.08:
                patterns.append("NDVI panel is comparatively uniform — limited within-scene variation.")
        if anomaly_stats:
            # bright pixels in the anomaly render = flagged areas
            p = bundle / next(
                (x["file"] for x in meta.get("panels", []) if x["layer"] == "anomaly"), ""
            )
            if p and p.exists():
                img = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
                bright = float((img.max(axis=2) > 0.45).mean())
                if bright > 0.001:
                    evidence.append(
                        f"Anomaly overlay marks ~{bright * 100:.2f}% of the scene with elevated scores."
                    )
                else:
                    limitations.append("Anomaly overlay shows little elevated area in this crop.")

        if meta.get("compare_date"):
            differences.append(
                f"Before/after panels compare {meta['compare_date']} (left) with {meta['date']} (right)."
            )

        artifacts.append("Panel edges may include field/background boundaries — not imaging artifacts.")
        limitations.extend(
            [
                (
                    "Synthetic demonstration imagery: patterns reflect the simulator, not real satellite physics."
                    if meta.get("synthetic", False)
                    else "Real satellite imagery: patterns reflect observations and processing, not diagnosed crop conditions."
                ),
                "Visual appearance alone cannot identify a cause (disease, water stress, salinity).",
                "Local heuristic inspects pixel statistics only — no semantic scene understanding.",
            ]
        )
        if not stats_by_layer:
            limitations.append("No panels available for inspection.")

        conf = 0.35 if stats_by_layer else 0.1
        return {
            "source": "local_heuristic",
            "patterns": patterns or ["No distinct pattern detected by the local heuristic."],
            "differences": differences,
            "artifacts": artifacts,
            "evidence": evidence,
            "limitations": limitations,
            "confidence": conf,
            "question": question,
            "hypothesis": (
                "Hypothesis only: the flagged area's spectral response deviates from the field's "
                "own distribution; cause is NOT determined."
            ),
        }

    @staticmethod
    def _empty(msg: str, kind: str) -> Dict[str, Any]:
        return {
            "patterns": [], "differences": [], "artifacts": [],
            "evidence": [], "limitations": [msg], "confidence": 0.0,
            "source": kind,
        }


def _parse_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


def _normalize(data: Dict[str, Any], source: str) -> Dict[str, Any]:
    def lst(key: str) -> list:
        v = data.get(key)
        if isinstance(v, list):
            return [str(x) for x in v]
        if isinstance(v, str) and v:
            return [v]
        return []

    try:
        conf = float(data.get("confidence", 0.5))
    except (TypeError, ValueError):
        conf = 0.5
    return {
        "patterns": lst("patterns"),
        "differences": lst("differences"),
        "artifacts": lst("artifacts"),
        "evidence": lst("evidence"),
        "limitations": lst("limitations"),
        "confidence": max(0.0, min(1.0, conf)),
        "source": source,
        "hypothesis": (
            "Hypothesis only: visual interpretations are not ground truth and do not "
            "attribute causes without independent evidence."
        ),
    }
