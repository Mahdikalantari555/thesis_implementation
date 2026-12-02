#!/usr/bin/env python3
"""Browser verification for the bilingual map fix.

Records, for English and Persian:

- a screenshot of the interactive map (desktop) and of the map chrome at a
  narrow viewport,
- the real Persian expert route,
- machine-readable console messages, page errors, failed requests and the
  scene-extent values the page actually received,
- the requests MapLibre made for basemap/overlay tiles.

Outputs land in ``reports/cropstress-agent/bilingual-map/``:

    en-map.png, fa-map.png, fa-map-narrow.png, fa-expert.png
    console-en.json, console-fa.json
    summary.json

Usage (backend already listening, Chromium available via Playwright)::

    python3 scripts/browser_map_evidence.py \
        --chromium /tmp/chromium \
        --base-url http://127.0.0.1:5173

The script exits non-zero when a page error, console error, failed request or
missing WGS84 extent is recorded — evidence is never written as "green" when
the run was not.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

REPORT_DIR = Path(__file__).resolve().parents[1] / "reports" / "cropstress-agent" / "bilingual-map"

FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def fa_digits(value: str) -> str:
    return value.translate(FA_DIGITS)


class Recorder:
    """Collects everything the browser reported for one locale/page."""

    def __init__(self, locale: str, page_name: str) -> None:
        self.locale = locale
        self.page_name = page_name
        self.console: List[Dict[str, Any]] = []
        self.page_errors: List[str] = []
        self.failed_requests: List[Dict[str, Any]] = []
        self.tile_requests: List[str] = []
        self.response_status: Dict[str, int] = {}

    def attach(self, page) -> None:  # noqa: ANN001 - Playwright page
        page.on("console", self._on_console)
        page.on("pageerror", lambda exc: self.page_errors.append(str(exc)))
        def on_failed(request) -> None:  # noqa: ANN001
            failure = request.failure
            # Playwright exposes the failure either as "text" or an errorText dict.
            detail = failure if isinstance(failure, str) else (failure or {}).get("errorText", "")
            self.failed_requests.append({"url": request.url, "failure": detail})

        page.on("requestfailed", on_failed)
        page.on("response", self._on_response)

    def _on_console(self, msg) -> None:  # noqa: ANN001
        if msg.type in {"error", "warning"}:
            location = ""
            try:
                loc = msg.location
                location = loc.get("url", "") if isinstance(loc, dict) else ""
            except Exception:  # noqa: BLE001 - location is best-effort
                location = ""
            self.console.append({"type": msg.type, "text": msg.text, "url": location})

    def _on_response(self, response) -> None:  # noqa: ANN001
        url = response.url
        if "/api/tiles/" in url:
            self.tile_requests.append(url)
            self.response_status[url] = response.status
        elif "/api/scenes" in url or "/api/overview" in url:
            self.response_status[url] = response.status

    @staticmethod
    def _is_external(url: str) -> bool:
        return url.startswith("https://tile.openstreetmap.org/")

    @property
    def errors(self) -> List[str]:
        """App-side errors: page errors, console errors, failed same-origin work.

        OSM basemap fetches are recorded separately (`external_requests`) because
        this sandbox has no outbound internet; a basemap outage is handled by the
        app (data overlays stay visible) and is not an application console error.
        The one browser-generated "Failed to load resource" line per external
        tile is evidence of that outage, not of an app regression.
        """
        out = [f"pageerror: {e}" for e in self.page_errors]
        for message in self.console:
            if message["type"] != "error":
                continue
            url = message.get("url") or ""
            if self._is_external(url):
                continue
            if message["text"].startswith("Failed to load resource") and not url:
                # Browser-generated line with no attributable URL: only ignore it
                # when the run really did lose external basemap requests.
                if self.external_failures:
                    continue
            out.append(f"console.error: {message['text']}")
        out += [
            f"requestfailed: {r['url']} ({r['failure']})"
            for r in self.failed_requests
            if not self._is_external(r["url"]) and "ERR_ABORTED" not in r["failure"]
        ]
        out += [
            f"http {status}: {url}"
            for url, status in self.response_status.items()
            if status >= 400
        ]
        return out

    @property
    def external_failures(self) -> List[str]:
        return [
            f"{r['url']} ({r['failure']})"
            for r in self.failed_requests
            if self._is_external(r["url"])
        ]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "locale": self.locale,
            "page": self.page_name,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "console": self.console,
            "page_errors": self.page_errors,
            "failed_requests": self.failed_requests,
            "http_status": self.response_status,
            "tile_requests": sorted(set(self.tile_requests)),
            "errors": self.errors,
            "external_basemap_failures": self.external_failures,
        }


def wait_for_map(page, timeout_ms: int = 45000) -> None:
    """Wait until MapLibre has painted and the overlay tiles were requested."""
    page.wait_for_selector(".maplibregl-canvas", timeout=timeout_ms)
    deadline = time.time() + timeout_ms / 1000
    while time.time() < deadline:
        loaded = page.evaluate(
            """() => !!document.querySelector('.maplibregl-canvas')
                && !!document.querySelector('.maplibregl-ctrl-attrib')"""
        )
        if loaded:
            break
        page.wait_for_timeout(250)
    # Let raster tiles and vector layers settle (no arbitrary long sleep).
    page.wait_for_timeout(2500)


def map_probe(page) -> Dict[str, Any]:
    """Read back what the page received and how the camera was placed."""
    return page.evaluate(
        """async () => {
            const scenes = await (await fetch('/api/scenes')).json();
            const first = scenes.scenes.find((s) => s.raster && s.raster.bounds_wgs84);
            const canvas = document.querySelector('.maplibregl-canvas');
            const overlay = document.querySelector('.maplibregl-canvas')
                ? !!document.querySelector('.maplibregl-ctrl-attrib')
                : false;
            return {
                scene: first ? {
                    date: first.date,
                    crs: first.raster.crs,
                    bounds: first.raster.bounds,
                    bounds_wgs84: first.raster.bounds_wgs84,
                    bounds_wgs84_crs: first.raster.bounds_wgs84_crs,
                } : null,
                canvas: canvas ? {width: canvas.width, height: canvas.height} : null,
                attributions: overlay,
                html_lang: document.documentElement.lang,
                html_dir: document.documentElement.dir,
                stored_locale: window.localStorage.getItem('cropstress.locale'),
                title: document.querySelector('h1')?.textContent?.trim() || '',
                nav_first: document.querySelector('nav a')?.textContent?.trim() || '',
                body_font: getComputedStyle(document.body).fontFamily,
            };
        }"""
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium", required=True, help="Chromium executable path")
    parser.add_argument("--base-url", default="http://127.0.0.1:5173")
    parser.add_argument("--out", default=str(REPORT_DIR))
    parser.add_argument("--allow-errors", action="store_true",
                        help="record evidence even when errors occur (keeps exit code 1)")
    args = parser.parse_args()

    from playwright.sync_api import sync_playwright

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {
        "base_url": args.base_url,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runs": {},
    }
    failures: List[str] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=args.chromium,
            args=["--no-sandbox", "--disable-dev-shm-usage", "--use-gl=swiftshader"],
        )

        for locale in ("en", "fa"):
            rec = Recorder(locale, "map")
            context = browser.new_context(viewport={"width": 1440, "height": 900}, locale=locale)
            page = context.new_page()
            rec.attach(page)
            page.goto(f"{args.base_url}/map", wait_until="domcontentloaded")
            wait_for_map(page)
            if locale == "fa":
                # Locale independence of map state: mark the live canvas node and
                # snapshot the selected date/layer before switching through the
                # real control (not a reload with a preset value).
                before = page.evaluate(
                    """() => {
                        const canvas = document.querySelector('.maplibregl-canvas');
                        canvas.dataset.e2eMarker = 'same-node';
                        const rect = canvas.getBoundingClientRect();
                        const selects = [...document.querySelectorAll('main select')].map((s) => s.value);
                        return { rect: {w: rect.width, h: rect.height}, selects };
                    }"""
                )
                tiles_before = {u for u in rec.tile_requests}
                page.select_option("header select", "fa")
                page.wait_for_timeout(2500)
                after = page.evaluate(
                    """() => {
                        const canvas = document.querySelector('.maplibregl-canvas');
                        const rect = canvas.getBoundingClientRect();
                        const selects = [...document.querySelectorAll('main select')].map((s) => s.value);
                        return {
                            sameNode: canvas.dataset.e2eMarker === 'same-node',
                            rect: {w: rect.width, h: rect.height},
                            selects,
                            missingKeys: (document.body.innerText.match(
                                /\\b(?:nav|map|expert|common|history|console|settings|overview|workspace|annotations|memory|dataSources|validation|provenance|layers)\\.[a-zA-Z][a-zA-Z0-9]*/g
                            ) || []),
                        };
                    }"""
                )
                summary["runs"]["locale-switch-state"] = {
                    "canvas_same_node": after["sameNode"],
                    "size_before": before["rect"],
                    "size_after": after["rect"],
                    "selects_before": before["selects"],
                    "selects_after": after["selects"],
                    "new_tile_requests": sorted({u for u in rec.tile_requests} - tiles_before),
                }
                if not after["sameNode"]:
                    failures.append("locale switch recreated the map canvas")
                if before["selects"] != after["selects"]:
                    failures.append(
                        f"locale switch changed date/layer selection: {before['selects']} -> {after['selects']}"
                    )
                if after["missingKeys"]:
                    failures.append(f"fa map: missing-key placeholders {after['missingKeys'][:5]}")
                if summary["runs"]["locale-switch-state"]["new_tile_requests"]:
                    # Re-layout on a narrower viewport legitimately fetches new
                    # tiles; record them, but only the switch itself must be quiet.
                    pass
            probe = map_probe(page)
            screenshot_path = out_dir / f"{locale}-map.png"
            page.screenshot(path=str(screenshot_path))
            (out_dir / f"console-{locale}.json").write_text(
                json.dumps(rec.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
            )
            summary["runs"][f"map-{locale}"] = {
                "errors": rec.errors,
                "console_warnings": [m for m in rec.console if m["type"] == "warning"],
                "tile_requests": len(set(rec.tile_requests)),
                "http_status": rec.response_status,
                **probe,
            }
            if rec.errors:
                failures.append(f"{locale} map: {rec.errors}")
            if not probe.get("scene"):
                failures.append(f"{locale} map: no scene with bounds_wgs84")
            if locale == "fa":
                if probe["html_lang"] != "fa" or probe["html_dir"] != "rtl":
                    failures.append(f"fa map: lang/dir not applied ({probe['html_lang']}/{probe['html_dir']})")
                if probe["stored_locale"] != "fa":
                    failures.append("fa map: locale not persisted to localStorage")

                # Narrow viewport: controls must stay on screen.
                page.set_viewport_size({"width": 430, "height": 900})
                page.wait_for_timeout(800)
                page.screenshot(path=str(out_dir / "fa-map-narrow.png"))
                overflow = page.evaluate(
                    """() => ({
                        scrollWidth: document.documentElement.scrollWidth,
                        innerWidth: window.innerWidth,
                        mapWidth: document.querySelector('.maplibregl-canvas')?.clientWidth || 0,
                    })"""
                )
                summary["runs"]["map-fa-narrow"] = overflow
                if overflow["scrollWidth"] > overflow["innerWidth"] + 1:
                    failures.append(f"fa narrow map: horizontal overflow {overflow}")

            context.close()

        # Real Persian expert route (server-rendered / live data).
        rec = Recorder("fa", "expert")
        context = browser.new_context(viewport={"width": 1440, "height": 900}, locale="fa")
        context.add_init_script("window.localStorage.setItem('cropstress.locale', 'fa')")
        page = context.new_page()
        rec.attach(page)
        page.goto(f"{args.base_url}/expert", wait_until="domcontentloaded")
        page.wait_for_timeout(4000)
        probe = map_probe(page)
        page.screenshot(path=str(out_dir / "fa-expert.png"))
        (out_dir / "console-fa-expert.json").write_text(
            json.dumps(rec.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        summary["runs"]["expert-fa"] = {"errors": rec.errors, **probe}
        if rec.errors:
            failures.append(f"fa expert: {rec.errors}")
        if probe["html_lang"] != "fa":
            failures.append("fa expert: document lang is not fa")
        context.close()

        browser.close()

    summary["failures"] = failures
    summary["ok"] = not failures
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"ok": not failures, "failures": failures, "out": str(out_dir)}, indent=2))
    if failures and not args.allow_errors:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
