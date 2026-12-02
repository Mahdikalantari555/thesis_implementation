"""Build a GeoDataEngine-style archive from raw Landsat scenes (symlinks, no data copy)."""
from __future__ import annotations

import argparse, json, os, re, shutil
from pathlib import Path

SCENE_RE = re.compile(r"landsat_(\d{4})(\d{2})(\d{2})_.*")

BAND_MAP = {
    "blue.tif": "blue.tif",
    "green.tif": "green.tif",
    "red.tif": "red.tif",
    "nir08.tif": "nir.tif",
    "swir16.tif": "swir1.tif",
    "swir22.tif": "swir2.tif",
    "lwir11.tif": "thermal.tif",
    "qa_pixel.tif": "qa.tif",
}


def build(scenes_root: Path, out_root: Path, max_dates: int | None = None, dates: list[str] | None = None):
    scenes_root = Path(scenes_root)
    out_root = Path(out_root)
    scenes_out = out_root / "scenes"
    scenes_out.mkdir(parents=True, exist_ok=True)

    chosen = []
    for d in sorted(scenes_root.iterdir()):
        if not d.is_dir():
            continue
        m = SCENE_RE.match(d.name)
        if not m:
            continue
        y, mo, da = m.groups()
        iso = f"{y}-{mo}-{da}"
        if dates and iso not in dates:
            continue
        chosen.append((iso, d))
    if max_dates:
        chosen = chosen[:max_dates]

    manifest_dates = []
    for iso, d in chosen:
        dest = scenes_out / iso
        dest.mkdir(parents=True, exist_ok=True)
        for src_name, dst_name in BAND_MAP.items():
            src = d / src_name
            if not src.exists():
                continue
            dst = dest / dst_name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(src.resolve(), dst)
        manifest_dates.append(iso)

    # fields: normalize Farms.geojson to GeoDataEngine expected layout (root fields.geojson)
    # and add an `id` property (OGC_FID+1) so field ids match thesis field ids.
    farms = Path("/home/mahdi/RS/Thesis/Data/RoI/Farms.geojson")
    if farms.exists():
        import json as _j
        d = _j.loads(farms.read_text())
        for i, f in enumerate(d.get("features", [])):
            props = f.setdefault("properties", {})
            if "id" not in props:
                try:
                    props["id"] = str(int(props.get("OGC_FID", i)) + 1)
                except Exception:
                    props["id"] = f"FIELD-{i+1}"
            if "name" not in props:
                props["name"] = props.get("Farm", props["id"])
            if "crop" not in props:
                props["crop"] = "sugarcane"
        (out_root / "fields.geojson").write_text(_j.dumps(d))
        fields_dir = out_root / "fields"
        fields_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_root / "fields.geojson", fields_dir / "fields.geojson")

    manifest = {"dates": manifest_dates, "n_scenes": len(manifest_dates), "source": str(scenes_root)}
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Built archive: {len(manifest_dates)} scenes -> {out_root}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes-root", default="/home/mahdi/RS/Thesis/Data/Metric/scenes")
    ap.add_argument("--out-root", default="/home/mahdi/RS/Thesis/Data/Processed/cropstress_scenes")
    ap.add_argument("--max-dates", type=int, default=None)
    ap.add_argument("--dates", type=str, default=None, help="comma-separated ISO dates")
    args = ap.parse_args()
    dates = [x.strip() for x in args.dates.split(",")] if args.dates else None
    build(Path(args.scenes_root), Path(args.out_root), args.max_dates, dates)


if __name__ == "__main__":
    main()
