import os
import glob
import json
import re
import numpy as np
import pandas as pd
import rasterio


BASE = r"D:\RS\Thesis\Data\Landsat\products\organized"
SCENES_BASE = r"D:\RS\Thesis\Data\Landsat\scenes\all"
OUT_CSV = r"D:\RS\Thesis\Data\Landsat\mean_indices.csv"


EXCLUDE_FOLDERS = {
    "ETqualityClass",
    "ETaClassified",
    "RlDown",
    "RlUp",
    "Rn",
    "Rnl",
    "Rns",
    "RsDown",
    "H",
    "LE",
    "G",
    "metadatas",
}


def parse_scene_id_from_product(filename: str) -> str | None:
    m = re.search(r"_(L8_L2SP_\d+_\d{4}-\d{2}-\d{2})_AOI", filename)
    if m:
        return m.group(1)
    return None


def parse_date_from_product(filename: str) -> str | None:
    m = re.search(r"_(\d{4}-\d{2}-\d{2})_AOI", filename)
    if m:
        return m.group(1)
    return None


def find_scene_folder(path: str, row: str, date_str: str) -> str | None:
    date_fmt = date_str.replace("-", "")
    pattern = os.path.join(SCENES_BASE, f"landsat_{date_fmt}_{path}_{row}", "MTL.json")
    if os.path.exists(pattern):
        return os.path.join(SCENES_BASE, f"landsat_{date_fmt}_{path}_{row}")
    return None


def get_cloud_cover_land(scene_folder: str) -> float | None:
    mtl_path = os.path.join(scene_folder, "MTL.json")
    if not os.path.exists(mtl_path):
        return None
    with open(mtl_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "cloud_cover" in data:
        return float(data["cloud_cover"])
    props = data.get("properties", {})
    if "landsat:cloud_cover_land" in props:
        return float(props["landsat:cloud_cover_land"])
    return None


def compute_mean_raster(tif_path: str):
    with rasterio.open(tif_path) as src:
        arr = src.read(masked=True)
        band_count = arr.shape[0] if arr.ndim == 3 else 1
        if band_count == 3:
            means = []
            for i in range(3):
                band = arr[i]
                if band.mask is np.ma.nomask:
                    band = np.ma.array(band)
                means.append(float(band.mean()))
            return means
        else:
            band = arr[0] if arr.ndim == 3 else arr
            if band.mask is np.ma.nomask:
                band = np.ma.array(band)
            return float(band.mean())


def main():
    ref_files = glob.glob(os.path.join(BASE, "NDVI", "*.tif"))
    records = []

    for ref in ref_files:
        fname = os.path.basename(ref)
        scene_id = parse_scene_id_from_product(fname)
        date_str = parse_date_from_product(fname)
        if not scene_id or not date_str:
            continue

        # scene_id format: L8_L2SP_165039_2013-05-02
        wrs = scene_id.split("_")[2]  # "165039"
        path = wrs[:3]
        row = wrs[3:]

        scene_folder = find_scene_folder(path, row, date_str)
        cloud_cover = get_cloud_cover_land(scene_folder) if scene_folder else None

        row_dict = {"scene_id": scene_id, "date": date_str, "cloud_cover_land": cloud_cover}

        for folder in sorted(os.listdir(BASE)):
            folder_path = os.path.join(BASE, folder)
            if not os.path.isdir(folder_path) or folder in EXCLUDE_FOLDERS:
                continue

            pattern = os.path.join(folder_path, f"*_{scene_id}_AOI.tif")
            matches = glob.glob(pattern)
            if not matches:
                continue
            tif_path = matches[0]

            if folder in ("CWSI_ET", "ETaDaily") and "_interp" in os.path.basename(tif_path):
                continue

            try:
                mean_val = compute_mean_raster(tif_path)
            except Exception as e:
                print(f"Error reading {tif_path}: {e}")
                continue

            if folder == "RGB" and isinstance(mean_val, list):
                row_dict["RGB_R_mean"] = mean_val[0]
                row_dict["RGB_G_mean"] = mean_val[1]
                row_dict["RGB_B_mean"] = mean_val[2]
            else:
                row_dict[f"{folder}_mean"] = mean_val

        records.append(row_dict)

    df = pd.DataFrame(records)
    # Ensure numeric columns are proper numbers
    for col in df.columns:
        if col not in ("scene_id", "date"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df.to_csv(OUT_CSV, index=False, float_format="%.6f")
    print(f"Saved {len(df)} records to {OUT_CSV}")
    print(df.head())
    print("Columns:", df.columns.tolist())


if __name__ == "__main__":
    main()
