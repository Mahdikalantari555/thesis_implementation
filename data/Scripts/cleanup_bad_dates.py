"""
Delete bad scene folders from products/ AND delete interpolated-only folders.
Keeps interpolation/ dir untouched.
"""
from pathlib import Path
import shutil

products_dir = Path(r"D:\RS\Thesis\Data\Landsat\products")

# --- Step 1: Parse baddates.txt ---
bad_dates = []
with open(Path(r"D:\RS\Thesis\Data\Landsat\baddates.txt")) as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        # Handle tab-separated or space-separated
        if len(parts) >= 2 and len(parts[1]) == 10:
            date_str = parts[1]
        else:
            parts = line.split()
            if len(parts) >= 2 and len(parts[1]) == 10:
                date_str = parts[1]
            else:
                continue
        if len(date_str) == 10 and date_str[4] == "-" and date_str[7] == "-":
            bad_dates.append(date_str)

print(f"Parsed {len(bad_dates)} bad dates from baddates.txt")

# --- Step 2: Delete bad scene product folders ---
deleted_bad = []
for date_str in bad_dates:
    folder = products_dir / date_str
    if folder.is_dir():
        shutil.rmtree(folder)
        deleted_bad.append(date_str)
        print(f"  Deleted bad: {date_str}")

print(f"\nDeleted {len(deleted_bad)} bad scene folders")

# --- Step 3: Find interpolated-only folders (no metadata, no scene files) ---
orphan_folders = []
for date_folder in sorted(products_dir.iterdir()):
    if not date_folder.is_dir() or len(date_folder.name) != 10:
        continue
    if date_folder.name in deleted_bad:
        continue

    meta_files = list(date_folder.glob("metadata_*.json"))
    et_orig = list(date_folder.glob("ETaDaily*_AOI.tif"))
    cwsi_orig = list(date_folder.glob("CWSI_ET*_AOI.tif"))
    
    # Has interpolation files but NO metadata = orphan interp-only folder
    interp_et = list(date_folder.glob("*interp*.tif"))
    if not meta_files and interp_et:
        orphan_folders.append(date_folder.name)
        print(f"  Orphan (interp-only): {date_folder.name}")

print(f"\nFound {len(orphan_folders)} interpolated-only folders")

# Delete orphan folders
for name in orphan_folders:
    folder = products_dir / name
    if folder.is_dir():
        shutil.rmtree(folder)
        print(f"  Deleted orphan: {name}")

print(f"\n=== DONE ===")
print(f"Bad scenes deleted: {len(deleted_bad)}")
print(f"Orphan interp folders deleted: {len(orphan_folders)}")
print(f"Remaining product folders: {sum(1 for d in products_dir.iterdir() if d.is_dir() and len(d.name)==10)}")