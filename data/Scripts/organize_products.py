"""
Organize product folders:
- Move each valid scene folder into products/organized/<date>/
- Extract all metadata JSONs into products/metadatas/
"""
from pathlib import Path
import shutil
import json

base = Path(r"D:\RS\Thesis\Data\Landsat\products")
organized = base / "organized"
metadatas = base / "metadatas"

organized.mkdir(exist_ok=True)
metadatas.mkdir(exist_ok=True)

moved = 0
meta_count = 0

for folder in sorted(base.iterdir()):
    if not folder.is_dir() or len(folder.name) != 10:
        continue
    
    date = folder.name
    dest = organized / date
    dest.mkdir(parents=True, exist_ok=True)
    
    # Move all contents except 'interpolation' dir
    for item in folder.iterdir():
        if item.name == "interpolation":
            continue
        shutil.move(str(item), str(dest / item.name))
    
    # Collect metadata JSONs
    for f in dest.glob("*.json"):
        meta_name = f.name.replace(".json", "")
        # Handle duplicate names by appending index
        target = metadatas / f"{meta_name}.json"
        if target.exists():
            idx = 1
            while (metadatas / f"{meta_name}_{idx}.json").exists():
                idx += 1
            target = metadatas / f"{meta_name}_{idx}.json"
        shutil.move(str(f), str(target))
        meta_count += 1
    
    moved += 1
    print(f"Moved: {date}")

print(f"\n=== DONE ===")
print(f"Folders moved: {moved}")
print(f"Metadata files extracted: {meta_count}")
print(f"Organized dir: {organized}")
print(f"Metadatas dir: {metadatas}")