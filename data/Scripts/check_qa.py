import json
from pathlib import Path

scene_dir = Path(r"D:\RS\Thesis\Data\Landsat\scenes\landsat_20130518_165_039")
mtl = json.load(open(scene_dir / "MTL.json"))

print("=== MTL.json keys related to QA ===")
for k, v in mtl.items():
    if 'qa' in k.lower() or 'pixel' in k.lower():
        print(f"  {k}: {v}")

print("\n=== Full MTL ===")
for k, v in sorted(mtl.items()):
    print(f"  {k}: {v}")
