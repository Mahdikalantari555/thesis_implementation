import json
from pathlib import Path
from datetime import datetime

LANDSAT_DIR = Path(r"D:\RS\Thesis\Data\Landsat\scenes")
scenes = sorted(LANDSAT_DIR.glob("landsat_*"))

print(f"Total scenes: {len(scenes)}")
print()
print("Scenes with MTL cloud_cover < 30%:")
print("-" * 50)

clear_scenes = []
for scene_dir in scenes:
    mtl_path = scene_dir / "MTL.json"
    if not mtl_path.exists():
        continue
    with open(mtl_path) as f:
        mtl = json.load(f)
    cloud = float(mtl.get("cloud_cover", 100))
    dt_str = scene_dir.name.split("_")[1]
    try:
        dt = datetime.strptime(dt_str, "%Y%m%d")
    except:
        continue
    
    if cloud < 30:
        clear_scenes.append((dt, cloud, scene_dir.name))
        print(f"  {dt.strftime('%Y-%m-%d')}  {cloud:5.1f}%")

print(f"\nTotal clear scenes (MTL cloud < 30%): {len(clear_scenes)}")
