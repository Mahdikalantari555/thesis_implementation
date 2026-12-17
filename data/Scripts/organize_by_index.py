"""
Organize products by index name. L8 and L9 variants go into the same folder.
"""
from pathlib import Path
import re
import shutil

org = Path(r"D:\RS\Thesis\Data\Landsat\products\organized")

by_type = {}
for date_dir in sorted(org.iterdir()):
    if not date_dir.is_dir() or len(date_dir.name) != 10:
        continue
    for f in date_dir.iterdir():
        if not f.name.endswith('.tif'):
            continue
        # Extract index: everything before _L8_ or _L9_
        m = re.match(r'^(\w+(?:_\w+)*)_(L[89]_)', f.name)
        idx = m.group(1) if m else f.name.split('_')[0]
        by_type.setdefault(idx, []).append((date_dir, f))

moved = 0
for idx, items in sorted(by_type.items()):
    dest = org / idx
    dest.mkdir(exist_ok=True)
    for _, src_file in items:
        dst = dest / src_file.name
        shutil.move(str(src_file), str(dst))
        moved += 1
    print(f"{idx}: {len(items)}")

print(f"\nTotal: {moved} files into {len(by_type)} folders")