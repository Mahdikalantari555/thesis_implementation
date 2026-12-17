"""
Create visualization images for Landsat data:
1. Timeline of 314 valid dates (academic style with tick marks to avoid overlap)
2. Time series for mean NDVI and LST (ETaDaily skipped - 4675 daily interpolated files)
"""
import os
os.environ['GDAL_DATA'] = r'D:\Dev\Miniforge3\envs\geo\Library\share\gdal'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
from pathlib import Path
import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
import calendar
import pandas as pd

base = Path(r"D:\RS\Thesis\Data\Landsat")
org = base / "products" / "organized"

# Load valid dates
with open(base / "valid_dates.txt") as f:
    valid_dates = [datetime.strptime(line.strip(), "%Y-%m-%d") for line in f]

print(f"Loaded {len(valid_dates)} valid dates", flush=True)

# ============================================================
# 1. Timeline plot using Pillow (matplotlib savefig hangs on this system)
# Academic style with tick marks to avoid overlap
# ============================================================
width, height = 4800, 500
img = Image.new('RGB', (width, height), color='white')
draw = ImageDraw.Draw(img)

try:
    title_font = ImageFont.truetype('times.ttf', 36)
    label_font = ImageFont.truetype('times.ttf', 22)
    year_font = ImageFont.truetype('times.ttf', 26)
    month_font = ImageFont.truetype('times.ttf', 18)
except:
    try:
        title_font = ImageFont.truetype('arial.ttf', 36)
        label_font = ImageFont.truetype('arial.ttf', 22)
        year_font = ImageFont.truetype('arial.ttf', 26)
        month_font = ImageFont.truetype('arial.ttf', 18)
    except:
        title_font = ImageFont.load_default()
        label_font = ImageFont.load_default()
        year_font = ImageFont.load_default()
        month_font = ImageFont.load_default()

# Title
draw.text((width // 2, 40), 'Landsat Valid Acquisition Dates (n = 314)', fill='black', font=title_font, anchor='mm')

# Use actual date range
start = min(valid_dates)
end = max(valid_dates)
total_days = (end - start).days

# Plot area
margin_left, margin_right = 120, 120
margin_top, margin_bottom = 120, 100
plot_width = width - margin_left - margin_right
plot_y = height // 2 + 20

# Draw main axis line
draw.line([(margin_left, plot_y), (width - margin_right, plot_y)], fill='black', width=3)

# Draw month/year ticks
for year in range(start.year, end.year + 1):
    for month in range(1, 13):
        dt = datetime(year, month, 1)
        if dt < start or dt > end:
            continue
        frac = (dt - start).days / total_days
        x = margin_left + int(frac * plot_width)
        
        if month == 1:
            draw.line([(x, plot_y - 25), (x, plot_y + 25)], fill='black', width=2)
            draw.text((x, plot_y + 50), str(year), fill='black', font=year_font, anchor='mm')
        else:
            draw.line([(x, plot_y - 10), (x, plot_y + 10)], fill='gray', width=1)
            month_abbr = calendar.month_abbr[month]
            draw.text((x, plot_y + 30), month_abbr, fill='gray', font=month_font, anchor='mm')

# Draw valid dates as tick marks (no overlap)
for dt in valid_dates:
    frac = (dt - start).days / total_days
    x = margin_left + int(frac * plot_width)
    draw.line([(x, plot_y - 5), (x, plot_y - 22)], fill='steelblue', width=2)
    draw.ellipse([(x - 5, plot_y - 28), (x + 5, plot_y - 18)], fill='steelblue', outline='steelblue')

# Legend
legend_x = width - margin_right - 300
legend_y = 80
draw.ellipse([(legend_x, legend_y - 5), (legend_x + 10, legend_y + 5)], fill='steelblue', outline='steelblue')
draw.text((legend_x + 20, legend_y), 'Valid Acquisition', fill='black', font=label_font, anchor='lm')

img.save(base / "timeline_valid_dates.png", dpi=(300, 300))
print("Saved: timeline_valid_dates.png", flush=True)

# ============================================================
# 2. Time series for NDVI and LST (ETaDaily skipped - too many files)
# ============================================================
indices = ['NDVI', 'LST']
data = {idx: {'dates': [], 'means': []} for idx in indices}

for idx in indices:
    idx_dir = org / idx
    if not idx_dir.exists():
        print(f"Warning: {idx_dir} not found", flush=True)
        continue

    files = sorted([f for f in idx_dir.glob('*.tif') if not f.name.endswith('.aux.xml')])
    print(f"\nProcessing {idx}: {len(files)} files...", flush=True)

    for i, f in enumerate(files):
        if (i + 1) % 50 == 0:
            print(f"  {idx}: {i+1}/{len(files)}", flush=True)

        try:
            date_str = f.name.split('_')[-2]
            dt = datetime.strptime(date_str, "%Y-%m-%d")
        except (ValueError, IndexError):
            continue

        try:
            with rasterio.open(f) as src:
                arr = src.read(1)
                nodata = src.nodata
                if nodata is not None:
                    arr = arr[arr != nodata]
                arr = arr[~np.isnan(arr)]
                if len(arr) > 0:
                    data[idx]['dates'].append(dt)
                    data[idx]['means'].append(float(np.mean(arr)))
        except Exception as e:
            print(f"Error reading {f.name}: {e}", flush=True)

    print(f"  {idx}: extracted {len(data[idx]['dates'])} valid scenes", flush=True)

# Save means to CSV
csv_path = base / "landsat_ndvi_lst_means.csv"
all_dates = sorted(set(data['NDVI']['dates'] + data['LST']['dates']))
rows = []
for dt in all_dates:
    ndvi_mean = None
    lst_mean = None
    if dt in data['NDVI']['dates']:
        idx_pos = data['NDVI']['dates'].index(dt)
        ndvi_mean = data['NDVI']['means'][idx_pos]
    if dt in data['LST']['dates']:
        idx_pos = data['LST']['dates'].index(dt)
        lst_mean = data['LST']['means'][idx_pos]
    rows.append({'date': dt.strftime('%Y-%m-%d'), 'ndvi_mean': ndvi_mean, 'lst_mean': lst_mean})

df = pd.DataFrame(rows)
df.to_csv(csv_path, index=False)
print(f"\nSaved CSV: {csv_path} ({len(df)} rows)", flush=True)

# ============================================================
# 3. Time series plot using Pillow (academic style)
# ============================================================
print("\nCreating time series plot...", flush=True)

ts_width, ts_height = 4800, 2400
ts_img = Image.new('RGB', (ts_width, ts_height), color='white')
ts_draw = ImageDraw.Draw(ts_img)

try:
    ts_title_font = ImageFont.truetype('times.ttf', 32)
    ts_label_font = ImageFont.truetype('times.ttf', 24)
    ts_axis_font = ImageFont.truetype('times.ttf', 20)
except:
    try:
        ts_title_font = ImageFont.truetype('arial.ttf', 32)
        ts_label_font = ImageFont.truetype('arial.ttf', 24)
        ts_axis_font = ImageFont.truetype('arial.ttf', 20)
    except:
        ts_title_font = ImageFont.load_default()
        ts_label_font = ImageFont.load_default()
        ts_axis_font = ImageFont.load_default()

# Plot parameters for two subplots (NDVI top, LST bottom)
subplot_height = (ts_height - 200) // 2
margin_left, margin_right = 150, 150
margin_top = 120
margin_bottom = 150
plot_width = ts_width - margin_left - margin_right

colors = {'NDVI': 'forestgreen', 'LST': 'coral'}

for idx_idx, idx in enumerate(indices):
    d = data[idx]
    if not d['dates']:
        continue
    
    y_offset = margin_top + idx_idx * subplot_height
    plot_y_center = y_offset + subplot_height // 2
    
    ts_draw.text((ts_width // 2, y_offset - 40), 
                 f"Mean {idx} Time Series (n = {len(d['dates'])})", 
                 fill='black', font=ts_title_font, anchor='mm')
    
    ts_draw.text((60, plot_y_center), idx, fill='black', font=ts_label_font, anchor='mm')
    
    ts_draw.line([(margin_left, y_offset + 40), (margin_left, y_offset + subplot_height - 40)], 
                 fill='black', width=2)
    ts_draw.line([(margin_left, y_offset + subplot_height - 40), 
                  (ts_width - margin_right, y_offset + subplot_height - 40)], 
                 fill='black', width=2)
    
    dates = d['dates']
    means = d['means']
    min_date = min(dates)
    max_date = max(dates)
    min_val = min(means)
    max_val = max(means)
    val_range = max_val - min_val if max_val > min_val else 1
    
    for i, (dt, val) in enumerate(zip(dates, means)):
        x = margin_left + int((dt - min_date).days / (max_date - min_date).days * plot_width)
        y = y_offset + subplot_height - 40 - int((val - min_val) / val_range * (subplot_height - 80))
        ts_draw.ellipse([(x - 4, y - 4), (x + 4, y + 4)], fill=colors[idx], outline=colors[idx])
        
        if i > 0:
            prev_dt, prev_val = dates[i-1], means[i-1]
            prev_x = margin_left + int((prev_dt - min_date).days / (max_date - min_date).days * plot_width)
            prev_y = y_offset + subplot_height - 40 - int((prev_val - min_val) / val_range * (subplot_height - 80))
            ts_draw.line([(prev_x, prev_y), (x, y)], fill=colors[idx], width=2)
    
    y_ticks = 5
    for i in range(y_ticks + 1):
        val = min_val + (val_range * i / y_ticks)
        y = y_offset + subplot_height - 40 - int((i / y_ticks) * (subplot_height - 80))
        ts_draw.line([(margin_left - 10, y), (margin_left, y)], fill='black', width=1)
        ts_draw.text((margin_left - 15, y), f'{val:.2f}', fill='black', font=ts_axis_font, anchor='rm')
    
    min_year = min_date.year
    max_year = max_date.year
    for year in range(min_year, max_year + 1):
        year_start = datetime(year, 1, 1)
        if year_start < min_date:
            year_start = min_date
        x = margin_left + int((year_start - min_date).days / (max_date - min_date).days * plot_width)
        ts_draw.line([(x, y_offset + subplot_height - 40), (x, y_offset + subplot_height - 30)], fill='black', width=1)
        ts_draw.text((x, y_offset + subplot_height - 15), str(year), fill='black', font=ts_axis_font, anchor='mm')

ts_draw.text((ts_width // 2, ts_height - 50), 'Date', fill='black', font=ts_label_font, anchor='mm')

ts_img.save(base / "timeseries_NDVI_LST.png", dpi=(200, 200))
print("Saved: timeseries_NDVI_LST.png", flush=True)

print("\nDone. Images saved to:", base, flush=True)