import os
import glob
import pandas as pd
import numpy as np
from datetime import datetime

# 1. Define file and directory paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEATHER_CSV = os.path.join(BASE_DIR, "Folsom_weather.csv")
IRRADIANCE_CSV = os.path.join(BASE_DIR, "Folsom_irradiance.csv")
IMAGE_DIR = os.path.join(BASE_DIR, "2014")
OUTPUT_CSV = os.path.join(BASE_DIR, "multimodal_dataset.csv")

print("1. Loading weather and irradiance CSV files...")
df_weather = pd.read_csv(WEATHER_CSV)
df_irr = pd.read_csv(IRRADIANCE_CSV)

df_weather.columns = df_weather.columns.str.strip()
df_irr.columns = df_irr.columns.str.strip()

df_weather['timeStamp'] = pd.to_datetime(df_weather['timeStamp'])
df_irr['timeStamp'] = pd.to_datetime(df_irr['timeStamp'])

# 2. Merge weather and irradiance datasets on timeStamp
print("2. Merging weather and irradiance datasets...")
df = pd.merge(df_weather, df_irr, on='timeStamp', how='inner')
df = df.sort_values('timeStamp').reset_index(drop=True)

# Compute Heat Index (HI) in Celsius using Rothfusz regression
def compute_heat_index(temp_c, rh):
    T = (temp_c * 9 / 5) + 32
    R = rh
    HI = 0.5 * (T + 61.0 + ((T - 68.0) * 1.2) + (R * 0.094))
    
    mask = HI >= 80.0
    T_m = T[mask]
    R_m = R[mask]
    HI[mask] = (
        -42.379 + 2.04901523 * T_m + 10.14333127 * R_m
        - 0.22475541 * T_m * R_m - 0.00683783 * T_m * T_m
        - 0.05481717 * R_m * R_m + 0.00122874 * T_m * T_m * R_m
        + 0.00085282 * T_m * R_m * R_m - 0.00000199 * T_m * T_m * R_m * R_m
    )
    return (HI - 32) * 5 / 9

temp_col = [c for c in df.columns if 'temp' in c.lower()][0]
hum_col = [c for c in df.columns if 'hum' in c.lower()][0]

df['heat_index_c'] = compute_heat_index(df[temp_col].values, df[hum_col].values)

# 3. Generate future target labels (30-minute and 60-minute horizons)
df['target_temp_30m'] = df[temp_col].shift(-30)
df['target_hi_30m'] = df['heat_index_c'].shift(-30)
df['target_ghi_30m'] = df['ghi'].shift(-30)

df['target_temp_60m'] = df[temp_col].shift(-60)
df['target_hi_60m'] = df['heat_index_c'].shift(-60)

# 4. Scan sky images and synchronize timestamps
print("3. Scanning sky images in directory '2014'...")
image_paths = glob.glob(os.path.join(IMAGE_DIR, "**", "*.jpg"), recursive=True)
print(f"Total sky images found: {len(image_paths)}")

img_records = []
for path in image_paths:
    fname = os.path.basename(path)
    name_no_ext = os.path.splitext(fname)[0]
    try:
        ts = datetime.strptime(name_no_ext[:15], "%Y%m%d_%H%M%S")
        rel_path = os.path.relpath(path, BASE_DIR)
        img_records.append({'timeStamp': ts, 'image_path': rel_path})
    except ValueError:
        continue

df_imgs = pd.DataFrame(img_records).sort_values('timeStamp').reset_index(drop=True)

# Match each image with the nearest sensor record within +-1 minute
final_df = pd.merge_asof(
    df_imgs, df, on='timeStamp', direction='nearest', tolerance=pd.Timedelta('1min')
)
final_df = final_df.dropna().reset_index(drop=True)

final_df.to_csv(OUTPUT_CSV, index=False)
print(f"Dataset successfully saved to: {OUTPUT_CSV}")
print(f"Total valid multimodal samples: {len(final_df)}")