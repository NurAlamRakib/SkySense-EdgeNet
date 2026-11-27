import os
import time
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v3_small
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

# 1. Paths & Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "multimodal_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "skysense_edgenet.pth")
ONNX_FP32_PATH = os.path.join(BASE_DIR, "skysense_fp32.onnx")
ONNX_INT8_PATH = os.path.join(BASE_DIR, "skysense_int8.onnx")

SAMPLE_LIMIT = 20000
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Load & Prepare Same Chronological Split
df = pd.read_csv(CSV_PATH)
df = df[df['ghi'] > 10.0].reset_index(drop=True)
if len(df) > SAMPLE_LIMIT:
    df = df.iloc[:SAMPLE_LIMIT].reset_index(drop=True)

exclude_cols = {'timeStamp', 'image_path', 'target_temp_30m', 'target_hi_30m',
                'target_ghi_30m', 'target_temp_60m', 'target_hi_60m'}
sensor_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in [np.float64, np.int64]]
target_cols = ['target_temp_30m', 'target_hi_30m', 'target_temp_60m', 'target_hi_60m']

split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx].copy()
test_df = df.iloc[split_idx:].copy()

scaler = StandardScaler()
train_df[sensor_cols] = scaler.fit_transform(train_df[sensor_cols])
test_df[sensor_cols] = scaler.transform(test_df[sensor_cols])

class SkySenseDataset(Dataset):
    def __init__(self, dataframe, base_dir, sensor_cols, target_cols, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.base_dir = base_dir
        self.sensor_data = self.df[sensor_cols].values.astype(np.float32)
        self.targets = self.df[target_cols].values.astype(np.float32)
        self.img_paths = self.df['image_path'].values
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_full_path = os.path.join(self.base_dir, self.img_paths[idx])
        image = Image.open(img_full_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(self.sensor_data[idx]), torch.tensor(self.targets[idx])

img_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_dataset = SkySenseDataset(train_df, BASE_DIR, sensor_cols, target_cols, transform=img_transform)
test_dataset = SkySenseDataset(test_df, BASE_DIR, sensor_cols, target_cols, transform=img_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# 3. Model Definition
class SkySenseEdgeNet(nn.Module):
    def __init__(self, num_sensor_features, num_targets=4):
        super(SkySenseEdgeNet, self).__init__()
        backbone = mobilenet_v3_small(weights=None)
        self.visual_encoder = backbone.features
        self.visual_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.visual_proj = nn.Sequential(
            nn.Linear(576, 128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.sensor_encoder = nn.Sequential(
            nn.Linear(num_sensor_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU()
        )
        self.gate = nn.Sequential(
            nn.Linear(256, 128),
            nn.Sigmoid()
        )
        self.regressor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_targets)
        )

    def forward(self, img, sensor):
        v_feat = self.visual_pool(self.visual_encoder(img)).flatten(1)
        v_emb = self.visual_proj(v_feat)
        s_emb = self.sensor_encoder(sensor)
        combined = torch.cat([v_emb, s_emb], dim=1)
        z = self.gate(combined)
        fused = z * v_emb + (1 - z) * s_emb
        return self.regressor(fused)

def compute_metrics(y_true, y_pred):
    results = {}
    names = ['Temp_30m', 'HI_30m', 'Temp_60m', 'HI_60m']
    for i, name in enumerate(names):
        mae = mean_absolute_error(y_true[:, i], y_pred[:, i])
        rmse = np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i]))
        r2 = r2_score(y_true[:, i], y_pred[:, i])
        results[name] = (mae, rmse, r2)
    return results

# 4. Evaluate Trained Multimodal Model (FP32)
print("=== STEP 1: Evaluating Trained SkySense-EdgeNet (Multimodal FP32) ===")
model = SkySenseEdgeNet(len(sensor_cols), len(target_cols)).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
model.eval()

all_preds, all_targets = [], []
with torch.no_grad():
    for imgs, sensors, targets in test_loader:
        imgs, sensors = imgs.to(DEVICE), sensors.to(DEVICE)
        preds = model(imgs, sensors)
        all_preds.append(preds.cpu().numpy())
        all_targets.append(targets.numpy())

y_true = np.vstack(all_targets)
y_pred_mm = np.vstack(all_preds)
mm_metrics = compute_metrics(y_true, y_pred_mm)

for k, (mae, rmse, r2) in mm_metrics.items():
    print(f"[Multimodal FP32] {k:10s} -> MAE: {mae:.4f} C | RMSE: {rmse:.4f} C | R2: {r2:.4f}")

# 5. Fast Sensor-Only MLP Baseline (No Images -> Runs in ~3 seconds)
print("\n=== STEP 2: Training & Evaluating Sensor-Only Baseline ===")
X_train_s = torch.tensor(train_df[sensor_cols].values, dtype=torch.float32).to(DEVICE)
Y_train_s = torch.tensor(train_df[target_cols].values, dtype=torch.float32).to(DEVICE)
X_test_s = torch.tensor(test_df[sensor_cols].values, dtype=torch.float32).to(DEVICE)

sensor_only_net = nn.Sequential(
    nn.Linear(len(sensor_cols), 64),
    nn.ReLU(),
    nn.Linear(64, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, len(target_cols))
).to(DEVICE)

opt_s = torch.optim.AdamW(sensor_only_net.parameters(), lr=2e-3)
crit_s = nn.HuberLoss(delta=1.0)
for _ in range(150):
    sensor_only_net.train()
    opt_s.zero_grad()
    loss_s = crit_s(sensor_only_net(X_train_s), Y_train_s)
    loss_s.backward()
    opt_s.step()

sensor_only_net.eval()
with torch.no_grad():
    y_pred_so = sensor_only_net(X_test_s).cpu().numpy()
so_metrics = compute_metrics(y_true, y_pred_so)
for k, (mae, rmse, r2) in so_metrics.items():
    print(f"[Sensor-Only]     {k:10s} -> MAE: {mae:.4f} C | RMSE: {rmse:.4f} C | R2: {r2:.4f}")

# 6. Image-Only Ablation (Zeroed-out Sensor Branch on Trained Model)
print("\n=== STEP 3: Evaluating Image-Only Ablation ===")
all_preds_img = []
with torch.no_grad():
    for imgs, sensors, _ in test_loader:
        imgs = imgs.to(DEVICE)
        zero_sensors = torch.zeros_like(sensors).to(DEVICE)
        preds = model(imgs, zero_sensors)
        all_preds_img.append(preds.cpu().numpy())
y_pred_io = np.vstack(all_preds_img)
io_metrics = compute_metrics(y_true, y_pred_io)
for k, (mae, rmse, r2) in io_metrics.items():
    print(f"[Image-Only]      {k:10s} -> MAE: {mae:.4f} C | RMSE: {rmse:.4f} C | R2: {r2:.4f}")

# 7. Export to ONNX & Apply INT8 Dynamic Quantization
print("\n=== STEP 4: Exporting to ONNX & INT8 Edge Quantization ===")
model_cpu = model.cpu().eval()
dummy_img = torch.randn(1, 3, 128, 128)
dummy_sensor = torch.randn(1, len(sensor_cols))

torch.onnx.export(
    model_cpu,
    (dummy_img, dummy_sensor),
    ONNX_FP32_PATH,
    input_names=['image', 'sensor'],
    output_names=['forecast'],
    dynamic_axes={'image': {0: 'batch'}, 'sensor': {0: 'batch'}, 'forecast': {0: 'batch'}},
    opset_version=14
)

quantize_dynamic(
    model_input=ONNX_FP32_PATH,
    model_output=ONNX_INT8_PATH,
    weight_type=QuantType.QUInt8
)

fp32_size_mb = os.path.getsize(ONNX_FP32_PATH) / (1024 * 1024)
int8_size_mb = os.path.getsize(ONNX_INT8_PATH) / (1024 * 1024)
compression_ratio = fp32_size_mb / int8_size_mb

# 8. Benchmark CPU Latency & INT8 Accuracy
sess_fp32 = ort.InferenceSession(ONNX_FP32_PATH, providers=['CPUExecutionProvider'])
sess_int8 = ort.InferenceSession(ONNX_INT8_PATH, providers=['CPUExecutionProvider'])

# Warmup
for _ in range(10):
    sess_fp32.run(None, {'image': dummy_img.numpy(), 'sensor': dummy_sensor.numpy()})
    sess_int8.run(None, {'image': dummy_img.numpy(), 'sensor': dummy_sensor.numpy()})

# Latency test over 200 single-sample inferences
n_runs = 200
t0 = time.perf_counter()
for _ in range(n_runs):
    sess_fp32.run(None, {'image': dummy_img.numpy(), 'sensor': dummy_sensor.numpy()})
lat_fp32 = ((time.perf_counter() - t0) / n_runs) * 1000

t0 = time.perf_counter()
for _ in range(n_runs):
    sess_int8.run(None, {'image': dummy_img.numpy(), 'sensor': dummy_sensor.numpy()})
lat_int8 = ((time.perf_counter() - t0) / n_runs) * 1000

# INT8 Accuracy across full test set
int8_preds = []
for imgs, sensors, _ in test_loader:
    out = sess_int8.run(None, {'image': imgs.numpy(), 'sensor': sensors.numpy()})[0]
    int8_preds.append(out)
y_pred_int8 = np.vstack(int8_preds)
int8_metrics = compute_metrics(y_true, y_pred_int8)

print(f"\nModel Size -> FP32: {fp32_size_mb:.2f} MB | INT8: {int8_size_mb:.2f} MB (Compression: {compression_ratio:.2f}x)")
print(f"CPU Latency (Batch=1) -> FP32: {lat_fp32:.2f} ms | INT8: {lat_int8:.2f} ms (Speedup: {lat_fp32/lat_int8:.2f}x)")
for k, (mae, rmse, r2) in int8_metrics.items():
    print(f"[INT8 Quantized]  {k:10s} -> MAE: {mae:.4f} C | RMSE: {rmse:.4f} C | R2: {r2:.4f}")