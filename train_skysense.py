import os
import time
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

# 1. Configuration & Hyperparameters
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "multimodal_dataset.csv")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "skysense_edgenet.pth")

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-3
SAMPLE_LIMIT = 20000  # Subsample 20k daytime samples for fast training on laptop (increase for full run)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

# 2. Load and Filter Dataset (Daytime samples where GHI > 10 W/m^2)
df = pd.read_csv(CSV_PATH)
df = df[df['ghi'] > 10.0].reset_index(drop=True)

if len(df) > SAMPLE_LIMIT:
    df = df.iloc[:SAMPLE_LIMIT].reset_index(drop=True)

print(f"Total daytime samples selected for training/testing: {len(df)}")

# Identify sensor feature columns dynamically
exclude_cols = {'timeStamp', 'image_path', 'target_temp_30m', 'target_hi_30m', 
                'target_ghi_30m', 'target_temp_60m', 'target_hi_60m'}
sensor_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in [np.float64, np.int64]]
target_cols = ['target_temp_30m', 'target_hi_30m', 'target_temp_60m', 'target_hi_60m']

print(f"Sensor input features ({len(sensor_cols)}): {sensor_cols}")

# Chronological 80/20 Train-Test Split (prevents time-series data leakage)
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx].copy()
test_df = df.iloc[split_idx:].copy()

scaler = StandardScaler()
train_df[sensor_cols] = scaler.fit_transform(train_df[sensor_cols])
test_df[sensor_cols] = scaler.transform(test_df[sensor_cols])

# 3. Multimodal PyTorch Dataset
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
        sensors = torch.tensor(self.sensor_data[idx], dtype=torch.float32)
        targets = torch.tensor(self.targets[idx], dtype=torch.float32)
        return image, sensors, targets

img_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_dataset = SkySenseDataset(train_df, BASE_DIR, sensor_cols, target_cols, transform=img_transform)
test_dataset = SkySenseDataset(test_df, BASE_DIR, sensor_cols, target_cols, transform=img_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# 4. Proposed Architecture: SkySense-EdgeNet (Cross-Modal Gated Fusion)
class SkySenseEdgeNet(nn.Module):
    def __init__(self, num_sensor_features, num_targets=4):
        super(SkySenseEdgeNet, self).__init__()
        
        # Branch 1: Lightweight Visual Encoder (MobileNetV3-Small)
        backbone = mobilenet_v3_small(weights=None)
        self.visual_encoder = backbone.features
        self.visual_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.visual_proj = nn.Sequential(
            nn.Linear(576, 128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Branch 2: Sensor Tabular/Temporal Encoder
        self.sensor_encoder = nn.Sequential(
            nn.Linear(num_sensor_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU()
        )
        
        # Branch 3: Gated Multimodal Attention Fusion
        self.gate = nn.Sequential(
            nn.Linear(256, 128),
            nn.Sigmoid()
        )
        
        # Regression Head for 30m & 60m Temperature and Heat-Stress Index
        self.regressor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_targets)
        )

    def forward(self, img, sensor):
        v_feat = self.visual_pool(self.visual_encoder(img)).flatten(1)
        v_emb = self.visual_proj(v_feat)
        
        s_emb = self.sensor_encoder(sensor)
        
        # Cross-modal gating
        combined = torch.cat([v_emb, s_emb], dim=1)
        z = self.gate(combined)
        fused = z * v_emb + (1 - z) * s_emb
        
        out = self.regressor(fused)
        return out

model = SkySenseEdgeNet(num_sensor_features=len(sensor_cols), num_targets=len(target_cols)).to(DEVICE)
total_params = sum(p.numel() for p in model.parameters())
print(f"SkySense-EdgeNet Total Parameters: {total_params:,} ({total_params * 4 / (1024**2):.2f} MB in FP32)")

criterion = nn.HuberLoss(delta=1.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# 5. Training & Evaluation Loop
best_val_loss = float('inf')

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    start_t = time.time()
    
    for imgs, sensors, targets in train_loader:
        imgs, sensors, targets = imgs.to(DEVICE), sensors.to(DEVICE), targets.to(DEVICE)
        optimizer.zero_grad()
        preds = model(imgs, sensors)
        loss = criterion(preds, targets)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * imgs.size(0)
        
    train_loss /= len(train_dataset)
    scheduler.step()
    
    # Validation
    model.eval()
    val_loss = 0.0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for imgs, sensors, targets in test_loader:
            imgs, sensors, targets = imgs.to(DEVICE), sensors.to(DEVICE), targets.to(DEVICE)
            preds = model(imgs, sensors)
            loss = criterion(preds, targets)
            val_loss += loss.item() * imgs.size(0)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            
    val_loss /= len(test_dataset)
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    
    mae_hi_30m = mean_absolute_error(all_targets[:, 1], all_preds[:, 1])
    rmse_hi_30m = np.sqrt(mean_squared_error(all_targets[:, 1], all_preds[:, 1]))
    r2_hi_30m = r2_score(all_targets[:, 1], all_preds[:, 1])
    
    print(f"Epoch [{epoch}/{EPOCHS}] ({time.time()-start_t:.1f}s) | "
          f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
          f"30m Heat-Index MAE: {mae_hi_30m:.3f} C, RMSE: {rmse_hi_30m:.3f} C, R2: {r2_hi_30m:.4f}")
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), MODEL_SAVE_PATH)

print(f"\nTraining complete! Best model saved to: {MODEL_SAVE_PATH}")