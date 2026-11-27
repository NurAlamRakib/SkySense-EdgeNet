# SkySense-EdgeNet

**Multi-Modal Campus and Urban Micro-Weather and Heat-Stress Forecasting Using Edge Vision and Sensor Fusion**

- **Author:** Nur Alam Rakib (NUIST)
- **60m Temp MAE:** `0.9500 °C` (`R² = 0.7621`) — **18.2% error reduction** over Sensor-Only baseline
- **60m Heat-Index MAE:** `0.9375 °C` (`R² = 0.7936`)
- **ONNX FP32 Efficiency:** `0.33 MB` size | `1.07 ms` CPU latency (`934.6 FPS`)

## Repository Structure
- `prepare_dataset.py`: Synchronizes sky imagery with weather/irradiance telemetry and computes Rothfusz Heat Index targets.
- `train_skysense.py`: Trains `SkySense-EdgeNet` (MobileNetV3-Small + Sensor MLP + Gated Fusion).
- `evaluate_and_quantize.py`: Runs unimodal ablation baselines, exports ONNX FP32/INT8 models, and benchmarks CPU latency.
- `skysense_edgenet.pth`: Trained PyTorch checkpoint.
- `skysense_fp32.onnx` & `skysense_int8.onnx`: Edge-ready ONNX models.
- `paper_figures/`: High-resolution 300 DPI manuscript figures.
