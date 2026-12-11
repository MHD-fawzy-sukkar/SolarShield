# Thermal Training Validation Benchmark — `aspect_96x160_ch1`

- **Input Mode:** `aspect_96x160` | **Channels:** `1` | **Seed:** `42`

| Model | Best Epoch | Val Macro-F1 | Val Acc | Params | Size (MB) | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| efficientnet_b0 | 25 | **0.7372** | 0.8501 | 4,022,344 | 15.63 | 895.9 |
| densenet121 | 34 | **0.7303** | 0.8498 | 6,959,884 | 27.13 | 1294.7 |
| mobilenet_v3_large | 31 | **0.7254** | 0.8431 | 4,217,116 | 16.28 | 632.1 |
| resnet18 | 32 | **0.7149** | 0.8395 | 11,176,396 | 42.71 | 540.0 |
| resnet34 | 34 | **0.7110** | 0.8388 | 21,284,556 | 81.33 | 1013.1 |
| compact_cnn | 30 | **0.5447** | 0.6866 | 616,748 | 2.37 | 760.2 |
