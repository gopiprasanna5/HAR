# Lightweight Spatio-Temporal Framework for Multi-Person Detection & Action Recognition

End-to-end implementation of [PROJECT_BLUEPRINT.md](PROJECT_BLUEPRINT.md), including:
- **Modular Python pipeline (`src/`)** — fully runnable end-to-end locally or on any machine
- **Google Colab notebooks (`notebooks/`)** — ready for T4 GPU training and optional TensorRT FP16/INT8 builds
- **Empirical results (`RESULTS_REPORT.md`)** — real measured metrics, plots, ONNX models, and annotated multi-person demo video

## Dataset

Uses the **public, no-approval NTU RGB+D 60 2D skeleton dataset** (`ntu60_2d.pkl`, COCO-17 format) from OpenMMLab (`https://download.openmmlab.com/mmaction/v1.0/skeleton/data/ntu60_2d.pkl`) with official Cross-Subject (`xsub`) split across 6 core surveillance/safety classes (`Sit down`, `Stand up`, `Falling down`, `Punching/slapping`, `Kicking`, `Walking towards`), plus `people-detection.mp4` for Stage 1 multi-person tracking & live end-to-end demo.

## Structure

```text
├── PROJECT_BLUEPRINT.md
├── RESULTS_REPORT.md             # Generated empirical summary (real runs)
├── requirements.txt
├── src/
│   ├── config.py                 # Paths, COCO-17 topology, hyperparameters
│   ├── preprocessing.py          # Phase 1: Download, clean, normalize, window (2, 30, 17)
│   ├── kinematic_features.py     # Phase 2: 104-dim kinematic feature extractor
│   ├── train_ml_baselines.py     # Phase 2: SVM, Random Forest, XGBoost
│   ├── models.py                 # Phase 3: ST-GCN (+TAM/GAT) & 1D-CNN+BiLSTM+TAM
│   ├── train_dl_models.py        # Phase 3: Train 5 DL models + Study 3 occlusion ablation
│   ├── export_and_benchmark.py   # Phase 4: ONNX export, onnxsim, ORT FP32/INT8 + Study 4
│   ├── run_pipeline_demo.py      # End-to-end YOLO11n-Pose + ByteTrack + ST-GCN ONNX + Study 2
│   └── generate_report.py        # Builds RESULTS_REPORT.md from logs/*.csv
├── notebooks/                    # 4 Google Colab T4 notebooks (including optional TensorRT)
├── data/                         # Downloaded datasets & processed .npz tensors
├── models/                       # Trained ML (.joblib), DL (.pt), and ONNX (.onnx) models
├── outputs/                      # Annotated videos & evaluation plots
└── logs/                         # Measured CSV/JSON benchmark tables
```

## Run Full Pipeline Locally

```powershell
python -m src.preprocessing
python -m src.train_ml_baselines
python -m src.train_dl_models --epochs 20 --batch-size 128
python -m src.export_and_benchmark
python -m src.run_pipeline_demo
python -m src.generate_report
```

## Optional TensorRT (Colab T4 GPU)

TensorRT requires an NVIDIA GPU (CUDA + cuDNN). To build `.engine` FP16/INT8 files from the exported ONNX graph, open `notebooks/04_phase4_quantization_and_ablations.ipynb` in Google Colab with a **T4 GPU** runtime.
