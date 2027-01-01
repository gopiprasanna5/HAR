# Lightweight Spatio-Temporal Framework for Multi-Person Detection & Action Recognition

End-to-end multi-person detection, tracking, pose estimation, and skeleton-based action recognition using **YOLO11n-Pose + ByteTrack + Attention ST-GCN (TAM + GAT)**, served through a local **FastAPI + Bootstrap 5** web UI.

> **No Google Colab required to run locally.** All trained models, ONNX exports, evaluation plots, CSV logs, and a sample video are included in this repository.

---

## Highlights & Measured Results

Trained on the public **NTU RGB+D 60 2D skeleton dataset** (`ntu60_2d.pkl`, COCO-17 format, official `xsub` split) across **6 classes**: `Sit down`, `Stand up`, `Falling down`, `Punching/slapping`, `Kicking`, and `Walking towards`.

| Stage / Model | Top-1 Acc (%) | Macro F1 | Size (MB) | Latency / Speed (Colab T4) |
| --- | ---: | ---: | ---: | --- |
| Best ML Baseline (`XGBoost`, 104 kinematic features) | 82.91 | 0.8248 | 5.37 | 0.0139 ms/win |
| Best Deep Model (`stgcn_attn`, TAM + GAT) | **91.57** | **0.9142** | 5.39 | 6.698 ms (PyTorch FP32) |
| ONNX Runtime FP32 (`stgcn_attn_fp32.onnx`) | 91.57 | — | 5.35 | 2.445 ms (408.9 FPS) |
| ONNX Runtime INT8 (`stgcn_attn_int8.onnx`, CPU) | 89.13 | — | **1.43** | 48.883 ms (20.5 FPS) |
| TensorRT FP16 (`stgcn_attn_fp16.engine`) | 91.57 | — | 6.64 | **0.996 ms (1,003.9 FPS)** |

See [RESULTS_REPORT.md](RESULTS_REPORT.md) for full ablation tables (ML baselines, DL architectures, occlusion robustness, tracking, and quantization).

---

## Prerequisites

- **Git**
- **Python 3.10 or 3.11** (tested on Python 3.11.9)
- *(Optional)* **FFmpeg** — needed only to re-encode output videos to H.264 for inline browser playback. Without it, videos are saved as `mp4v` and remain downloadable via the UI's **Download Annotated MP4** button.
- *(Optional)* **NVIDIA GPU + CUDA** — speeds up YOLO11n-Pose and ONNX Runtime (`onnxruntime-gpu`). Without a GPU, the app automatically runs on CPU.

---

## Steps to Run After Cloning From Git

### 1. Clone the repository

```bash
git clone https://github.com/gopiprasanna5/HAR.git
cd HAR
```

### 2. Create and activate a virtual environment (recommended)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

**CPU (works on any laptop/PC):**
```bash
pip install --upgrade pip
pip install fastapi uvicorn python-multipart ultralytics lapx onnxruntime opencv-python pandas numpy
```

**NVIDIA CUDA GPU (optional):**
Replace `onnxruntime` with `onnxruntime-gpu`:
```bash
pip install --upgrade pip
pip install fastapi uvicorn python-multipart ultralytics lapx onnxruntime-gpu opencv-python pandas numpy
```

### 4. *(Optional)* Install FFmpeg for inline H.264 video playback

- **Windows (winget):** `winget install Gyan.FFmpeg`
- **Ubuntu / Debian:** `sudo apt update && sudo apt install -y ffmpeg`
- **macOS (Homebrew):** `brew install ffmpeg`

Restart your terminal after installing FFmpeg so it is picked up on `PATH`.

### 5. Start the web application

```bash
python -u colab_bootstrap_app.py
```

The server starts on `http://0.0.0.0:8000` and automatically detects all local models in `models/` (no Google Drive or Colab paths are used).

### 6. Open the app in your browser

Visit:

```text
http://127.0.0.1:8000
```

You should see **`Models Ready`** (green badge) in the top-right header.

---

## Using the Web Interface

- **Video Mode:**
  - Choose **`1. Built-in (Sample Video)`** (`people-detection.mp4` or `end_to_end_demo.mp4`) or **`2. Own Case (Upload Video)`** (`.mp4`, `.avi`).
  - Select Stage 2 precision: **ONNX FP32** (higher accuracy) or **ONNX INT8** (compact `1.43 MB` model).
  - Adjust **Detection Confidence** (default `0.10` for ByteTrack two-stage tracking) and **Max Frames** (default `180`).
  - Click **Run Detection, Tracking & Action Recognition**. Results include the annotated video, frame/ID/FPS metrics, action distribution table, and full experimental results + plots.
- **Image Mode:**
  - Upload a `.jpg` or `.png` image to run **YOLO11n-Pose** person detection and 17 COCO keypoint estimation.

---

## Repository Structure

```text
├── colab_bootstrap_app.py              # FastAPI + Bootstrap 5 web app (runs locally or on Colab)
├── yolo11n-pose.pt                     # Pre-trained YOLO11n-Pose detector (Stage 1)
├── data/
│   └── raw_videos/
│       └── people-detection.mp4        # Built-in sample multi-person video
├── models/
│   ├── ml/                             # SVM, Random Forest, XGBoost, kinematic scaler (.joblib)
│   ├── dl/                             # 5 trained PyTorch models (.pt)
│   └── export/                         # ONNX FP32/INT8 (.onnx) & TensorRT FP16 (.engine)
├── logs/                               # Measured CSV benchmark tables
├── outputs/
│   ├── plots/                          # 5 evaluation & ablation plots (.png)
│   └── videos/
│       └── end_to_end_demo.mp4         # Pre-generated annotated demo video
├── RESULTS_REPORT.md                   # Complete empirical evaluation report
├── PROJECT_BLUEPRINT.md                # Full architecture & research blueprint
├── COLAB_UI_GUIDE.md                   # Optional guide to host the UI on Colab T4 + Cloudflare
├── RUN_COMMANDS.md                     # Optional Colab training & export commands
└── MTech_Thesis_Complete_Report.docx   # Full thesis report
```

---

## Troubleshooting

- **Slow video processing on CPU:** Running `YOLO11n-Pose` + per-frame `ST-GCN` ONNX inference on CPU is much slower than on a GPU. Reduce **Max Frames** (e.g., `60`–`90`) in the UI, or use **ONNX FP32** (on many CPUs without INT8 vector instructions, FP32 runs faster than INT8).
- **Annotated video doesn't play inline in browser:** Install `ffmpeg` (Step 4) so the app can re-encode OpenCV's `mp4v` output to H.264, or click **Download Annotated MP4** to view it in a media player (e.g., VLC).
- **Port `8000` already in use:** Stop the existing Python server running on port `8000`, or change `port=8000` on the last line of `colab_bootstrap_app.py`.
- **Running on Google Colab instead (GPU / TensorRT):** See [COLAB_UI_GUIDE.md](COLAB_UI_GUIDE.md) and [RUN_COMMANDS.md](RUN_COMMANDS.md).
- **Note on `models/export/stgcn_attn_fp16.engine`:** TensorRT `.engine` files are hardware-specific (built on a Colab Tesla T4 GPU). The web app uses the portable `.onnx` files instead.
