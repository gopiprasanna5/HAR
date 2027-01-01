# Lightweight Spatio-Temporal Framework for Multi-Person Detection & Action Recognition

End-to-end multi-person detection, tracking, pose estimation, and skeleton-based action recognition using **YOLO11n-Pose + ByteTrack + Attention ST-GCN (TAM + GAT)**, served through a local **FastAPI + Bootstrap 5** web interface.

Recognized action classes (6): `Sit down`, `Stand up`, `Falling down`, `Punching/slapping`, `Kicking`, and `Walking towards`.

---

## Prerequisites

- **Git**
- **Python 3.10 or 3.11** (tested on Python 3.11.9)
- *(Optional)* **FFmpeg** — needed only to re-encode output videos to H.264 for inline browser playback. Without it, videos are saved in `mp4v` format and remain downloadable via the **Download Annotated MP4** button.
- *(Optional)* **NVIDIA GPU + CUDA** — accelerates YOLO11n-Pose and ONNX Runtime (`onnxruntime-gpu`). Without a GPU, the app automatically runs on CPU.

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

**CPU (default):**
```bash
pip install --upgrade pip
pip install fastapi uvicorn python-multipart ultralytics lapx onnxruntime opencv-python pandas numpy yt-dlp imageio-ffmpeg
```

**NVIDIA CUDA GPU (optional):**
Replace `onnxruntime` with `onnxruntime-gpu`:
```bash
pip install --upgrade pip
pip install fastapi uvicorn python-multipart ultralytics lapx onnxruntime-gpu opencv-python pandas numpy yt-dlp imageio-ffmpeg
```

### 4. *(Optional)* Install FFmpeg for inline H.264 video playback

- **Windows (winget):** `winget install Gyan.FFmpeg`
- **Ubuntu / Debian:** `sudo apt update && sudo apt install -y ffmpeg`
- **macOS (Homebrew):** `brew install ffmpeg`

Restart your terminal after installing FFmpeg so it is available on `PATH`.

### 5. Start the web application

```bash
python -u app.py
```

The server starts on `http://0.0.0.0:8000` and loads all models directly from the local `models/` directory.

### 6. Open the app in your browser

Visit:

```text
http://127.0.0.1:8000
```

You should see **`Models Ready`** (green badge) in the top-right header.

---

## Using the Web Interface

- **Video Mode:**
  - Choose **`1. Built-in (Sample Video)`** (`people-detection.mp4` or `end_to_end_demo.mp4`), **`2. Own Case (Upload Video)`** (`.mp4`, `.avi`), or **`3. YouTube URL (Fetch & Process)`** (paste a public `youtube.com` or `youtu.be` link to download up to 720p MP4 and process it locally).
  - Select Stage 2 precision: **ONNX FP32** or **ONNX INT8**.
  - Adjust **Detection Confidence** (default `0.10` for ByteTrack two-stage tracking) and **Max Frames** (default `180`).
  - Click **Run Detection, Tracking & Action Recognition**.
- **Image Mode:**
  - Upload a `.jpg` or `.png` image to run **YOLO11n-Pose** person detection and 17 COCO keypoint estimation.

---

## Repository Structure

```text
├── app.py                              # FastAPI + Bootstrap 5 web application
├── yolo11n-pose.pt                     # Pre-trained YOLO11n-Pose model (Stage 1)
├── data/
│   └── raw_videos/
│       └── people-detection.mp4        # Built-in sample multi-person video
├── models/
│   ├── ml/                             # Trained ML baseline models (.joblib)
│   ├── dl/                             # Trained PyTorch models (.pt)
│   └── export/                         # Exported ONNX (.onnx) & TensorRT (.engine) models
├── logs/                               # CSV log files
├── outputs/
│   ├── plots/                          # Generated plots (.png)
│   └── videos/
│       └── end_to_end_demo.mp4         # Sample annotated output video
├── PROJECT_BLUEPRINT.md                # Architecture & project specification
├── RUN_COMMANDS.md                     # Quick local command reference
└── MTech_Thesis_Complete_Report.docx   # Project report
```

---

## Troubleshooting

- **Slow video processing on CPU:** Reduce **Max Frames** (e.g., `60`–`90`) in the UI, or switch Stage 2 precision to **ONNX FP32** (often faster than INT8 on CPUs without INT8 vector instructions).
- **Annotated video doesn't play inline in browser:** Install `ffmpeg` (Step 4) for H.264 re-encoding, or click **Download Annotated MP4** to play it in a media player (e.g., VLC).
- **Port `8000` already in use:** Stop the existing process using port `8000`, or update `port=8000` on the last line of `app.py`.
- **TensorRT `.engine` file:** The web app uses the portable `.onnx` models in `models/export/`; TensorRT `.engine` files are hardware-specific to the NVIDIA GPU architecture they were built on.
