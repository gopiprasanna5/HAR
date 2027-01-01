# Live Web UI Guide (HTML + CSS + JS + Bootstrap 5.3 + FastAPI on Colab)

A custom, modern **HTML5 + CSS3 + Vanilla JS + Bootstrap 5.3** frontend backed by **FastAPI** running completely on **Google Colab (Tesla T4 GPU)** — zero load on your local PC — exposed via a free, zero-signup **Cloudflare HTTPS Tunnel** (`https://xxxx.trycloudflare.com`).

## Features Included
- **Instant-load Bootstrap 5.3 UI:** Gradient header with live model status badge, clean card layout, and zero Gradio overhead.
- **Video / Image Radio Toggle:** Smooth client-side pill toggle between **Multi-Person Video Action Recognition** and **Single-Image Pose Estimation**.
- **Drag-and-Drop Uploads:** Upload your own `.mp4`/`.avi` videos or `.jpg`/`.png` images (or use the built-in `people-detection.mp4` sample clip).
- **Live Inference & H.264 Playback:** Runs `YOLO11n-Pose + ByteTrack + Attention ST-GCN (ONNX FP32 CUDA or INT8 CPU)`, displays stat pills (`Frames`, `Track IDs`, `Stage 1 ms`, `E2E FPS`), action distribution table, and downloadable annotated MP4.
- **Experimental Results & 100%-Width Plots:** Clean dark-header Bootstrap tables (`Phase 2 ML`, `Phase 3 DL`, `Study 3 Occlusion`, `Study 4 Quantization / TensorRT 11.5 FP16`, `Study 2 Tracking`) plus all 5 plots stacked at **100% full width** with **click-to-zoom lightbox** (zero overlapping labels).

## Launch Anytime From Google Colab (3 Quick Steps)

### Step 1: Turn On T4 GPU & Install Packages
In Colab: **`Runtime` → `Change runtime type` → `T4 GPU` → `Save`**, then run:
```python
from google.colab import drive
drive.mount('/content/drive')
!pip install -q fastapi uvicorn python-multipart ultralytics lapx onnxruntime-gpu opencv-python-headless pandas numpy
!wget -q -O /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
!chmod +x /usr/local/bin/cloudflared
```

### Step 2: Start FastAPI + Cloudflare Tunnel
```python
import subprocess, time, re
!pkill -f colab_bootstrap_app.py 2>/dev/null || true
!pkill -f cloudflared 2>/dev/null || true
app_log = open("/content/webapp.log", "w")
subprocess.Popen(["python", "-u", "/content/drive/MyDrive/HAR_STGCN_Project_Results/colab_bootstrap_app.py"], stdout=app_log, stderr=subprocess.STDOUT)
time.sleep(3)
cf_log = open("/content/cloudflared.log", "w")
subprocess.Popen(["cloudflared", "tunnel", "--url", "http://127.0.0.1:8000", "--no-autoupdate"], stdout=cf_log, stderr=subprocess.STDOUT)
for _ in range(30):
    time.sleep(1)
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open("/content/cloudflared.log").read())
    if m:
        print("LIVE URL:", m.group(0))
        break
```

### Step 3: Open the Live Link
Click the printed `https://xxxx.trycloudflare.com` URL on any laptop or phone (keep the Colab tab open while presenting).

## Saved Permanently in Google Drive
- `My Drive/HAR_STGCN_Project_Results/colab_bootstrap_app.py` (`40 KB`)
- `My Drive/HAR_STGCN_Project_Results/HAR_STGCN_Light_Results.zip` (`58.1 MB` — auto-restored on startup)
