# Local Run Commands

Quick commands to set up and run the project locally.

---

## 1. Clone the Repository
```bash
git clone https://github.com/gopiprasanna5/HAR.git
cd HAR
```

## 2. Create & Activate a Virtual Environment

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

## 3. Install Dependencies

**CPU:**
```bash
pip install --upgrade pip
pip install fastapi uvicorn python-multipart ultralytics lapx onnxruntime opencv-python pandas numpy yt-dlp imageio-ffmpeg
```

**NVIDIA CUDA GPU (optional):**
```bash
pip install --upgrade pip
pip install fastapi uvicorn python-multipart ultralytics lapx onnxruntime-gpu opencv-python pandas numpy yt-dlp imageio-ffmpeg
```

## 4. Start the Web App
```bash
python -u app.py
```

Open in your browser:
```text
http://127.0.0.1:8000
```

## 5. Quick CLI Pose Test on a Video or Image
```bash
yolo pose predict model=yolo11n-pose.pt source=data/raw_videos/people-detection.mp4 save=True
```

## 6. Key Local Files
| Path | Description |
| :--- | :--- |
| `app.py` | Local FastAPI + Bootstrap 5 web application |
| `yolo11n-pose.pt` | Stage 1 person detector & 17-keypoint pose model |
| `models/dl/stgcn_attn.pt` | Attention ST-GCN PyTorch checkpoint |
| `models/export/stgcn_attn_fp32.onnx` | ONNX FP32 action recognition model |
| `models/export/stgcn_attn_int8.onnx` | Compact ONNX INT8 action recognition model |
| `models/export/stgcn_attn_fp16.engine` | TensorRT FP16 engine (NVIDIA GPU) |
| `outputs/videos/end_to_end_demo.mp4` | Pre-generated annotated demo video |
