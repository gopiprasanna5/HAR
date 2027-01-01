"""FastAPI + HTML/CSS/JS/Bootstrap 5 Web App for Multi-Person Action Recognition.

Runs locally using pre-trained YOLO11n-Pose and Attention ST-GCN ONNX models,
serving a responsive Bootstrap 5 frontend.
"""

from __future__ import annotations

import base64
import hashlib
import shutil
import subprocess
import time
import urllib.request
from urllib.parse import urlparse
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT / "web_app"
PLOTS_DIR = ROOT / "outputs" / "plots"
OUT_VID_DIR = APP_DIR / "outputs"
OUT_VID_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_VIDEO_URL = (
    "https://github.com/intel-iot-devkit/sample-videos/raw/master/people-detection.mp4"
)
SAMPLE_VIDEO_PATH = ROOT / "data" / "raw_videos" / "people-detection.mp4"

CLASS_NAMES = [
    "Sit down",
    "Stand up",
    "Falling down",
    "Punching/slapping",
    "Kicking",
    "Walking towards",
]
COCO_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]
COCO_L_SHOULDER, COCO_R_SHOULDER = 5, 6
COCO_L_HIP, COCO_R_HIP = 11, 12
CONF_KP_THR = 0.25
WIN_SIZE = 30
EPS = 1e-5


def ensure_artifacts() -> bool:
    ROOT.mkdir(parents=True, exist_ok=True)
    SAMPLE_VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
    onnx_fp32 = ROOT / "models" / "export" / "stgcn_attn_fp32.onnx"
    if not SAMPLE_VIDEO_PATH.exists():
        try:
            req = urllib.request.Request(SAMPLE_VIDEO_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(SAMPLE_VIDEO_PATH, "wb") as f:
                f.write(r.read())
        except Exception as exc:
            print(f"[WARN] Sample video fetch failed: {exc}", flush=True)
    return onnx_fp32.exists()


MODELS_READY = ensure_artifacts()

_POSE_MODEL: YOLO | None = None
_ORT_SESSIONS: dict[str, ort.InferenceSession] = {}


def get_pose_model() -> YOLO:
    global _POSE_MODEL
    if _POSE_MODEL is None:
        pose_model = ROOT / "yolo11n-pose.pt"
        _POSE_MODEL = YOLO(str(pose_model if pose_model.exists() else "yolo11n-pose.pt"))
    return _POSE_MODEL


def get_action_session(precision: str) -> ort.InferenceSession | None:
    key = "int8" if precision.lower() == "int8" else "fp32"
    if key in _ORT_SESSIONS:
        return _ORT_SESSIONS[key]
    if key == "int8":
        path = ROOT / "models" / "export" / "stgcn_attn_int8.onnx"
        providers = ["CPUExecutionProvider"]
    else:
        path = ROOT / "models" / "export" / "stgcn_attn_fp32.onnx"
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers()
            else ["CPUExecutionProvider"]
        )
    if not path.exists():
        return None
    sess = ort.InferenceSession(str(path), providers=providers)
    _ORT_SESSIONS[key] = sess
    return sess


def preprocess_window(xy_seq: np.ndarray, sc_seq: np.ndarray) -> np.ndarray:
    valid = sc_seq >= CONF_KP_THR
    out = xy_seq.astype(np.float32).copy()
    out[~valid] = 0.0
    out_v = valid.copy()
    for j in range(17):
        idx = np.where(valid[:, j])[0]
        if len(idx) < 2:
            continue
        for a, b in zip(idx[:-1], idx[1:]):
            gap = b - a - 1
            if 1 <= gap <= 5:
                for c in range(2):
                    out[a + 1 : b, j, c] = np.linspace(out[a, j, c], out[b, j, c], gap + 2)[1:-1]
                out_v[a + 1 : b, j] = True

    norm = np.zeros_like(out, dtype=np.float32)
    for t in range(out.shape[0]):
        fv = out_v[t]
        if fv.sum() < 2:
            continue
        root = (
            0.5 * (out[t, COCO_L_HIP] + out[t, COCO_R_HIP])
            if (fv[COCO_L_HIP] and fv[COCO_R_HIP])
            else out[t, fv].mean(axis=0)
        )
        if fv[COCO_L_SHOULDER] and fv[COCO_R_SHOULDER]:
            neck = 0.5 * (out[t, COCO_L_SHOULDER] + out[t, COCO_R_SHOULDER])
            scale = float(np.linalg.norm(neck - root))
        else:
            scale = 0.0
        if scale < 1e-2:
            ys = out[t, fv, 1]
            scale = float(ys.max() - ys.min())
        if scale < 1e-2:
            scale = 1.0
        norm[t, fv] = (out[t, fv] - root) / (scale + EPS)
    return np.clip(norm, -10.0, 10.0).transpose(2, 0, 1)[None, ...].astype(np.float32)


def draw_person(frame, box, xy, cf, tid, label, color=(37, 99, 235)):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    for a, b in COCO_EDGES:
        if cf[a] >= CONF_KP_THR and cf[b] >= CONF_KP_THR:
            cv2.line(frame, (int(xy[a, 0]), int(xy[a, 1])), (int(xy[b, 0]), int(xy[b, 1])), (16, 185, 129), 2)
    for j in range(17):
        if cf[j] >= CONF_KP_THR:
            cv2.circle(frame, (int(xy[j, 0]), int(xy[j, 1])), 3, (239, 68, 68), -1)
    text = f"ID {tid} | {label}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    ty = max(th + 8, y1 - 6)
    cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), color, -1)
    cv2.putText(frame, text, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)


YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "music.youtube.com",
}


def is_valid_youtube_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False
    return (
        parsed.scheme in {"http", "https"}
        and (parsed.hostname or "").lower() in YOUTUBE_HOSTS
    )


def download_youtube_video(url: str) -> tuple[Path, str]:
    clean_url = url.strip()
    if not is_valid_youtube_url(clean_url):
        raise ValueError("Please enter a valid YouTube URL (youtube.com or youtu.be).")
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp is not installed. Run: pip install yt-dlp") from exc

    url_key = hashlib.sha1(clean_url.encode("utf-8")).hexdigest()[:12]
    cached = sorted(OUT_VID_DIR.glob(f"yt_{url_key}.*"))
    if cached and cached[0].stat().st_size > 0:
        try:
            with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True}) as ydl:
                info = ydl.extract_info(clean_url, download=False)
                title = str(info.get("title") or "YouTube video")
        except Exception:
            title = "YouTube video (cached)"
        return cached[0], title

    out_tmpl = str(OUT_VID_DIR / f"yt_{url_key}.%(ext)s")
    ydl_opts = {
        # Prefer H.264 (avc1) video-only MP4 (handles YouTube Shorts and avoids ffmpeg/AV1 issues).
        "format": (
            "bestvideo[ext=mp4][vcodec^=avc1][height<=720]/"
            "bestvideo[ext=mp4][vcodec^=avc1][width<=720]/"
            "best[ext=mp4][height<=720]/"
            "bestvideo[ext=mp4][height<=720]/"
            "bestvideo[ext=mp4][width<=720]/"
            "best[ext=mp4]/"
            "bestvideo/"
            "best"
        ),
        "outtmpl": out_tmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 30,
        "retries": 2,
        "max_filesize": 150 * 1024 * 1024,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(clean_url, download=True)
            title = str(info.get("title") or "YouTube video")
            prepared = Path(ydl.prepare_filename(info))
    except Exception as exc:
        raise RuntimeError(f"Failed to fetch YouTube video: {exc}") from exc

    if prepared.exists():
        return prepared, title
    matches = sorted(OUT_VID_DIR.glob(f"yt_{url_key}.*"))
    if matches:
        return matches[0], title
    raise RuntimeError("YouTube download completed, but the video file could not be located.")


def get_ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def reencode_h264(src: Path, dst: Path) -> Path:
    ffmpeg_exe = get_ffmpeg_exe()
    if not ffmpeg_exe:
        return src
    try:
        subprocess.run(
            [
                ffmpeg_exe, "-y", "-i", str(src),
                "-c:v", "libx264", "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(dst),
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        return dst
    except Exception:
        return src


def load_table(filename: str) -> list[dict]:
    p = ROOT / "logs" / filename
    if not p.exists():
        return []
    try:
        return pd.read_csv(p).to_dict(orient="records")
    except Exception:
        return []


def load_occlusion_table() -> list[dict]:
    p = ROOT / "logs" / "phase3_occlusion_ablation.csv"
    if not p.exists():
        return []
    try:
        df = pd.read_csv(p)
        pivot = df.pivot(index="Model", columns="Dropout (%)", values="Top-1 Acc (%)")
        pivot = pivot.reindex(sorted(pivot.columns), axis=1)
        pivot.columns = [f"{int(c)}% drop" for c in pivot.columns]
        if "10% drop" in pivot.columns:
            pivot = pivot.sort_values(by="10% drop", ascending=False)
        return pivot.reset_index().to_dict(orient="records")
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Bootstrap 5 + Custom CSS + Vanilla JS Frontend
# ---------------------------------------------------------------------------
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>HAR ST-GCN | Multi-Person Action Recognition</title>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet" />
  <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css" rel="stylesheet" />
  <style>
    :root {
      --navy: #142847;
      --teal: #0f766e;
      --teal-soft: #e6f5f3;
      --bg: #f4f7fb;
      --border: #dde4ee;
      --text: #1e293b;
      --muted: #64748b;
    }
    body {
      background: var(--bg);
      color: var(--text);
      font-family: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    }
    .topbar {
      background: linear-gradient(120deg, var(--navy) 0%, #1d4ed8 55%, var(--teal) 100%);
      color: #fff;
      padding: 1.5rem 0;
      box-shadow: 0 4px 18px rgba(20, 40, 71, 0.16);
    }
    .brand-badge {
      background: rgba(255,255,255,0.16);
      border: 1px solid rgba(255,255,255,0.28);
      border-radius: 999px;
      font-size: 0.78rem;
      padding: 0.25rem 0.75rem;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .status-dot {
      width: 8px; height: 8px; border-radius: 50%; background: #34d399;
      display: inline-block;
    }
    .mode-switcher .btn-check:checked + .btn {
      background: var(--navy);
      border-color: var(--navy);
      color: #fff;
      box-shadow: 0 4px 12px rgba(20,40,71,0.22);
    }
    .mode-switcher .btn {
      border: 1.5px solid #cbd5e1;
      background: #fff;
      color: var(--navy);
      font-weight: 600;
      padding: 0.65rem 1.6rem;
      border-radius: 10px !important;
      transition: all 0.18s ease;
    }
    .card-modern {
      background: #fff;
      border: 1px solid var(--border);
      border-radius: 14px;
      box-shadow: 0 3px 14px rgba(15, 23, 42, 0.04);
    }
    .section-title {
      font-weight: 700;
      color: var(--navy);
      border-left: 4px solid var(--teal);
      padding-left: 12px;
      margin-bottom: 1rem;
    }
    .dropzone {
      border: 2px dashed #b9c7da;
      background: #f8fafc;
      border-radius: 12px;
      padding: 1.5rem 1rem;
      text-align: center;
      cursor: pointer;
      transition: all 0.18s ease;
    }
    .dropzone:hover, .dropzone.drag {
      border-color: var(--teal);
      background: var(--teal-soft);
    }
    .btn-run {
      background: linear-gradient(120deg, var(--navy), var(--teal));
      border: none;
      color: #fff;
      font-weight: 600;
      padding: 0.72rem 1.2rem;
      border-radius: 10px;
      transition: transform 0.12s ease, opacity 0.12s ease;
    }
    .btn-run:hover { opacity: 0.94; color: #fff; transform: translateY(-1px); }
    .btn-run:disabled { opacity: 0.65; }
    .media-frame {
      background: #0f172a;
      border-radius: 12px;
      overflow: hidden;
      min-height: 290px;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .media-frame video, .media-frame img {
      width: 100%;
      max-height: 460px;
      object-fit: contain;
      display: block;
    }
    .placeholder-txt { color: #94a3b8; text-align: center; padding: 2rem; }
    .stat-pill {
      background: #f1f5f9;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.65rem 0.9rem;
    }
    .stat-pill .val { font-weight: 700; font-size: 1.08rem; color: var(--navy); }
    .stat-pill .lbl { font-size: 0.76rem; color: var(--muted); }
    .table-clean thead th {
      background: var(--navy);
      color: #fff;
      font-size: 0.82rem;
      font-weight: 600;
      border: none;
      white-space: nowrap;
    }
    .table-clean tbody td { font-size: 0.86rem; vertical-align: middle; }
    .plot-card img {
      width: 100%;
      height: auto;
      display: block;
      border-radius: 0 0 12px 12px;
      cursor: zoom-in;
    }
    .plot-card .card-header {
      background: #f8fafc;
      border-bottom: 1px solid var(--border);
      font-weight: 600;
      color: var(--navy);
      border-radius: 12px 12px 0 0 !important;
    }
    footer { color: var(--muted); font-size: 0.82rem; }
  </style>
</head>
<body>

  <!-- Top Header -->
  <header class="topbar mb-4">
    <div class="container">
      <div class="d-flex flex-wrap justify-content-between align-items-center gap-3">
        <div>
          <h1 class="h3 fw-bold mb-1">Lightweight Spatio-Temporal Multi-Person Action Recognition</h1>
          <div class="small opacity-75">YOLO11n-Pose &bull; ByteTrack &bull; Attention ST-GCN (TAM + GAT) &bull; ONNX &amp; TensorRT 11.5 FP16</div>
        </div>
        <div class="brand-badge">
          <span class="status-dot" id="statusDot"></span>
          <span id="statusText">Checking models...</span>
        </div>
      </div>
    </div>
  </header>

  <main class="container pb-5">

    <!-- Mode Toggle Radio Buttons -->
    <div class="d-flex flex-wrap align-items-center justify-content-between gap-3 mb-4">
      <div class="mode-switcher d-flex align-items-center gap-2" role="group" aria-label="Select Input Mode">
        <span class="text-muted fw-semibold small me-2">INPUT MODE:</span>
        <input type="radio" class="btn-check" name="inputMode" id="modeVideo" value="video" checked />
        <label class="btn" for="modeVideo"><i class="bi bi-camera-video me-1"></i> Video</label>

        <input type="radio" class="btn-check" name="inputMode" id="modeImage" value="image" />
        <label class="btn" for="modeImage"><i class="bi bi-image me-1"></i> Image</label>
      </div>
      <div class="small text-muted">
        <i class="bi bi-cpu me-1"></i> 6 Classes: Sit down, Stand up, Falling down, Punching/slapping, Kicking, Walking towards
      </div>
    </div>

    <!-- VIDEO SECTION -->
    <section id="videoSection" class="mb-5">
      <div class="card-modern p-4">
        <h4 class="section-title"><i class="bi bi-film me-2 text-teal"></i>Multi-Person Video Action Recognition</h4>
        <div class="row g-4">
          <div class="col-lg-5">
            <!-- Data Source Dropdown: 1. Built-in / 2. Own Case / 3. YouTube URL -->
            <div class="mb-3">
              <label for="videoSourceMode" class="form-label small fw-semibold text-muted mb-1">Video Source</label>
              <select class="form-select fw-medium" id="videoSourceMode">
                <option value="builtin" selected>1. Built-in (Sample Video)</option>
                <option value="own">2. Own Case (Upload Video)</option>
                <option value="youtube">3. YouTube URL (Fetch &amp; Process)</option>
              </select>
            </div>

            <!-- Built-in sample video selector -->
            <div class="mb-3" id="builtinVideoWrap">
              <label for="sampleVideoSelect" class="form-label small fw-semibold text-muted mb-1">Select Sample Video</label>
              <select class="form-select" id="sampleVideoSelect">
                <option value="people-detection.mp4" selected>people-detection.mp4 (Corridor multi-person clip)</option>
              </select>
            </div>

            <!-- Own case drag & drop uploader -->
            <div class="dropzone mb-3 d-none" id="videoDropzone" onclick="document.getElementById('videoFile').click()">
              <i class="bi bi-cloud-arrow-up fs-2 text-primary"></i>
              <div class="fw-semibold mt-1" id="videoFileName">Click or drag &amp; drop your video (.mp4, .avi)</div>
              <div class="small text-muted">Supports multi-person indoor/outdoor footage</div>
              <input type="file" id="videoFile" accept="video/*" class="d-none" />
            </div>

            <!-- YouTube URL input -->
            <div class="mb-3 d-none" id="youtubeUrlWrap">
              <label for="youtubeUrl" class="form-label small fw-semibold text-muted mb-1">YouTube Video URL</label>
              <div class="input-group">
                <span class="input-group-text bg-white text-danger"><i class="bi bi-youtube"></i></span>
                <input type="url" class="form-control" id="youtubeUrl" placeholder="https://www.youtube.com/watch?v=... or https://youtu.be/..." />
              </div>
              <div class="form-text small">Fetches a single public video (H.264 MP4, up to 720p, max 150 MB) and processes it locally.</div>
            </div>

            <div class="mb-3">
              <label class="form-label small fw-semibold text-muted mb-1">Stage 2 Action Model Precision</label>
              <div class="d-flex gap-3">
                <div class="form-check">
                  <input class="form-check-input" type="radio" name="precision" id="precFp32" value="fp32" checked />
                  <label class="form-check-label small" for="precFp32">ONNX FP32 (Fastest &amp; Best Accuracy)</label>
                </div>
                <div class="form-check">
                  <input class="form-check-input" type="radio" name="precision" id="precInt8" value="int8" />
                  <label class="form-check-label small" for="precInt8">ONNX INT8 (Compact)</label>
                </div>
              </div>
            </div>

            <div class="mb-3">
              <label for="imgszSelect" class="form-label small fw-semibold text-muted mb-1">Detection Speed / Resolution</label>
              <select class="form-select form-select-sm" id="imgszSelect">
                <option value="320" selected>Fast — 320px (Recommended for CPU)</option>
                <option value="416">Balanced — 416px</option>
                <option value="640">High Detail — 640px (Slow on CPU)</option>
              </select>
            </div>

            <div class="mb-3">
              <div class="d-flex justify-content-between small fw-semibold text-muted">
                <span>Detection Confidence</span><span id="vidConfVal">0.10</span>
              </div>
              <input type="range" class="form-range" id="vidConf" min="0.05" max="0.80" step="0.05" value="0.10" />
            </div>

            <div class="mb-4">
              <div class="d-flex justify-content-between small fw-semibold text-muted">
                <span>Max Frames to Process</span><span id="maxFramesVal">120</span>
              </div>
              <input type="range" class="form-range" id="maxFrames" min="30" max="450" step="30" value="120" />
            </div>

            <button class="btn btn-run w-100" id="runVideoBtn" onclick="runVideoInference()">
              <i class="bi bi-play-fill me-1"></i> Run Detection, Tracking &amp; Action Recognition
            </button>
            <div id="videoAlert" class="mt-3"></div>
          </div>

          <div class="col-lg-7">
            <div class="media-frame mb-3" id="videoOutputBox">
              <div class="placeholder-txt">
                <i class="bi bi-play-circle fs-1 d-block mb-2 opacity-50"></i>
                Annotated video output will appear here
              </div>
            </div>

            <div class="row g-2 mb-3 d-none" id="videoStatsRow">
              <div class="col-6 col-md-3"><div class="stat-pill"><div class="lbl">Frames</div><div class="val" id="vsFrames">-</div></div></div>
              <div class="col-6 col-md-3"><div class="stat-pill"><div class="lbl">Track IDs</div><div class="val" id="vsIds">-</div></div></div>
              <div class="col-6 col-md-3"><div class="stat-pill"><div class="lbl">Stage 1</div><div class="val" id="vsS1">-</div></div></div>
              <div class="col-6 col-md-3"><div class="stat-pill"><div class="lbl">E2E Speed</div><div class="val" id="vsFps">-</div></div></div>
            </div>

            <div id="videoDownloadWrap" class="mb-3 d-none">
              <a id="videoDownloadBtn" class="btn btn-sm btn-outline-primary" download>
                <i class="bi bi-download me-1"></i> Download Annotated MP4
              </a>
            </div>

            <div class="table-responsive" id="videoTableWrap"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- IMAGE SECTION -->
    <section id="imageSection" class="mb-5 d-none">
      <div class="card-modern p-4">
        <h4 class="section-title"><i class="bi bi-person-bounding-box me-2"></i>Single-Image Pose Estimation</h4>
        <div class="row g-4">
          <div class="col-lg-5">
            <div class="dropzone mb-3" id="imageDropzone" onclick="document.getElementById('imageFile').click()">
              <i class="bi bi-image fs-2 text-success"></i>
              <div class="fw-semibold mt-1" id="imageFileName">Click or drag &amp; drop an image (.jpg, .png)</div>
              <div class="small text-muted">Detects all people &amp; 17 COCO anatomical keypoints</div>
              <input type="file" id="imageFile" accept="image/*" class="d-none" />
            </div>

            <div class="mb-4">
              <div class="d-flex justify-content-between small fw-semibold text-muted">
                <span>Person Confidence Threshold</span><span id="imgConfVal">0.25</span>
              </div>
              <input type="range" class="form-range" id="imgConf" min="0.10" max="0.90" step="0.05" value="0.25" />
            </div>

            <button class="btn btn-run w-100" id="runImageBtn" onclick="runImageInference()">
              <i class="bi bi-search me-1"></i> Detect People &amp; 17 Keypoints
            </button>
            <div id="imageAlert" class="mt-3"></div>
          </div>

          <div class="col-lg-7">
            <div class="media-frame mb-3" id="imageOutputBox">
              <div class="placeholder-txt">
                <i class="bi bi-person-arms-up fs-1 d-block mb-2 opacity-50"></i>
                Annotated skeleton image will appear here
              </div>
            </div>
            <div id="imageStatsText" class="small fw-semibold text-muted mb-2"></div>
            <div class="table-responsive" id="imageTableWrap"></div>
            <div id="liveImageChartWrap" class="mt-3 d-none">
              <div class="border rounded p-3 bg-light">
                <div class="small fw-bold text-secondary mb-2">Live Detection Confidence per Person</div>
                <canvas id="imageConfChart" height="130"></canvas>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- LIVE PER-VIDEO ANALYTICS (generated dynamically from the video just processed) -->
    <section id="liveAnalysisSection" class="mb-5 d-none">
      <div class="card-modern p-4">
        <div class="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
          <h4 class="section-title mb-0"><i class="bi bi-activity me-2"></i>Live Video Analysis</h4>
          <span class="badge bg-success-subtle text-success border border-success-subtle" id="liveRunBadge">Generated from your video</span>
        </div>

        <div class="row g-4 mb-4">
          <div class="col-lg-4">
            <div class="border rounded p-3 h-100 bg-white">
              <h6 class="fw-bold text-secondary mb-2">Action Distribution (This Video)</h6>
              <div style="height:220px;"><canvas id="liveActionChart"></canvas></div>
            </div>
          </div>
          <div class="col-lg-4">
            <div class="border rounded p-3 h-100 bg-white">
              <h6 class="fw-bold text-secondary mb-2">Frame Latency (ms) &amp; FPS</h6>
              <div style="height:220px;"><canvas id="liveSpeedChart"></canvas></div>
            </div>
          </div>
          <div class="col-lg-4">
            <div class="border rounded p-3 h-100 bg-white">
              <h6 class="fw-bold text-secondary mb-2">Active Tracked People per Frame</h6>
              <div style="height:220px;"><canvas id="livePersonsChart"></canvas></div>
            </div>
          </div>
        </div>

        <h6 class="fw-bold text-secondary mb-2">Per-Person Track Summary (This Video)</h6>
        <div class="table-responsive mb-4" id="liveTrackTableWrap"></div>

        <!-- LIVE MODEL & ABLATION COMPARISONS ON THIS EXACT VIDEO -->
        <div class="border-top pt-4 mt-2">
          <div class="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
            <h5 class="section-title mb-0"><i class="bi bi-sliders2 me-2"></i>Live Comparisons on This Video</h5>
            <span class="badge bg-primary-subtle text-primary border border-primary-subtle">Computed live from your uploaded/YouTube video</span>
          </div>
          <div class="row g-4">
            <div class="col-lg-6">
              <div class="border rounded p-3 h-100 bg-white">
                <h6 class="fw-bold text-secondary mb-2">Quantization Comparison (ONNX FP32 vs INT8)</h6>
                <div style="height:190px;" class="mb-3"><canvas id="liveQuantChart"></canvas></div>
                <div class="table-responsive" id="liveQuantTableWrap"></div>
              </div>
            </div>
            <div class="col-lg-6">
              <div class="border rounded p-3 h-100 bg-white">
                <h6 class="fw-bold text-secondary mb-2">Tracking Comparison (High-Conf vs ByteTrack 2-Stage)</h6>
                <div style="height:190px;" class="mb-3"><canvas id="liveTrackCompChart"></canvas></div>
                <div class="table-responsive" id="liveTrackCompTableWrap"></div>
              </div>
            </div>
            <div class="col-12">
              <div class="border rounded p-3 bg-white">
                <h6 class="fw-bold text-secondary mb-2">Live Occlusion Robustness (Keypoint Dropout 0%&ndash;50% on This Video)</h6>
                <div style="height:220px;" class="mb-3"><canvas id="liveOccChart"></canvas></div>
                <div class="table-responsive" id="liveOccTableWrap"></div>
              </div>
            </div>
          </div>
          <div class="small text-muted mt-3">
            <i class="bi bi-info-circle me-1"></i>
            Note: <strong>Top-1 Accuracy</strong>, <strong>Macro F1</strong>, and <strong>Confusion Matrices</strong> require ground-truth labels and therefore apply only to the labelled NTU-60 dataset (available in the collapsed summary below).
          </div>
        </div>
      </div>
    </section>

    <!-- OFFLINE PRE-COMPUTED BENCHMARKS (clearly separated, collapsed by default) -->
    <section id="offlineBenchmarksSection" class="mb-4">
      <div class="accordion" id="offlineBenchmarkAccordion">
        <div class="accordion-item card-modern border overflow-hidden">
          <h2 class="accordion-header">
            <button class="accordion-button collapsed fw-semibold text-secondary" type="button" data-bs-toggle="collapse" data-bs-target="#offlineBenchmarkBody">
              <i class="bi bi-archive me-2"></i>
              Offline Model Benchmark Summary (Pre-computed from NTU-60 Dataset &mdash; not from your video)
            </button>
          </h2>
          <div id="offlineBenchmarkBody" class="accordion-collapse collapse" data-bs-parent="#offlineBenchmarkAccordion">
            <div class="accordion-body">
              <div class="alert alert-light border small text-muted mb-4">
                <i class="bi bi-info-circle me-1"></i>
                These tables and PNG plots come from offline training/evaluation on the labelled NTU-60 dataset (<code>logs/*.csv</code> and <code>outputs/plots/*.png</code>). They do <strong>not</strong> change when you run a custom video.
              </div>
              <div class="row g-4 mb-4">
                <div class="col-lg-6">
                  <h6 class="fw-bold text-secondary mb-2">Phase 2 &mdash; Kinematic ML Baselines (104 Features)</h6>
                  <div class="table-responsive" id="tblML"></div>
                </div>
                <div class="col-lg-6">
                  <h6 class="fw-bold text-secondary mb-2">Phase 3 &mdash; Deep Spatio-Temporal Models (25 Epochs)</h6>
                  <div class="table-responsive" id="tblDL"></div>
                </div>
                <div class="col-lg-6">
                  <h6 class="fw-bold text-secondary mb-2">Ablation Study 3 &mdash; Keypoint Dropout Robustness (%)</h6>
                  <div class="table-responsive" id="tblOCC"></div>
                </div>
                <div class="col-lg-6">
                  <h6 class="fw-bold text-secondary mb-2">Phase 4 &mdash; Edge Export &amp; Quantization (ONNX &amp; TensorRT FP16)</h6>
                  <div class="table-responsive" id="tblQ"></div>
                </div>
                <div class="col-12">
                  <h6 class="fw-bold text-secondary mb-2">Ablation Study 2 &mdash; Tracking Comparison (people-detection.mp4, 300 frames)</h6>
                  <div class="table-responsive" id="tblTR"></div>
                </div>
              </div>
              <h5 class="section-title mb-3"><i class="bi bi-graph-up me-2"></i>Saved Evaluation Plots</h5>
              <div id="plotsContainer" class="d-flex flex-column gap-4"></div>
            </div>
          </div>
        </div>
      </div>
    </section>

  </main>

  <!-- Image Lightbox Modal -->
  <div class="modal fade" id="plotModal" tabindex="-1">
    <div class="modal-dialog modal-xl modal-dialog-centered">
      <div class="modal-content">
        <div class="modal-header py-2">
          <h6 class="modal-title fw-bold" id="plotModalTitle">Plot</h6>
          <button type="button" class="btn-close" data-bs-dismiss="modal"></button>
        </div>
        <div class="modal-body p-2 text-center bg-white">
          <img id="plotModalImg" src="" class="img-fluid" alt="Full plot" />
        </div>
      </div>
    </div>
  </div>

  <footer class="text-center pb-4">
    <div class="container">Lightweight Spatio-Temporal Framework for Multi-Person Detection &amp; Action Recognition</div>
  </footer>

  <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
  <script>
    const _liveCharts = {};
    function setChart(id, config) {
      if (_liveCharts[id]) { _liveCharts[id].destroy(); }
      const canvas = document.getElementById(id);
      if (canvas) { _liveCharts[id] = new Chart(canvas, config); }
    }

    function renderLiveVideoAnalytics(data) {
      document.getElementById("liveAnalysisSection").classList.remove("d-none");
      const badge = document.getElementById("liveRunBadge");
      badge.textContent = `${data.frames} frames • ${data.unique_ids} track ID(s) • ${data.fps} FPS`;

      const palette = ["#142847", "#0f766e", "#2563eb", "#dc2626", "#d97706", "#7c3aed"];
      const actions = data.actions || [];
      setChart("liveActionChart", {
        type: "bar",
        data: {
          labels: actions.map(a => a["Action Class"]),
          datasets: [{
            label: "Predictions",
            data: actions.map(a => a["Predictions"]),
            backgroundColor: actions.map((_, i) => palette[i % palette.length]),
            borderRadius: 6,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: { y: { beginAtZero: true, ticks: { precision: 0 } } },
        },
      });

      const tl = data.timeline || [];
      const fLabels = tl.map(p => `F${p.frame}`);
      setChart("liveSpeedChart", {
        type: "line",
        data: {
          labels: fLabels,
          datasets: [
            {
              label: "Latency (ms)",
              data: tl.map(p => p.ms),
              borderColor: "#dc2626",
              backgroundColor: "rgba(220,38,38,0.10)",
              tension: 0.25,
              pointRadius: 0,
              yAxisID: "y",
            },
            {
              label: "FPS",
              data: tl.map(p => p.fps),
              borderColor: "#0f766e",
              tension: 0.25,
              pointRadius: 0,
              yAxisID: "y1",
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: "index", intersect: false },
          scales: {
            y: { type: "linear", position: "left", beginAtZero: true, title: { display: true, text: "ms" } },
            y1: { type: "linear", position: "right", beginAtZero: true, grid: { drawOnChartArea: false }, title: { display: true, text: "FPS" } },
          },
        },
      });

      setChart("livePersonsChart", {
        type: "bar",
        data: {
          labels: fLabels,
          datasets: [{
            label: "Tracked People",
            data: tl.map(p => p.persons),
            backgroundColor: "#2563eb",
            borderRadius: 3,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: { y: { beginAtZero: true, ticks: { precision: 0 } } },
        },
      });

      renderTable("liveTrackTableWrap", data.per_track || []);

      // Live Quantization Comparison (FP32 vs INT8 on this video)
      const qRows = data.runtime_compare || [];
      renderTable("liveQuantTableWrap", qRows);
      setChart("liveQuantChart", {
        type: "bar",
        data: {
          labels: qRows.map(r => r["Runtime"]),
          datasets: [{
            label: "Latency (ms/window)",
            data: qRows.map(r => r["Latency (ms/win)"]),
            backgroundColor: ["#0f766e", "#d97706"],
            borderRadius: 6,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: { y: { beginAtZero: true, title: { display: true, text: "ms / window" } } },
        },
      });

      // Live Tracking Comparison (High-Conf vs ByteTrack 2-Stage on this video)
      const tRows = data.tracking_compare || [];
      renderTable("liveTrackCompTableWrap", tRows);
      setChart("liveTrackCompChart", {
        type: "bar",
        data: {
          labels: tRows.map(r => r["Mode"]),
          datasets: [{
            label: "Tracked Detections",
            data: tRows.map(r => r["Tracked Detections"]),
            backgroundColor: ["#64748b", "#2563eb"],
            borderRadius: 6,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: { y: { beginAtZero: true, ticks: { precision: 0 } } },
        },
      });

      // Live Occlusion Robustness (0% - 50% keypoint dropout on this video)
      const oRows = data.occlusion_compare || [];
      renderTable("liveOccTableWrap", oRows);
      setChart("liveOccChart", {
        type: "line",
        data: {
          labels: oRows.map(r => `${r["Dropout (%)"]}%`),
          datasets: [
            {
              label: "FP32 Consistency (%)",
              data: oRows.map(r => r["FP32 Consistency (%)"]),
              borderColor: "#0f766e",
              backgroundColor: "rgba(15,118,110,0.08)",
              tension: 0.25,
            },
            {
              label: "INT8 Consistency (%)",
              data: oRows.map(r => r["INT8 Consistency (%)"]),
              borderColor: "#d97706",
              backgroundColor: "rgba(217,119,6,0.08)",
              tension: 0.25,
            },
            {
              label: "FP32 Avg Conf (%)",
              data: oRows.map(r => r["FP32 Avg Conf (%)"]),
              borderColor: "#2563eb",
              borderDash: [5, 4],
              tension: 0.25,
            },
            {
              label: "INT8 Avg Conf (%)",
              data: oRows.map(r => r["INT8 Avg Conf (%)"]),
              borderColor: "#dc2626",
              borderDash: [5, 4],
              tension: 0.25,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: { beginAtZero: true, max: 100, title: { display: true, text: "%" } },
            x: { title: { display: true, text: "Keypoint Dropout (%)" } },
          },
        },
      });
    }
    // Radio mode toggle
    document.querySelectorAll('input[name="inputMode"]').forEach(el => {
      el.addEventListener("change", () => {
        const isVideo = el.value === "video";
        document.getElementById("videoSection").classList.toggle("d-none", !isVideo);
        document.getElementById("imageSection").classList.toggle("d-none", isVideo);
      });
    });

    // Video Source Dropdown (1. Built-in / 2. Own Case / 3. YouTube URL)
    document.getElementById("videoSourceMode").addEventListener("change", e => {
      const mode = e.target.value;
      document.getElementById("builtinVideoWrap").classList.toggle("d-none", mode !== "builtin");
      document.getElementById("videoDropzone").classList.toggle("d-none", mode !== "own");
      document.getElementById("youtubeUrlWrap").classList.toggle("d-none", mode !== "youtube");
      document.getElementById("videoAlert").innerHTML = "";
    });

    // Range sliders live labels
    document.getElementById("vidConf").addEventListener("input", e => {
      document.getElementById("vidConfVal").textContent = parseFloat(e.target.value).toFixed(2);
    });
    document.getElementById("maxFrames").addEventListener("input", e => {
      document.getElementById("maxFramesVal").textContent = e.target.value;
    });
    document.getElementById("imgConf").addEventListener("input", e => {
      document.getElementById("imgConfVal").textContent = parseFloat(e.target.value).toFixed(2);
    });

    // File pickers & drag/drop
    function wireDropzone(dzId, inputId, labelId) {
      const dz = document.getElementById(dzId);
      const inp = document.getElementById(inputId);
      const lbl = document.getElementById(labelId);
      inp.addEventListener("change", () => {
        if (inp.files.length) lbl.textContent = inp.files[0].name;
      });
      dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("drag"); });
      dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
      dz.addEventListener("drop", e => {
        e.preventDefault(); dz.classList.remove("drag");
        if (e.dataTransfer.files.length) {
          inp.files = e.dataTransfer.files;
          lbl.textContent = e.dataTransfer.files[0].name;
        }
      });
    }
    wireDropzone("videoDropzone", "videoFile", "videoFileName");
    wireDropzone("imageDropzone", "imageFile", "imageFileName");

    function renderTable(targetId, rows) {
      const el = document.getElementById(targetId);
      if (!rows || !rows.length) {
        el.innerHTML = '<div class="text-muted small">No records available.</div>';
        return;
      }
      const cols = Object.keys(rows[0]);
      let html = '<table class="table table-sm table-striped table-hover table-clean border mb-0"><thead><tr>';
      cols.forEach(c => { html += `<th>${c}</th>`; });
      html += '</tr></thead><tbody>';
      rows.forEach(r => {
        html += '<tr>';
        cols.forEach((c, i) => {
          const cls = i === 0 ? ' class="fw-semibold"' : '';
          html += `<td${cls}>${r[c]}</td>`;
        });
        html += '</tr>';
      });
      html += '</tbody></table>';
      el.innerHTML = html;
    }

    async function loadDashboard() {
      try {
        const res = await fetch("/api/metrics");
        const data = await res.json();
        document.getElementById("statusText").textContent = data.models_ready
          ? "Models Ready"
          : "Models Missing";
        document.getElementById("statusDot").style.background = data.models_ready ? "#34d399" : "#f87171";
        if (data.sample_videos && data.sample_videos.length) {
          const sel = document.getElementById("sampleVideoSelect");
          sel.innerHTML = data.sample_videos.map(v => `<option value="${v.id}">${v.label}</option>`).join("");
        }
        renderTable("tblML", data.ml);
        renderTable("tblDL", data.dl);
        renderTable("tblOCC", data.occ);
        renderTable("tblQ", data.quant);
        renderTable("tblTR", data.track);

        const pc = document.getElementById("plotsContainer");
        pc.innerHTML = "";
        data.plots.forEach(p => {
          const card = document.createElement("div");
          card.className = "card card-modern plot-card border";
          card.innerHTML = `
            <div class="card-header d-flex justify-content-between align-items-center py-2 px-3">
              <span>${p.title}</span>
              <span class="badge bg-light text-secondary border">Click to zoom</span>
            </div>
            <img src="${p.url}" alt="${p.title}" loading="lazy" />
          `;
          card.querySelector("img").addEventListener("click", () => {
            document.getElementById("plotModalTitle").textContent = p.title;
            document.getElementById("plotModalImg").src = p.url;
            new bootstrap.Modal(document.getElementById("plotModal")).show();
          });
          pc.appendChild(card);
        });
      } catch (err) {
        document.getElementById("statusText").textContent = "API Error";
      }
    }

    async function runVideoInference() {
      const btn = document.getElementById("runVideoBtn");
      const alertBox = document.getElementById("videoAlert");
      alertBox.innerHTML = "";
      btn.disabled = true;
      btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Processing video...';

      try {
        const fd = new FormData();
        const sourceMode = document.getElementById("videoSourceMode").value;
        const fileInput = document.getElementById("videoFile");
        if (sourceMode === "own") {
          if (!fileInput.files.length) {
            throw new Error("Please drag & drop or select your own video file.");
          }
          fd.append("file", fileInput.files[0]);
          fd.append("use_sample", "false");
        } else if (sourceMode === "youtube") {
          const ytUrl = document.getElementById("youtubeUrl").value.trim();
          if (!ytUrl) {
            throw new Error("Please paste a YouTube video URL.");
          }
          btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Fetching YouTube video &amp; processing...';
          fd.append("youtube_url", ytUrl);
          fd.append("use_sample", "false");
        } else {
          fd.append("use_sample", "true");
          fd.append("sample_name", document.getElementById("sampleVideoSelect").value);
        }
        fd.append("precision", document.querySelector('input[name="precision"]:checked').value);
        fd.append("imgsz", document.getElementById("imgszSelect").value);
        fd.append("det_conf", document.getElementById("vidConf").value);
        fd.append("max_frames", document.getElementById("maxFrames").value);

        const res = await fetch("/api/predict-video", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Video inference failed");

        if (data.source_title) {
          const safeTitle = String(data.source_title)
            .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
          alertBox.innerHTML = `<div class="alert alert-success py-2 small mb-0"><i class="bi bi-check-circle me-1"></i>Processed: <strong>${safeTitle}</strong></div>`;
        }

        document.getElementById("videoOutputBox").innerHTML =
          `<video controls autoplay muted playsinline src="${data.video_url}"></video>`;
        document.getElementById("videoStatsRow").classList.remove("d-none");
        document.getElementById("vsFrames").textContent = data.frames;
        document.getElementById("vsIds").textContent = data.unique_ids;
        document.getElementById("vsS1").textContent = `${data.stage1_ms} ms`;
        document.getElementById("vsFps").textContent = `${data.fps} FPS`;
        document.getElementById("videoDownloadWrap").classList.remove("d-none");
        document.getElementById("videoDownloadBtn").href = data.video_url;
        renderTable("videoTableWrap", data.actions);
        renderLiveVideoAnalytics(data);
      } catch (err) {
        alertBox.innerHTML = `<div class="alert alert-danger py-2 small mb-0">${err.message}</div>`;
      } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="bi bi-play-fill me-1"></i> Run Detection, Tracking &amp; Action Recognition';
      }
    }

    async function runImageInference() {
      const btn = document.getElementById("runImageBtn");
      const alertBox = document.getElementById("imageAlert");
      const fileInput = document.getElementById("imageFile");
      alertBox.innerHTML = "";
      if (!fileInput.files.length) {
        alertBox.innerHTML = '<div class="alert alert-warning py-2 small mb-0">Please choose an image file first.</div>';
        return;
      }
      btn.disabled = true;
      btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Detecting pose...';

      try {
        const fd = new FormData();
        fd.append("file", fileInput.files[0]);
        fd.append("det_conf", document.getElementById("imgConf").value);
        const res = await fetch("/api/predict-image", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Image inference failed");

        document.getElementById("imageOutputBox").innerHTML = `<img src="${data.image_data}" alt="Pose output" />`;
        document.getElementById("imageStatsText").textContent =
          `Detected ${data.count} person(s) in ${data.latency_ms} ms (${data.fps} FPS) using YOLO11n-Pose.`;
        renderTable("imageTableWrap", data.persons);
        const chartWrap = document.getElementById("liveImageChartWrap");
        if (data.persons && data.persons.length) {
          chartWrap.classList.remove("d-none");
          setChart("imageConfChart", {
            type: "bar",
            data: {
              labels: data.persons.map(p => `Person ${p["Person #"]}`),
              datasets: [{
                label: "Detection Confidence",
                data: data.persons.map(p => p["Confidence"]),
                backgroundColor: "#0f766e",
                borderRadius: 6,
              }],
            },
            options: {
              responsive: true,
              plugins: { legend: { display: false } },
              scales: { y: { beginAtZero: true, max: 1.0 } },
            },
          });
        } else {
          chartWrap.classList.add("d-none");
        }
      } catch (err) {
        alertBox.innerHTML = `<div class="alert alert-danger py-2 small mb-0">${err.message}</div>`;
      } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="bi bi-search me-1"></i> Detect People &amp; 17 Keypoints';
      }
    }

    loadDashboard();
  </script>
</body>
</html>
"""

# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(title="HAR ST-GCN Action Recognition API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
if PLOTS_DIR.exists():
    app.mount("/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")
app.mount("/videos", StaticFiles(directory=str(OUT_VID_DIR)), name="videos")


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


@app.get("/api/metrics")
def api_metrics():
    plots = []
    for fname, title in [
        ("phase1_dataset_summary.png", "Phase 1 — NTU-60 2D Distribution & Normalized Skeleton"),
        ("phase2_best_ml_confusion.png", "Phase 2 — XGBoost Confusion Matrix (Best ML Baseline)"),
        ("phase3_training_and_occlusion.png", "Phase 3 — Training Curves & Occlusion Ablation (Study 3)"),
        ("phase3_best_dl_confusion.png", "Phase 3 — Best Deep Model Confusion Matrix"),
        ("phase4_quantization_summary.png", "Phase 4 — Quantization & Edge Benchmarks (Study 4)"),
    ]:
        if (PLOTS_DIR / fname).exists():
            plots.append({"title": title, "url": f"/plots/{fname}"})

    sample_videos = []
    if SAMPLE_VIDEO_PATH.exists():
        sample_videos.append({"id": "people-detection.mp4", "label": "people-detection.mp4 (Corridor multi-person clip)"})
    demo_out = ROOT / "outputs" / "videos" / "end_to_end_demo.mp4"
    if demo_out.exists():
        sample_videos.append({"id": "end_to_end_demo.mp4", "label": "end_to_end_demo.mp4 (Saved annotated demo clip)"})

    return {
        "models_ready": MODELS_READY,
        "sample_videos": sample_videos,
        "ml": load_table("phase2_ml_results.csv"),
        "dl": load_table("phase3_dl_results.csv"),
        "occ": load_occlusion_table(),
        "quant": load_table("phase4_quantization_results.csv"),
        "track": load_table("ablation2_tracking_comparison.csv"),
        "plots": plots,
    }


def _softmax_pred(logits: np.ndarray) -> tuple[int, float]:
    pr = np.exp(logits - logits.max())
    pr /= pr.sum()
    c = int(pr.argmax())
    return c, float(pr[c])


def run_live_comparisons(
    windows: list[np.ndarray],
    n_frames: int,
    det_conf: float,
    hc_dets: int,
    total_dets: int,
    hc_ids: int,
    all_ids: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    # 1. Live Stage 1 tracking comparison on this exact video
    tracking_compare = [
        {
            "Mode": "High-Conf Only (conf>=0.60)",
            "Frames": n_frames,
            "Tracked Detections": int(hc_dets),
            "Unique IDs": int(hc_ids),
            "Share (%)": round(100.0 * hc_dets / max(total_dets, 1), 1) if total_dets else 0.0,
        },
        {
            "Mode": f"ByteTrack 2-Stage (conf>={float(det_conf):.2f})",
            "Frames": n_frames,
            "Tracked Detections": int(total_dets),
            "Unique IDs": int(all_ids),
            "Share (%)": 100.0 if total_dets else 0.0,
        },
    ]

    if not windows:
        return [], [], tracking_compare

    # Cap sampled windows for snappy CPU response
    if len(windows) > 10:
        idxs = np.linspace(0, len(windows) - 1, 10, dtype=int)
        sample_wins = [windows[i] for i in idxs]
    else:
        sample_wins = windows

    sessions = {}
    for key, fname in (("fp32", "stgcn_attn_fp32.onnx"), ("int8", "stgcn_attn_int8.onnx")):
        s = get_action_session(key)
        p = ROOT / "models" / "export" / fname
        if s is not None and p.exists():
            sessions[key] = (s, s.get_inputs()[0].name, round(p.stat().st_size / (1024 * 1024), 2))

    # 2. Live Quantization / Runtime comparison (FP32 vs INT8)
    base_preds: dict[str, list[int]] = {}
    runtime_compare = []
    for key, label in (("fp32", "ONNX Runtime FP32"), ("int8", "ONNX Runtime INT8")):
        if key not in sessions:
            continue
        s, in_name, size_mb = sessions[key]
        lat_list, cls_list, conf_list = [], [], []
        for w in sample_wins:
            t0 = time.perf_counter()
            lg = s.run(None, {in_name: w})[0][0]
            lat_list.append((time.perf_counter() - t0) * 1000.0)
            c, cf = _softmax_pred(lg)
            cls_list.append(c)
            conf_list.append(cf)
        base_preds[key] = cls_list
        avg_lat = float(np.mean(lat_list)) if lat_list else 0.0
        top_c = Counter(cls_list).most_common(1)[0][0]
        if "fp32" in base_preds:
            agree = 100.0 * sum(a == b for a, b in zip(cls_list, base_preds["fp32"])) / len(cls_list)
        else:
            agree = 100.0
        runtime_compare.append({
            "Runtime": label,
            "Size (MB)": size_mb,
            "Latency (ms/win)": round(avg_lat, 2),
            "Stage 2 FPS": round(1000.0 / max(avg_lat, 1e-3), 1),
            "Top Action": CLASS_NAMES[top_c],
            "Avg Conf (%)": round(float(np.mean(conf_list)) * 100.0, 1),
            "Agree vs FP32 (%)": round(agree, 1),
        })

    # 3. Live Occlusion Robustness (0% - 50% keypoint dropout on this video)
    rng = np.random.default_rng(42)
    occlusion_compare = []
    for drop_pct in (0, 10, 20, 35, 50):
        drop_p = drop_pct / 100.0
        if drop_p == 0.0:
            dropped = sample_wins
        else:
            dropped = []
            for w in sample_wins:
                mask = (rng.random(w.shape[2:]) >= drop_p).astype(np.float32)  # (T, V)
                dropped.append(w * mask[None, None, :, :])
        row: dict[str, float | int] = {"Dropout (%)": drop_pct}
        for key, prefix in (("fp32", "FP32"), ("int8", "INT8")):
            if key not in sessions:
                continue
            s, in_name, _ = sessions[key]
            ref = base_preds[key]
            preds, confs = [], []
            for w in dropped:
                lg = s.run(None, {in_name: w})[0][0]
                c, cf = _softmax_pred(lg)
                preds.append(c)
                confs.append(cf)
            cons = 100.0 * sum(a == b for a, b in zip(preds, ref)) / len(ref)
            row[f"{prefix} Consistency (%)"] = round(cons, 1)
            row[f"{prefix} Avg Conf (%)"] = round(float(np.mean(confs)) * 100.0, 1)
        occlusion_compare.append(row)

    return runtime_compare, occlusion_compare, tracking_compare


def _run_video_pipeline(
    in_path: Path,
    source_title: str,
    precision: str,
    det_conf: float,
    max_frames: int,
    imgsz: int,
    action_stride: int = 5,
) -> tuple[dict, int]:
    sess = get_action_session(precision)
    if sess is None:
        return {"error": "ST-GCN ONNX model missing in models/export/."}, 500
    in_name = sess.get_inputs()[0].name
    pose = get_pose_model()
    if getattr(pose, "predictor", None) is not None and getattr(pose.predictor, "trackers", None):
        for trk in pose.predictor.trackers:
            trk.reset()

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        return {"error": "Failed to decode video file."}, 400
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ts = int(time.time() * 1000)
    raw_mp4 = OUT_VID_DIR / f"raw_{ts}.mp4"
    final_mp4 = OUT_VID_DIR / f"out_{ts}.mp4"
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    buf_xy, buf_sc, last_lbl, last_cls, last_conf = {}, {}, {}, {}, {}
    track_frames: Counter = Counter()
    track_actions: dict[int, Counter] = {}
    track_confs: dict[int, list[float]] = {}
    sample_windows: list[np.ndarray] = []
    timeline: list[dict] = []
    counts: Counter = Counter()
    uids: set[int] = set()
    hc_uids: set[int] = set()
    hc_dets = 0
    total_dets = 0
    s1_ms, all_ms = [], []
    n = 0
    limit = max(30, min(600, int(max_frames)))
    infer_sz = max(256, min(640, int(imgsz)))
    stride = max(1, int(action_stride))

    while cap.isOpened() and n < limit:
        ret, frame = cap.read()
        if not ret:
            break
        t0 = time.perf_counter()
        res = pose.track(
            frame, persist=True, tracker="bytetrack.yaml",
            imgsz=infer_sz, conf=float(det_conf), iou=0.5, verbose=False,
        )[0]
        s1_ms.append((time.perf_counter() - t0) * 1000.0)
        active_persons = 0
        if res.boxes is not None and res.boxes.id is not None and res.keypoints is not None:
            ids_np = res.boxes.id.int().cpu().numpy()
            bconf_np = res.boxes.conf.cpu().numpy()
            active_persons = len(ids_np)
            for tid, bcf, box, xy, cf in zip(
                ids_np,
                bconf_np,
                res.boxes.xyxy.cpu().numpy(),
                res.keypoints.xy.cpu().numpy(),
                res.keypoints.conf.cpu().numpy(),
            ):
                tid = int(tid)
                uids.add(tid)
                total_dets += 1
                if float(bcf) >= 0.60:
                    hc_dets += 1
                    hc_uids.add(tid)
                track_frames[tid] += 1
                buf_xy.setdefault(tid, deque(maxlen=WIN_SIZE)).append(xy)
                buf_sc.setdefault(tid, deque(maxlen=WIN_SIZE)).append(cf)
                if len(buf_xy[tid]) == WIN_SIZE:
                    if tid not in last_lbl or (n % stride == 0):
                        ten = preprocess_window(np.stack(buf_xy[tid]), np.stack(buf_sc[tid]))
                        if len(sample_windows) < 30:
                            sample_windows.append(ten)
                        lg = sess.run(None, {in_name: ten})[0][0]
                        c, conf_val = _softmax_pred(lg)
                        cname = CLASS_NAMES[c]
                        last_cls[tid] = cname
                        last_conf[tid] = conf_val
                        last_lbl[tid] = f"{cname} ({conf_val*100:.0f}%)"
                    counts[last_cls[tid]] += 1
                    track_actions.setdefault(tid, Counter())[last_cls[tid]] += 1
                    track_confs.setdefault(tid, []).append(last_conf[tid])
                lbl = last_lbl.get(tid, "Collecting 30f...")
                col = (220, 38, 38) if any(k in lbl for k in ("Falling", "Punching", "Kicking")) else (37, 99, 235)
                draw_person(frame, box, xy, cf, tid, lbl, col)
        frame_ms = (time.perf_counter() - t0) * 1000.0
        all_ms.append(frame_ms)
        timeline.append({
            "frame": n + 1,
            "ms": round(frame_ms, 1),
            "fps": round(1000.0 / max(frame_ms, 1e-3), 1),
            "persons": int(active_persons),
        })
        hud = f"Frame {n+1}/{limit} | IDs: {len(uids)} | {1000.0/max(frame_ms,1e-3):.1f} FPS"
        cv2.rectangle(frame, (8, 8), (360, 38), (15, 23, 42), -1)
        cv2.putText(frame, hud, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (56, 189, 248), 2, cv2.LINE_AA)
        writer.write(frame)
        n += 1

    cap.release()
    writer.release()
    out_file = reencode_h264(raw_mp4, final_mp4)
    if out_file != raw_mp4 and raw_mp4.exists():
        try:
            raw_mp4.unlink()
        except OSError:
            pass
    runtime_compare, occlusion_compare, tracking_compare = run_live_comparisons(
        sample_windows, n, det_conf, hc_dets, total_dets, len(hc_uids), len(uids),
    )
    avg_s1 = float(np.mean(s1_ms)) if s1_ms else 0.0
    avg_all = float(np.mean(all_ms)) if all_ms else 0.0
    total_preds = sum(counts.values())
    actions = (
        [{"Action Class": k, "Predictions": v, "Share (%)": round(100.0 * v / total_preds, 1)} for k, v in counts.most_common()]
        if total_preds
        else [{"Action Class": "No track reached 30 frames", "Predictions": 0, "Share (%)": 0.0}]
    )
    per_track = []
    for tid in sorted(uids):
        ac = track_actions.get(tid, Counter())
        confs = track_confs.get(tid, [])
        dom = ac.most_common(1)[0][0] if ac else "Insufficient frames (<30)"
        per_track.append({
            "Track ID": tid,
            "Frames Seen": int(track_frames[tid]),
            "Predictions": int(sum(ac.values())),
            "Dominant Action": dom,
            "Avg Confidence (%)": round(float(np.mean(confs)) * 100.0, 1) if confs else 0.0,
        })
    return {
        "video_url": f"/videos/{out_file.name}",
        "source_title": source_title,
        "frames": n,
        "unique_ids": len(uids),
        "stage1_ms": round(avg_s1, 1),
        "fps": round(1000.0 / max(avg_all, 1e-3), 1),
        "actions": actions,
        "per_track": per_track,
        "timeline": timeline,
        "runtime_compare": runtime_compare,
        "occlusion_compare": occlusion_compare,
        "tracking_compare": tracking_compare,
    }, 200


@app.post("/api/predict-video")
async def predict_video(
    file: UploadFile | None = File(default=None),
    youtube_url: str = Form(default=""),
    use_sample: str = Form(default="true"),
    sample_name: str = Form(default="people-detection.mp4"),
    precision: str = Form(default="fp32"),
    det_conf: float = Form(default=0.10),
    max_frames: int = Form(default=120),
    imgsz: int = Form(default=320),
):
    source_title = ""
    if file is not None and file.filename:
        in_path = OUT_VID_DIR / f"upload_{int(time.time())}_{Path(file.filename).name}"
        in_path.write_bytes(await file.read())
    elif youtube_url.strip():
        try:
            in_path, source_title = await run_in_threadpool(download_youtube_video, youtube_url)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=502)
    elif use_sample.lower() == "true":
        if sample_name == "end_to_end_demo.mp4" and (ROOT / "outputs" / "videos" / "end_to_end_demo.mp4").exists():
            in_path = ROOT / "outputs" / "videos" / "end_to_end_demo.mp4"
        elif SAMPLE_VIDEO_PATH.exists():
            in_path = SAMPLE_VIDEO_PATH
        else:
            return JSONResponse({"error": "No built-in sample video found."}, status_code=400)
    else:
        return JSONResponse({"error": "No video uploaded, YouTube URL missing, and sample video disabled."}, status_code=400)

    payload, status = await run_in_threadpool(
        _run_video_pipeline, in_path, source_title, precision, det_conf, max_frames, imgsz,
    )
    if status != 200:
        return JSONResponse(payload, status_code=status)
    return payload


@app.post("/api/predict-image")
async def predict_image(
    file: UploadFile = File(...),
    det_conf: float = Form(default=0.25),
):
    buf = np.frombuffer(await file.read(), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        return JSONResponse({"error": "Invalid image file."}, status_code=400)
    pose = get_pose_model()
    t0 = time.perf_counter()
    res = pose.predict(bgr, conf=float(det_conf), verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000.0

    persons = []
    if res.boxes is not None and res.keypoints is not None:
        for idx, (box, bcf, xy, cf) in enumerate(
            zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
                res.keypoints.xy.cpu().numpy(),
                res.keypoints.conf.cpu().numpy(),
            ),
            start=1,
        ):
            vk = int((cf >= CONF_KP_THR).sum())
            draw_person(bgr, box, xy, cf, idx, f"conf {bcf:.2f} | {vk}/17 kps", (15, 118, 110))
            persons.append({
                "Person #": idx,
                "Confidence": round(float(bcf), 3),
                "Visible Keypoints": f"{vk} / 17",
                "BBox (x1,y1,x2,y2)": str([int(v) for v in box]),
            })
    _, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    b64 = base64.b64encode(enc.tobytes()).decode("ascii")
    return {
        "image_data": f"data:image/jpeg;base64,{b64}",
        "count": len(persons),
        "latency_ms": round(ms, 1),
        "fps": round(1000.0 / max(ms, 1e-3), 1),
        "persons": persons,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
