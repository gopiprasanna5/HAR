# Simple Commands to Run the Whole Project on Google Colab

Follow these basic steps in order inside Google Colab.

---

## Step 1: Turn On GPU
In the top menu:
**`Runtime` → `Change runtime type` → `T4 GPU` → `Save`**, then click **Connect**.

---

## Step 2: Check GPU & Install Packages
```python
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
!pip install -q ultralytics lapx onnx onnxsim onnxruntime-gpu xgboost scikit-learn joblib seaborn tqdm tensorrt
```

---

## Step 3: Mount Google Drive (Save & Load Everything)
```python
from google.colab import drive
drive.mount('/content/drive')
```

---

## Step 4: Restore Your Saved Results & Models (Optional — Skip Re-training!)
If you already ran training before, unzip your saved backup directly in Colab:
```python
!mkdir -p /content/HAR_STGCN_Project
!unzip -o /content/drive/MyDrive/HAR_STGCN_Project_Results/HAR_STGCN_Light_Results.zip -d /content/HAR_STGCN_Project
!ls -lh /content/HAR_STGCN_Project/models/export/
```

---

## Step 5: Run the Whole Project From Scratch (Phases 1 → 4)
Upload `colab_full_pipeline.py` to `/content/` (via left **Files** icon → **Upload**), then run:
```python
!python -u /content/colab_full_pipeline.py
```

This single command automatically:
1. Downloads `ntu60_2d.pkl` (public NTU-60 2D skeletons) & `people-detection.mp4`
2. Preprocesses `(2, 30, 17)` skeleton windows (`Phase 1`)
3. Trains ML baselines: SVM, Random Forest, XGBoost (`Phase 2`)
4. Trains 5 deep models on T4 GPU: `stgcn_base`, `stgcn_tam`, `stgcn_gat`, `stgcn_attn`, `cnn_bilstm_tam` + Occlusion Ablation (`Phase 3`)
5. Exports ONNX FP32, ONNX INT8, TensorRT FP16 engine, runs multi-person demo video & Tracking Ablation, writes `RESULTS_REPORT.md` (`Phase 4`)

---

## Step 6: Run Individual Modular Phases (Alternative)
If you upload/clone the `src/` folder into `/content/`:
```python
# Phase 1: Download & preprocess dataset
!python -m src.preprocessing

# Phase 2: Train ML baselines (SVM, RF, XGBoost)
!python -m src.train_ml_baselines

# Phase 3: Train 5 DL models + Study 3 occlusion ablation
!python -m src.train_dl_models --epochs 25 --batch-size 64

# Phase 4: Export ONNX + INT8 + benchmark
!python -m src.export_and_benchmark

# End-to-end demo video + Study 2 tracking ablation
!python -m src.run_pipeline_demo

# Build final markdown report
!python -m src.generate_report
```

---

## Step 7: Check Outputs & Results
```python
# Print final report
!cat /content/HAR_STGCN_Project/RESULTS_REPORT.md

# List saved models, CSV logs, plots, and demo video
!ls -lh /content/HAR_STGCN_Project/models/dl/
!ls -lh /content/HAR_STGCN_Project/models/export/
!ls -lh /content/HAR_STGCN_Project/logs/
!ls -lh /content/HAR_STGCN_Project/outputs/plots/
!ls -lh /content/HAR_STGCN_Project/outputs/videos/
```

---

## Step 8: Show Demo Video & Plots Inside Colab
```python
from IPython.display import Image, display

for img in [
    "phase1_dataset_summary.png",
    "phase2_best_ml_confusion.png",
    "phase3_training_and_occlusion.png",
    "phase3_best_dl_confusion.png",
    "phase4_quantization_summary.png",
]:
    print(img)
    display(Image(f"/content/HAR_STGCN_Project/outputs/plots/{img}"))
```

---

## Step 9: Back Up Results Back to Google Drive
```python
import shutil
shutil.copy2(
    "/content/HAR_STGCN_Light_Results.zip",
    "/content/drive/MyDrive/HAR_STGCN_Project_Results/HAR_STGCN_Light_Results.zip",
)
print("Saved to Google Drive!")
```

---

## Quick One-Line Test on Your Own Video
1. Upload your video (e.g., `my_video.mp4`) to `/content/HAR_STGCN_Project/data/raw_videos/`.
2. Run:
```python
!yolo pose predict model=yolo11n-pose.pt source=/content/HAR_STGCN_Project/data/raw_videos/my_video.mp4 save=True
```

---

## Key Output Files
| File | What it is |
| :--- | :--- |
| `models/dl/stgcn_attn.pt` | Best PyTorch model (91.57% Acc, 0.9142 F1) |
| `models/export/stgcn_attn_fp32.onnx` | Exported ONNX FP32 model (2.445 ms on T4) |
| `models/export/stgcn_attn_int8.onnx` | Compact INT8 model (1.43 MB) |
| `models/export/stgcn_attn_fp16.engine` | TensorRT FP16 engine (0.996 ms / 1,003.9 FPS on T4) |
| `outputs/videos/end_to_end_demo.mp4` | Annotated multi-person demo video |
| `RESULTS_REPORT.md` | Full summary table of all results |
