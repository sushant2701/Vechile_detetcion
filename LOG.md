# Engineering Log

## Step 0: Project Setup & Environment Initialization
- **Date**: 2026-11-16
- **Architecture**: Windows 11, Python 3.11.9, NVIDIA GeForce RTX 5070 (12 GB VRAM).
- **Virtual Environment**: `.venv` created and configured.
- **PyTorch Installation**: PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128 successfully installed.
- **GPU Verification**:
  - `torch.cuda.is_available()`: `True`
  - Device Name: `NVIDIA GeForce RTX 5070`
  - Device Count: 1
  - Test MatMul (1000x1000 on CUDA device): PASSED (norm: 31691.47)
- **Dependencies Installed**:
  - `ultralytics`, `supervision`, `opencv-python`, `roboflow`, `kaggle`, `python-dotenv`, `yt-dlp`, `pyyaml`, `pandas`
- **Project Structure**:
  - `.env` (placeholders for ROBOFLOW_API_KEY, KAGGLE_USERNAME, KAGGLE_KEY)
  - `.gitignore` (tracking excluded for .env, data/, runs/, models/, .venv/, etc.)
  - `configs/classes.yaml`, `configs/zones.yaml`
  - `src/download_data.py`, `src/prepare_data.py`, `src/train.py`, `src/track_count.py`, `src/evaluate.py`, `src/verify_counts.py`
  - `test_videos/`, `data/`, `models/`, `results/`, `results/verification_sheet.csv`
  - `README.md`, `DATASETS.md`, `requirements.txt`, `LOG.md`
- **Status**: Ready for API credentials.

### Iteration 1 Training Run
- **Model Architecture**: `yolo11m.pt`
- **Input Resolution**: `960x960`
- **Epochs / Patience**: `100` / `20`
- **Checkpoints**: Saved to `C:\Users\sushant.shrimal\Desktop\vec_count\models\model_iter_1.pt` and `C:\Users\sushant.shrimal\Desktop\vec_count\models\best.pt`
- **Timestamp**: NVIDIA GeForce RTX 5070 run complete.


## User Test Video Analysis: `my_traffic_video.mp4`
- **Video Specs**: Resolution 2304x1296, 12.47 FPS, 4,488 frames (360.00s / 6.0 minutes), 253.8 MB.
- **Model Used**: `models/best.pt` (YOLO11m trained on Indian vehicle dataset).
- **Tracker**: ByteTrack with minimum track age threshold = 4 and temporal majority voting.
- **Counting Zone**: Line at $Y = 0.40 \times H$ (518 px) across $X \in [0.05 \times W, 0.95 \times W]$.
- **Execution**: Run on NVIDIA GeForce RTX 5070 GPU (avg inference ~16.5 ms / frame).
- **Results**:
  - Total vehicles counted: **7**
  - Class Breakdown: `motorcycle`: 3, `car`: 1, `auto_rickshaw`: 1, `truck`: 1, `mini_truck`: 1
  - Directional Flow: Inflow = 5 vehicles, Outflow = 2 vehicles
  - Outputs generated:
    - Annotated Video: `results/my_traffic_video_annotated.mp4`
    - Class Counts: `results/my_traffic_video_counts.csv`
    - Per-Minute Breakdown: `results/my_traffic_video_per_minute.csv`
    - Per-Vehicle Detailed Features: `results/my_traffic_video_vehicle_features.csv`
    - Key Review Frames: `results/review/my_traffic_video/`
