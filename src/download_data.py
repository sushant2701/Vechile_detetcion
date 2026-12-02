"""
Automated Data Downloader for Indian Vehicle Detection, Tracking, and Counting.
Downloads datasets from Kaggle and Roboflow Universe across all camera angle groups,
and downloads test videos using yt-dlp.
"""
import os
import sys
import subprocess
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
TEST_VIDEOS_DIR = BASE_DIR / "test_videos"

KAGGLE_DATASETS = [
    {
        "name": "Poribohon-BD (South Asian Mixed Traffic)",
        "ref": "hridoyyahmed/poribohon-bd",
        "target": RAW_DIR / "poribohon_bd",
        "group": "Group A (Indian/South Asian Mixed) & Group F (Crowded)",
        "license": "CC BY 4.0",
        "url": "https://www.kaggle.com/datasets/hridoyyahmed/poribohon-bd",
        "notes": "Covers auto_rickshaw (cng), e_rickshaw (easybike), cycle_rickshaw, mini_truck (leguna/van), bike, bus, truck, car, bicycle."
    },
    {
        "name": "Dhaka-AI YOLO Formatted Traffic Dataset",
        "ref": "aifahim/dhakaaiyoloformatteddataset",
        "target": RAW_DIR / "dhaka_ai",
        "group": "Group A (Mixed) & Group F (Crowded/Overlapping)",
        "license": "Open / Research",
        "url": "https://www.kaggle.com/datasets/aifahim/dhakaaiyoloformatteddataset",
        "notes": "Dense traffic scenes: auto rickshaw, rickshaw, motorbike, pickup, minivan, bus, truck, car."
    },
    {
        "name": "Traffic Violation BDD100K Subset (YOLO)",
        "ref": "guisahanes/traffic-violation-detection-dataset",
        "target": RAW_DIR / "bdd100k_dashcam",
        "group": "Group B (Dashcam / Front View)",
        "license": "BDD100K Academic License / Research",
        "url": "https://www.kaggle.com/datasets/guisahanes/traffic-violation-detection-dataset",
        "notes": "Front view dashcam perspective of cars, buses, trucks, motorcycles."
    },
    {
        "name": "VisDrone YOLO 640px",
        "ref": "alexiss2/visdrone-yolo-640px",
        "target": RAW_DIR / "visdrone",
        "group": "Group D (Top-Down / Drone View)",
        "license": "VisDrone Academic Research License",
        "url": "https://www.kaggle.com/datasets/alexiss2/visdrone-yolo-640px",
        "notes": "Aerial drone captures: cars, vans, trucks, buses, motorcycles, bicycles."
    }
]

ROBOFLOW_DATASETS = [
    {
        "name": "E-Rickshaw Detection Dataset",
        "workspace": "cars-h7f9h",
        "project": "e-rickshaw-detection-yfgdc-w87ye",
        "version": 1,
        "target": RAW_DIR / "roboflow_erickshaw",
        "group": "Group A (Specialized E-Rickshaw)",
        "license": "CC BY 4.0",
        "url": "https://universe.roboflow.com/cars-h7f9h/e-rickshaw-detection-yfgdc-w87ye/dataset/1",
        "notes": "Dedicated Indian electric three-wheelers (e-rickshaws/totos)."
    },
    {
        "name": "Tractor Object Detection Dataset",
        "workspace": "tractor-zgrss",
        "project": "tractor-vsb0t",
        "version": 1,
        "target": RAW_DIR / "roboflow_tractor",
        "group": "Group A (Specialized Tractor)",
        "license": "CC BY 4.0",
        "url": "https://universe.roboflow.com/tractor-zgrss/tractor-vsb0t/dataset/1",
        "notes": "High box count agricultural and road tractors."
    },
    {
        "name": "CCTV Traffic Object Detection",
        "workspace": "trafficproject",
        "project": "cctv_traffic",
        "version": 2,
        "target": RAW_DIR / "roboflow_cctv",
        "group": "Group C (Fixed CCTV / High Pole View)",
        "license": "CC BY 4.0",
        "url": "https://universe.roboflow.com/trafficproject/cctv_traffic/dataset/2",
        "notes": "Overhead pole/traffic camera angles."
    },
    {
        "name": "Night Cars & Traffic Dataset",
        "workspace": "project-novx2",
        "project": "night-cars",
        "version": 3,
        "target": RAW_DIR / "roboflow_night",
        "group": "Group E (Night / Low Light)",
        "license": "CC BY 4.0",
        "url": "https://universe.roboflow.com/project-novx2/night-cars/dataset/3",
        "notes": "Nighttime driving and low-light urban traffic."
    }
]

TEST_VIDEOS = [
    {
        "filename": "video_crowded_city.mp4",
        "url": "https://www.youtube.com/watch?v=6_EZPZ2dbG0",
        "title": "India Traffic Video Bangalore 4K",
        "angle": "Crowded City / Eye & High Mixed",
        "duration": "63s",
        "license": "YouTube Public / Research Verification"
    },
    {
        "filename": "video_cctv_highway.mp4",
        "url": "https://www.youtube.com/watch?v=lfYYtQ1Ah04",
        "title": "Traffic Flow In Highway",
        "angle": "Fixed CCTV / High Pole",
        "duration": "60s",
        "license": "No Copyright / Creative Commons"
    },
    {
        "filename": "video_cctv_junction.mp4",
        "url": "https://www.youtube.com/watch?v=eO19UTm93GQ",
        "title": "Sysvideo IP Camera Traffic Demo",
        "angle": "Fixed CCTV Junction",
        "duration": "48s",
        "license": "Public Demo / Research Verification"
    },
    {
        "filename": "video_drone_traffic.mp4",
        "url": "https://www.youtube.com/watch?v=__fWrhuqlcw",
        "title": "City Traffic Drone Footage",
        "angle": "Top-Down Aerial Drone",
        "duration": "37s",
        "license": "Free Stock Footage / No Copyright"
    },
    {
        "filename": "video_night_traffic.mp4",
        "url": "https://www.youtube.com/watch?v=7ztiLvrSWN0",
        "title": "Night Traffic Short Footage",
        "angle": "Night / Low Light Street",
        "duration": "60s",
        "license": "Public / Research Verification"
    }
]

def download_kaggle_datasets():
    print("\n--- Downloading Kaggle Datasets ---")
    os.environ["KAGGLE_USERNAME"] = os.getenv("KAGGLE_USERNAME", "")
    os.environ["KAGGLE_KEY"] = os.getenv("KAGGLE_KEY", "")
    
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    
    for ds in KAGGLE_DATASETS:
        target = ds["target"]
        if target.exists() and any(target.iterdir()):
            print(f"[SKIP] Kaggle dataset already present: {ds['name']} at {target}")
            continue
        print(f"[DOWNLOAD] Downloading Kaggle dataset: {ds['name']} ({ds['ref']})...")
        target.mkdir(parents=True, exist_ok=True)
        try:
            api.dataset_download_files(ds["ref"], path=str(target), unzip=True, quiet=False)
            print(f"[DONE] Successfully downloaded and unzipped {ds['name']}.")
        except Exception as e:
            print(f"[ERROR] Failed to download {ds['name']}: {e}")

def download_roboflow_datasets():
    print("\n--- Downloading Roboflow Datasets ---")
    rf_key = os.getenv("ROBOFLOW_API_KEY", "")
    if not rf_key:
        print("[ERROR] ROBOFLOW_API_KEY is not set!")
        return

    from roboflow import Roboflow
    rf = Roboflow(api_key=rf_key)

    for ds in ROBOFLOW_DATASETS:
        target = ds["target"]
        if target.exists() and any(target.iterdir()):
            print(f"[SKIP] Roboflow dataset already present: {ds['name']} at {target}")
            continue
        print(f"[DOWNLOAD] Downloading Roboflow dataset: {ds['name']} ({ds['workspace']}/{ds['project']}/v{ds['version']})...")
        target.mkdir(parents=True, exist_ok=True)
        try:
            proj = rf.workspace(ds["workspace"]).project(ds["project"])
            ver = proj.version(ds["version"])
            ver.download("yolov8", location=str(target))
            print(f"[DONE] Successfully downloaded {ds['name']}.")
        except Exception as e:
            print(f"[ERROR] Failed to download {ds['name']}: {e}")

def download_test_videos():
    print("\n--- Downloading Test Videos via yt-dlp ---")
    TEST_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Path to yt-dlp executable in virtualenv
    ytdlp_exe = Path(sys.executable).parent / "yt-dlp.exe"
    if not ytdlp_exe.exists():
        ytdlp_exe = "yt-dlp"

    for vid in TEST_VIDEOS:
        dest_path = TEST_VIDEOS_DIR / vid["filename"]
        if dest_path.exists() and dest_path.stat().st_size > 500000:
            print(f"[SKIP] Test video already exists: {vid['filename']}")
            continue
        print(f"[DOWNLOAD] Fetching {vid['title']} ({vid['angle']}) from {vid['url']}...")
        cmd = [
            str(ytdlp_exe),
            "-f", "bv[height<=720][ext=mp4]+ba[ext=m4a]/bv[height<=720]+ba/b[height<=720]/b",
            "--merge-output-format", "mp4",
            "-o", str(dest_path),
            vid["url"]
        ]
        try:
            subprocess.run(cmd, check=True)
            print(f"[DONE] Successfully saved {vid['filename']}.")
        except Exception as e:
            print(f"[WARNING] Primary format download failed, trying fallback single stream: {e}")
            fallback_cmd = [
                str(ytdlp_exe),
                "-f", "b[height<=720]/b",
                "-o", str(dest_path),
                vid["url"]
            ]
            try:
                subprocess.run(fallback_cmd, check=True)
                print(f"[DONE] Fallback download saved {vid['filename']}.")
            except Exception as e2:
                print(f"[ERROR] Could not download video {vid['filename']}: {e2}")

def update_datasets_markdown():
    print("\n--- Updating DATASETS.md ---")
    md_lines = [
        "# Datasets & Test Videos Registry\n",
        "## Training & Validation Datasets\n",
        "| Dataset Name | Group | Source / Link | License | Notes |",
        "|---|---|---|---|---|"
    ]
    for ds in KAGGLE_DATASETS:
        md_lines.append(f"| {ds['name']} | {ds['group']} | [{ds['ref']}]({ds['url']}) | {ds['license']} | {ds['notes']} |")
    for ds in ROBOFLOW_DATASETS:
        md_lines.append(f"| {ds['name']} | {ds['group']} | [{ds['workspace']}/{ds['project']}]({ds['url']}) | {ds['license']} | {ds['notes']} |")
    
    md_lines.extend([
        "\n## Test Videos (Testing Only - Never used in training)\n",
        "| Video File | Angle / Scenario | Title | Duration | Source URL | License |",
        "|---|---|---|---|---|---|"
    ])
    for vid in TEST_VIDEOS:
        md_lines.append(f"| `{vid['filename']}` | {vid['angle']} | {vid['title']} | {vid['duration']} | [YouTube]({vid['url']}) | {vid['license']} |")
    
    datasets_file = BASE_DIR / "DATASETS.md"
    datasets_file.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[DONE] Updated {datasets_file}")

def main():
    print("=" * 60)
    print("STEP 1 & STEP 2: Autonomous Data & Test Video Acquisition")
    print("=" * 60)
    download_kaggle_datasets()
    download_roboflow_datasets()
    download_test_videos()
    update_datasets_markdown()
    print("\n[COMPLETE] All data downloads finished.")

if __name__ == "__main__":
    main()
