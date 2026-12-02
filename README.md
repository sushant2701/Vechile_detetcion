# Indian Vehicle Detection, Tracking, and Counting System

Autonomous computer-vision pipeline tailored for Indian traffic conditions across diverse camera angles, lighting conditions, and vehicle densities.

## Fixed Classes (10)
- `car`
- `motorcycle`
- `auto_rickshaw`
- `e_rickshaw`
- `bus`
- `truck`
- `mini_truck`
- `tractor`
- `bicycle`
- `cycle_rickshaw`

## Camera Angles & Environmental Groups
- Group A: Indian vehicles, mixed angles (Roboflow & Kaggle)
- Group B: Dashcam / Front view
- Group C: Fixed CCTV / High pole view
- Group D: Top-down / Drone view
- Group E: Night, rain, fog, low light
- Group F: Crowded / Overlapping traffic

## System Requirements
- NVIDIA RTX 5070 (12 GB VRAM)
- Python 3.11 with PyTorch CUDA 12.8 wheel
- Ultralytics YOLO11, Supervision, OpenCV, ByteTrack/BoT-SORT
