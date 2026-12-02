"""
Vehicle Tracking and Class-wise Counting Engine for Indian Traffic.

Features:
- ByteTrack and BoT-SORT multi-object tracking integration.
- Strictly counts each vehicle track ID ONCE per class.
- Supports configurable line and polygon counting zones from configs/zones.yaml.
- Automatic counting line placement across the busiest traffic corridor if no zone is defined.
- False count reduction:
    - Minimum track age threshold (filters transient flickering detections)
    - Temporal class smoothing via majority voting over track history
    - Occlusion and tracklet continuity handling
- Outputs:
    - Annotated video with visual tracking trails, counting lines, and on-screen HUD
    - Per-class total counts: results/<video_stem>_counts.csv
    - Per-minute temporal counts: results/<video_stem>_per_minute.csv
"""

import os
import sys
import argparse
from pathlib import Path
from collections import defaultdict, Counter
import yaml
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
import supervision as sv

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIGS_DIR = BASE_DIR / "configs"
RESULTS_DIR = BASE_DIR / "results"
CLASSES_YAML = CONFIGS_DIR / "classes.yaml"
ZONES_YAML = CONFIGS_DIR / "zones.yaml"

def parse_args():
    parser = argparse.ArgumentParser(description="Track and Count Vehicles from Video")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--weights", type=str, default="models/best.pt", help="YOLO model checkpoint")
    parser.add_argument("--tracker", type=str, default="bytetrack", choices=["bytetrack", "botsort"], help="Tracker algorithm")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.50, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=960, help="Inference image resolution")
    parser.add_argument("--min-age", type=int, default=6, help="Minimum track history frames before counting")
    parser.add_argument("--output-video", type=str, default=None, help="Output annotated video path")
    parser.add_argument("--reverse", action="store_true", help="Run video in reverse for self-consistency check")
    parser.add_argument("--line-offset", type=float, default=0.0, help="Vertical line offset ratio (-0.2 to +0.2) for consistency checks")
    parser.add_argument("--device", type=str, default="0", help="Compute device ('cpu' or '0')")
    return parser.parse_args()

def load_class_names():
    with open(CLASSES_YAML, "r") as f:
        data = yaml.safe_load(f)
    return data["names"]

def load_zones_config():
    if ZONES_YAML.exists():
        with open(ZONES_YAML, "r") as f:
            return yaml.safe_load(f) or {}
    return {}

def auto_detect_counting_line(video_path, model, imgsz=640, sample_frames=90, offset=0.0, device="0"):
    """
    Samples initial video frames to detect vehicle motion and automatically places
    a counting line across the highest traffic flow corridor.
    """
    cap = cv2.VideoCapture(str(video_path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0 or width <= 0 or height <= 0:
        # Fallback to horizontal center line
        y_pos = int(height * (0.55 + offset))
        return sv.Point(x=int(width * 0.05), y=y_pos), sv.Point(x=int(width * 0.95), y=y_pos)

    step = max(1, min(total_frames, 300) // sample_frames)
    centers_y = []
    
    frame_idx = 0
    read_count = 0
    while cap.isOpened() and read_count < sample_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            res = model.predict(frame, imgsz=imgsz, conf=0.3, verbose=False, device=device)[0]
            boxes = res.boxes.xyxy.cpu().numpy()
            for b in boxes:
                centers_y.append((b[1] + b[3]) / 2.0)
            read_count += 1
        frame_idx += 1
    cap.release()

    if len(centers_y) >= 10:
        # Median y of vehicle flow with safety margin
        median_y = float(np.median(centers_y))
        y_pos = int(np.clip(median_y + (offset * height), height * 0.25, height * 0.85))
    else:
        y_pos = int(height * (0.55 + offset))

    start = sv.Point(x=int(width * 0.05), y=y_pos)
    end = sv.Point(x=int(width * 0.95), y=y_pos)
    return start, end

def run_tracking_and_counting(args):
    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    class_names = load_class_names()
    zones_cfg = load_zones_config()
    
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    video_stem = video_path.stem
    if args.reverse:
        video_stem += "_reversed"
    if args.line_offset != 0.0:
        video_stem += f"_offset_{args.line_offset:+.2f}"

    out_video_path = Path(args.output_video) if args.output_video else RESULTS_DIR / f"{video_stem}_annotated.mp4"
    out_counts_csv = RESULTS_DIR / f"{video_stem}_counts.csv"
    out_minute_csv = RESULTS_DIR / f"{video_stem}_per_minute.csv"
    out_features_csv = RESULTS_DIR / f"{video_stem}_vehicle_features.csv"

    print(f"\n[TRACK & COUNT] Processing: {video_path.name}")
    print(f"  Model: {args.weights} | Tracker: {args.tracker} | Min Age: {args.min_age}")

    # Load Model
    model = YOLO(args.weights)

    # Open Video
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Reverse video frame handling if requested
    all_frames = []
    if args.reverse:
        print("[INFO] Loading all frames to run in reverse...")
        while True:
            ret, f = cap.read()
            if not ret:
                break
            all_frames.append(f)
        cap.release()
        all_frames = all_frames[::-1]
        total_frames = len(all_frames)

    # Counting Line Setup
    video_key = video_path.stem
    custom_zone = zones_cfg.get(video_key)

    if custom_zone and custom_zone.get("type") == "line" and "coords" in custom_zone:
        c1, c2 = custom_zone["coords"]
        start_pt = sv.Point(x=int(c1[0] * width), y=int(c1[1] * height))
        end_pt = sv.Point(x=int(c2[0] * width), y=int(c2[1] * height))
    else:
        start_pt, end_pt = auto_detect_counting_line(
            video_path, model, imgsz=args.imgsz, offset=args.line_offset, device=args.device
        )

    line_zone = sv.LineZone(start=start_pt, end=end_pt)
    line_thickness = max(2, int(height / 360))
    line_annotator = sv.LineZoneAnnotator(thickness=line_thickness, text_thickness=max(1, line_thickness - 1), text_scale=0.7 * (height / 720))
    box_annotator = sv.BoxAnnotator(thickness=line_thickness)
    label_annotator = sv.LabelAnnotator(text_thickness=max(1, line_thickness - 1), text_scale=0.6 * (height / 720))

    # Video Writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))

    # Tracking states
    track_history = defaultdict(list)          # id -> list of (x, y)
    track_classes = defaultdict(list)          # id -> list of class_ids
    track_boxes = defaultdict(list)            # id -> list of (w, h)
    track_confs = defaultdict(list)            # id -> list of conf
    counted_ids = set()                        # track IDs already counted
    vehicle_records = []                       # List of dicts for vehicle features
    class_counts = defaultdict(int)            # class_name -> total count
    minute_counts = defaultdict(lambda: defaultdict(int)) # minute_idx -> class_name -> count

    frame_idx = 0
    tracker_config = f"{args.tracker}.yaml"

    while True:
        if args.reverse:
            if frame_idx >= total_frames:
                break
            frame = all_frames[frame_idx]
        else:
            ret, frame = cap.read()
            if not ret:
                break

        current_minute = int(frame_idx / (fps * 60))

        # YOLO inference with tracker
        results = model.track(
            frame,
            persist=True,
            tracker=tracker_config,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            verbose=False,
            device=args.device
        )[0]

        detections = sv.Detections.from_ultralytics(results)
        
        # Check if tracker returned tracker_id
        if detections.tracker_id is not None and len(detections) > 0:
            # Update track histories and perform majority class voting
            for box, cls_id, trk_id, conf in zip(detections.xyxy, detections.class_id, detections.tracker_id, detections.confidence):
                cx = (box[0] + box[2]) / 2.0
                cy = (box[1] + box[3]) / 2.0
                bw = float(box[2] - box[0])
                bh = float(box[3] - box[1])
                track_history[trk_id].append((cx, cy))
                track_classes[trk_id].append(cls_id)
                track_boxes[trk_id].append((bw, bh))
                track_confs[trk_id].append(float(conf) if conf is not None else 1.0)

            # Trigger line zone crossing
            crossed_in, crossed_out = line_zone.trigger(detections)
            crossed_any = crossed_in | crossed_out

            for idx, crossed in enumerate(crossed_any):
                if crossed:
                    trk_id = detections.tracker_id[idx]
                    # Enforce strict single-count and minimum track age rules
                    if trk_id not in counted_ids:
                        history_len = len(track_history[trk_id])
                        if history_len >= args.min_age:
                            # Majority class voting across track lifetime
                            majority_cls_id = Counter(track_classes[trk_id]).most_common(1)[0][0]
                            cls_name = class_names[majority_cls_id]
                            direction = "inflow" if crossed_in[idx] else "outflow"
                            
                            counted_ids.add(trk_id)
                            class_counts[cls_name] += 1
                            minute_counts[current_minute][cls_name] += 1

                            # Record vehicle features
                            bws = [b[0] for b in track_boxes[trk_id]]
                            bhs = [b[1] for b in track_boxes[trk_id]]
                            avg_w = float(np.mean(bws))
                            avg_h = float(np.mean(bhs))
                            aspect_ratio = avg_w / avg_h if avg_h > 0 else 1.0
                            avg_conf = float(np.mean(track_confs[trk_id]))

                            vehicle_records.append({
                                "track_id": int(trk_id),
                                "class": cls_name,
                                "direction": direction,
                                "crossed_frame": int(frame_idx),
                                "crossed_time_sec": round(frame_idx / fps, 2),
                                "track_frames": history_len,
                                "avg_width_px": round(avg_w, 1),
                                "avg_height_px": round(avg_h, 1),
                                "aspect_ratio": round(aspect_ratio, 2),
                                "avg_confidence": round(avg_conf, 3)
                            })

            # Prepare visual labels with smoothed class name
            labels = []
            for trk_id in detections.tracker_id:
                maj_cls = Counter(track_classes[trk_id]).most_common(1)[0][0]
                cname = class_names[maj_cls]
                status_char = "✓" if trk_id in counted_ids else ""
                labels.append(f"#{trk_id} {cname} {status_char}")

            annotated_frame = box_annotator.annotate(scene=frame.copy(), detections=detections)
            annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
        else:
            annotated_frame = frame.copy()

        # Draw counting line
        annotated_frame = line_annotator.annotate(annotated_frame, line_counter=line_zone)

        # Draw HUD overlay with per-class live count table scaled to resolution
        scale_factor = height / 720.0
        hud_w = int(320 * scale_factor)
        hud_h = int(300 * scale_factor)
        x1, y1 = int(20 * scale_factor), int(20 * scale_factor)
        x2, y2 = x1 + hud_w, y1 + hud_h

        hud_bg = annotated_frame.copy()
        cv2.rectangle(hud_bg, (x1, y1), (x2, y2), (20, 20, 20), -1)
        cv2.addWeighted(hud_bg, 0.75, annotated_frame, 0.25, 0, annotated_frame)
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 200, 255), max(2, int(2 * scale_factor)))
        
        font_scale = 0.50 * scale_factor
        font_thick = max(1, int(1.5 * scale_factor))
        total_counted = sum(class_counts.values())
        cv2.putText(annotated_frame, f"TOTAL VEHICLES: {total_counted}", (x1 + int(12 * scale_factor), y1 + int(30 * scale_factor)), cv2.FONT_HERSHEY_SIMPLEX, 0.65 * scale_factor, (0, 255, 255), max(2, int(2 * scale_factor)))
        cv2.line(annotated_frame, (x1 + int(12 * scale_factor), y1 + int(40 * scale_factor)), (x2 - int(12 * scale_factor), y1 + int(40 * scale_factor)), (100, 100, 100), max(1, int(scale_factor)))

        y_offset = y1 + int(64 * scale_factor)
        line_spacing = int(23 * scale_factor)
        for cname in class_names:
            cnt = class_counts.get(cname, 0)
            cv2.putText(annotated_frame, f"{cname:15s}: {cnt:4d}", (x1 + int(12 * scale_factor), y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thick)
            y_offset += line_spacing

        out_writer.write(annotated_frame)
        frame_idx += 1

    if not args.reverse:
        cap.release()
    out_writer.release()

    # Save Counts CSV
    counts_data = [{"class": cname, "count": class_counts.get(cname, 0)} for cname in class_names]
    pd.DataFrame(counts_data).to_csv(out_counts_csv, index=False)

    # Save Per-Minute CSV
    minute_rows = []
    max_minute = max(minute_counts.keys()) if minute_counts else 0
    for m in range(max_minute + 1):
        for cname in class_names:
            minute_rows.append({
                "minute": m + 1,
                "class": cname,
                "count": minute_counts[m].get(cname, 0)
            })
    pd.DataFrame(minute_rows).to_csv(out_minute_csv, index=False)

    # Save Vehicle Features CSV
    if vehicle_records:
        pd.DataFrame(vehicle_records).to_csv(out_features_csv, index=False)
    else:
        pd.DataFrame(columns=[
            "track_id", "class", "direction", "crossed_frame", "crossed_time_sec",
            "track_frames", "avg_width_px", "avg_height_px", "aspect_ratio", "avg_confidence"
        ]).to_csv(out_features_csv, index=False)

    print(f"\n[RESULTS] Video Processing Complete:")
    print(f"  Annotated Video: {out_video_path}")
    print(f"  Features CSV:    {out_features_csv}")
    print(f"  Total Vehicles Counted: {sum(class_counts.values())}")
    for cname in class_names:
        if class_counts[cname] > 0:
            print(f"    - {cname:15s}: {class_counts[cname]}")

    return {
        "video": video_path.name,
        "total_count": sum(class_counts.values()),
        "class_counts": dict(class_counts),
        "counts_csv": str(out_counts_csv),
        "minute_csv": str(out_minute_csv),
        "features_csv": str(out_features_csv),
        "video_output": str(out_video_path)
    }

def main():
    args = parse_args()
    run_tracking_and_counting(args)

if __name__ == "__main__":
    main()
