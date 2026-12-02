"""
Vehicle Detection Engine for Indian Traffic (Pure Detection Only).

Features:
- YOLO-based per-frame vehicle detection.
- Clean bounding box annotations with class label and confidence score.
- NO tracking, NO counting lines/zones, NO ID assignment, NO counting logic/HUD.
- Saves clean annotated video directly to results/<video_stem>_detected.mp4.
"""

import argparse
from pathlib import Path
import yaml
import cv2
from ultralytics import YOLO
import supervision as sv

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIGS_DIR = BASE_DIR / "configs"
RESULTS_DIR = BASE_DIR / "results"
CLASSES_YAML = CONFIGS_DIR / "classes.yaml"


def parse_args():
    parser = argparse.ArgumentParser(description="Detect Vehicles in Video (No Tracking / No Counting)")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--weights", type=str, default="models/best.pt", help="YOLO checkpoint path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.50, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=960, help="Inference resolution")
    parser.add_argument("--device", type=str, default="0", help="Compute device ('0' or 'cpu')")
    parser.add_argument("--output", type=str, default=None, help="Output video path")
    return parser.parse_args()


def load_class_names():
    if CLASSES_YAML.exists():
        with open(CLASSES_YAML, "r") as f:
            data = yaml.safe_load(f)
            return data.get("names", None)
    return None


def run_detection(args):
    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_video_path = Path(args.output) if args.output else RESULTS_DIR / f"{video_path.stem}_detected.mp4"

    print(f"\n[DETECTION ONLY] Processing: {video_path.name}")
    print(f"  Model: {args.weights} | Conf: {args.conf} | IoU: {args.iou} | Device: {args.device}")

    # Load YOLO Model
    model = YOLO(args.weights)
    class_names = load_class_names() or model.names

    # Open Input Video
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Annotators (Supervision for clean boxes and labels)
    thickness = max(2, int(height / 480))
    box_annotator = sv.BoxAnnotator(thickness=thickness)
    label_annotator = sv.LabelAnnotator(
        text_thickness=max(1, thickness - 1),
        text_scale=0.55 * (height / 720)
    )

    # Video Writer (mp4v codec)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # YOLO inference (pure detection, no tracking)
            results = model.predict(
                frame,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                verbose=False,
                device=args.device
            )[0]

            detections = sv.Detections.from_ultralytics(results)

            if len(detections) > 0:
                labels = [
                    f"{class_names[cls_id]} {conf:.2f}"
                    for cls_id, conf in zip(detections.class_id, detections.confidence)
                ]
                annotated_frame = box_annotator.annotate(scene=frame.copy(), detections=detections)
                annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
            else:
                annotated_frame = frame

            out_writer.write(annotated_frame)
            frame_idx += 1

            if frame_idx % 500 == 0:
                print(f"  Processed {frame_idx}/{total_frames} frames ({frame_idx/total_frames*100:.1f}%)")

    finally:
        cap.release()
        out_writer.release()

    print(f"\n[COMPLETE] Pure Detection Video Saved:")
    print(f"  --> {out_video_path}")
    return str(out_video_path)


def main():
    args = parse_args()
    run_detection(args)


if __name__ == "__main__":
    main()
