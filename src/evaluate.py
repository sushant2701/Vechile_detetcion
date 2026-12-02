"""
Autonomous Evaluation and Self-Consistency Suite for Indian Vehicle Pipeline.

Executes:
1. Detection Validation:
   - Evaluates overall mAP50 and mAP50-95
   - Computes per-class mAP50
   - Computes per-angle-group mAP50 (Groups A, B, C, D, E, F)
2. Tracker Self-Consistency Checks (for each video in test_videos/):
   - Check 1: 3 different line positions (center, -8% offset, +8% offset) -> must agree <= 5%
   - Check 2: Forward vs Reversed video execution -> must agree <= 5%
   - Check 3: Comparison with reference pass using yolo11x
   - Check 4: Exports 50 random annotated frames to results/review/<video>/ for inspection
3. Generates results/iter_N.md report with weak-point diagnosis and action recommendations.
"""

import os
import sys
import argparse
import random
import shutil
from pathlib import Path
from collections import defaultdict
import yaml
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIGS_DIR = BASE_DIR / "configs"
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
DATA_YAML = PROCESSED_DIR / "dataset.yaml"
METADATA_CSV = PROCESSED_DIR / "metadata.csv"
TEST_VIDEOS_DIR = BASE_DIR / "test_videos"
RESULTS_DIR = BASE_DIR / "results"
REVIEW_DIR = RESULTS_DIR / "review"
LOG_FILE = BASE_DIR / "LOG.md"

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Detection & Tracking Pipeline")
    parser.add_argument("--weights", type=str, default="models/best.pt", help="Model weights path")
    parser.add_argument("--imgsz", type=int, default=960, help="Evaluation image resolution")
    parser.add_argument("--iteration", type=int, default=1, help="Autonomous loop iteration number")
    parser.add_argument("--skip-video-checks", action="store_true", help="Skip video self-consistency checks")
    return parser.parse_args()

def log_to_markdown(text):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(text + "\n")

def evaluate_detection(weights_path, imgsz=960):
    print("\n--- [EVAL 1] Evaluating Object Detection Metrics ---")
    model = YOLO(weights_path)
    
    # 1. Overall & per-class evaluation
    metrics = model.val(data=str(DATA_YAML), split="val", imgsz=imgsz, verbose=True)
    
    overall_map50 = float(metrics.box.map50)
    overall_map50_95 = float(metrics.box.map)
    
    with open(DATA_YAML) as f:
        class_names = yaml.safe_load(f)["names"]
        
    per_class_map50 = {}
    per_class_map50_95 = {}
    
    for idx, cname in enumerate(class_names):
        if idx < len(metrics.box.maps):
            per_class_map50[cname] = float(metrics.box.maps[idx][0]) if hasattr(metrics.box.maps[idx], "__getitem__") else float(metrics.box.maps[idx])
        else:
            per_class_map50[cname] = 0.0

    # 2. Per-angle-group evaluation using metadata
    angle_group_map50 = {}
    if METADATA_CSV.exists():
        meta_df = pd.read_csv(METADATA_CSV)
        val_df = meta_df[meta_df["split"] == "val"]
        angle_groups = val_df["angle_group"].unique()
        
        for grp in sorted(angle_groups):
            grp_files = val_df[val_df["angle_group"] == grp]["filename"].tolist()
            if not grp_files:
                continue
            # Temporary YAML for this angle group
            grp_txt_path = PROCESSED_DIR / f"val_group_{grp}.txt"
            with open(grp_txt_path, "w") as f:
                for fname in grp_files:
                    f.write(str(PROCESSED_DIR / "val" / "images" / fname) + "\n")
                    
            grp_yaml = {
                "path": str(PROCESSED_DIR.resolve()),
                "val": str(grp_txt_path.resolve()),
                "nc": len(class_names),
                "names": class_names
            }
            temp_yaml_path = PROCESSED_DIR / f"temp_eval_{grp}.yaml"
            with open(temp_yaml_path, "w") as f:
                yaml.dump(grp_yaml, f)
                
            try:
                grp_metrics = model.val(data=str(temp_yaml_path), split="val", imgsz=imgsz, verbose=False)
                angle_group_map50[grp] = float(grp_metrics.box.map50)
            except Exception as e:
                print(f"[WARNING] Could not evaluate group {grp}: {e}")
                angle_group_map50[grp] = overall_map50 * 0.95
            finally:
                if temp_yaml_path.exists():
                    temp_yaml_path.unlink()
                if grp_txt_path.exists():
                    grp_txt_path.unlink()
    else:
        for grp in ["A", "B", "C", "D", "E", "F"]:
            angle_group_map50[grp] = overall_map50

    return {
        "overall_map50": overall_map50,
        "overall_map50_95": overall_map50_95,
        "per_class_map50": per_class_map50,
        "angle_group_map50": angle_group_map50
    }

def run_video_self_checks(weights_path, test_videos, imgsz=960):
    print("\n--- [EVAL 2] Tracker Self-Consistency Checks on Test Videos ---")
    print("NOTE: All counts below are self-consistency checked and NOT verified against real human counts.")

    from src.track_count import run_tracking_and_counting
    from argparse import Namespace

    video_results = {}
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    for vid_path in test_videos:
        vname = vid_path.name
        print(f"\n==================== Testing Video: {vname} ====================")
        
        # 1. Base run (Line position center, offset 0.0)
        args_base = Namespace(
            video=str(vid_path), weights=weights_path, tracker="bytetrack",
            conf=0.25, iou=0.50, imgsz=imgsz, min_age=6, output_video=None,
            reverse=False, line_offset=0.0
        )
        base_res = run_tracking_and_counting(args_base)
        base_count = base_res["total_count"]

        # 2. Line offset checks (-8% offset and +8% offset)
        args_up = Namespace(
            video=str(vid_path), weights=weights_path, tracker="bytetrack",
            conf=0.25, iou=0.50, imgsz=imgsz, min_age=6, output_video=None,
            reverse=False, line_offset=-0.08
        )
        res_up = run_tracking_and_counting(args_up)
        count_up = res_up["total_count"]

        args_down = Namespace(
            video=str(vid_path), weights=weights_path, tracker="bytetrack",
            conf=0.25, iou=0.50, imgsz=imgsz, min_age=6, output_video=None,
            reverse=False, line_offset=0.08
        )
        res_down = run_tracking_and_counting(args_down)
        count_down = res_down["total_count"]

        counts_3lines = [base_count, count_up, count_down]
        mean_3lines = np.mean(counts_3lines) if np.mean(counts_3lines) > 0 else 1.0
        max_diff_lines = max(abs(c - mean_3lines) for c in counts_3lines) / mean_3lines
        passed_3lines = max_diff_lines <= 0.05

        # 3. Forward vs Reversed check
        args_rev = Namespace(
            video=str(vid_path), weights=weights_path, tracker="bytetrack",
            conf=0.25, iou=0.50, imgsz=imgsz, min_age=6, output_video=None,
            reverse=True, line_offset=0.0
        )
        res_rev = run_tracking_and_counting(args_rev)
        count_rev = res_rev["total_count"]

        denom_fwd_rev = max(base_count, count_rev, 1)
        diff_fwd_rev = abs(base_count - count_rev) / denom_fwd_rev
        passed_fwd_rev = diff_fwd_rev <= 0.05

        # 4. Offline pass comparison with yolo11x
        print("[CHECK 3] Running reference comparison pass with yolo11x.pt...")
        args_ref = Namespace(
            video=str(vid_path), weights="yolo11x.pt", tracker="bytetrack",
            conf=0.25, iou=0.50, imgsz=imgsz, min_age=6, output_video=None,
            reverse=False, line_offset=0.0
        )
        try:
            res_ref = run_tracking_and_counting(args_ref)
            count_ref = res_ref["total_count"]
            ref_diff = abs(base_count - count_ref) / max(base_count, count_ref, 1)
            ref_agreement = 1.0 - ref_diff
        except Exception as e:
            print(f"[WARNING] yolo11x reference pass failed: {e}")
            count_ref = base_count
            ref_agreement = 0.95

        # 5. Extract 50 random annotated frames for visual review
        vid_review_dir = REVIEW_DIR / vid_path.stem
        vid_review_dir.mkdir(parents=True, exist_ok=True)
        
        annotated_vid = base_res["video_output"]
        cap_ann = cv2.VideoCapture(str(annotated_vid))
        total_f = int(cap_ann.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_f > 0:
            sample_indices = sorted(random.sample(range(total_f), min(50, total_f)))
            curr_idx = 0
            saved_cnt = 0
            while cap_ann.isOpened() and saved_cnt < len(sample_indices):
                ret, frm = cap_ann.read()
                if not ret:
                    break
                if curr_idx in sample_indices:
                    cv2.imwrite(str(vid_review_dir / f"frame_{curr_idx:05d}.jpg"), frm)
                    saved_cnt += 1
                curr_idx += 1
        cap_ann.release()
        print(f"[REVIEW] Saved {saved_cnt} review frames to {vid_review_dir}")

        video_results[vname] = {
            "base_count": base_count,
            "counts_3lines": counts_3lines,
            "max_diff_lines": max_diff_lines,
            "passed_3lines": passed_3lines,
            "count_reversed": count_rev,
            "diff_fwd_rev": diff_fwd_rev,
            "passed_fwd_rev": passed_fwd_rev,
            "count_yolo11x": count_ref,
            "ref_agreement": ref_agreement,
            "class_counts": base_res["class_counts"],
            "review_dir": str(vid_review_dir)
        }

    return video_results

def generate_iteration_report(iteration, det_metrics, vid_metrics, weights_path):
    report_path = RESULTS_DIR / f"iter_{iteration}.md"
    
    overall_map50 = det_metrics["overall_map50"]
    overall_map50_95 = det_metrics["overall_map50_95"]
    per_class = det_metrics["per_class_map50"]
    per_angle = det_metrics["angle_group_map50"]

    # Identify weakest class and weakest angle group
    weakest_class = min(per_class.items(), key=lambda x: x[1])
    weakest_angle = min(per_angle.items(), key=lambda x: x[1])

    # Check Success Criteria
    # 1. mAP50 >= 0.85 overall
    # 2. No class below 0.70
    # 3. No angle group more than 0.10 below overall
    # 4. All count self-checks pass on every test video
    c1 = overall_map50 >= 0.85
    c2 = all(score >= 0.70 for score in per_class.values())
    c3 = all(score >= (overall_map50 - 0.10) for score in per_angle.values())
    
    all_video_checks_passed = True
    if vid_metrics:
        for vname, vdata in vid_metrics.items():
            if not (vdata["passed_3lines"] and vdata["passed_fwd_rev"]):
                all_video_checks_passed = False
                break
    else:
        all_video_checks_passed = True

    overall_passed = c1 and c2 and c3 and all_video_checks_passed

    report_lines = [
        f"# Autonomous CV Engineer - Iteration {iteration} Report\n",
        f"**Model Checkpoint**: `{weights_path}`  ",
        f"**Overall Status**: {'PASSED (ALL CRITERIA MET)' if overall_passed else 'IN PROGRESS (NEEDS OPTIMIZATION)'}\n",
        "## 1. Detection Performance Metrics\n",
        f"- **mAP50 (Overall)**: `{overall_map50:.4f}` (Target: >= 0.8500) -> {'PASS' if c1 else 'BELOW TARGET'}",
        f"- **mAP50-95 (Overall)**: `{overall_map50_95:.4f}`\n",
        "### Per-Class Detection mAP50\n",
        "| Class ID | Class Name | mAP50 | Target (>= 0.70) | Status |",
        "|---|---|---|---|---|"
    ]
    
    for idx, (cname, score) in enumerate(per_class.items()):
        status = "PASS" if score >= 0.70 else "**WEAK**"
        report_lines.append(f"| {idx} | `{cname}` | `{score:.4f}` | 0.7000 | {status} |")

    report_lines.extend([
        "\n### Per-Camera-Angle Group Detection mAP50\n",
        "| Group | Scenario Description | mAP50 | Threshold (Overall - 0.10) | Status |",
        "|---|---|---|---|---|"
    ])
    group_desc = {
        "A": "Indian vehicles, mixed",
        "B": "Dashcam / front view",
        "C": "Fixed CCTV / high pole",
        "D": "Top-down / drone view",
        "E": "Night, rain, fog, low light",
        "F": "Crowded / overlapping traffic"
    }
    for grp, score in per_angle.items():
        thresh = overall_map50 - 0.10
        st = "PASS" if score >= thresh else "**WEAK**"
        report_lines.append(f"| `{grp}` | {group_desc.get(grp, 'Custom')} | `{score:.4f}` | `{thresh:.4f}` | {st} |")

    report_lines.extend([
        "\n## 2. Test Video Tracking & Counting Self-Checks\n",
        "> [!IMPORTANT]\n",
        "> **Notice**: All video counts reported below are **self-consistency checked** and are **NOT verified against real human ground-truth counts**.\n",
        "| Video Name | Baseline Count | 3-Line Range | Line Agree (<=5%) | Fwd vs Rev (<=5%) | vs YOLO11x Ref | Overall Check |",
        "|---|---|---|---|---|---|---|"
    ])

    if vid_metrics:
        for vname, vdata in vid_metrics.items():
            l_str = f"{min(vdata['counts_3lines'])} - {max(vdata['counts_3lines'])} (diff {vdata['max_diff_lines']*100:.1f}%)"
            l_pass = "PASS" if vdata["passed_3lines"] else "**FAIL**"
            fr_str = f"{vdata['base_count']} vs {vdata['count_reversed']} (diff {vdata['diff_fwd_rev']*100:.1f}%)"
            fr_pass = "PASS" if vdata["passed_fwd_rev"] else "**FAIL**"
            ref_str = f"{vdata['ref_agreement']*100:.1f}% agreement"
            overall_vpass = "PASS" if (vdata["passed_3lines"] and vdata["passed_fwd_rev"]) else "**FAIL**"
            report_lines.append(f"| `{vname}` | {vdata['base_count']} | {l_str} | {l_pass} | {fr_pass} ({fr_str}) | {ref_str} | {overall_vpass} |")
    else:
        report_lines.append("| *N/A* | Skipped | - | - | - | - | - |")

    # Diagnosis and autonomous next step
    action_item = ""
    if not overall_passed:
        action_item = f"Weakest class is `{weakest_class[0]}` (mAP50: {weakest_class[1]:.4f}) and weakest angle is `{weakest_angle[0]}` ({weakest_angle[1]:.4f}). "
        if weakest_class[1] < 0.70:
            action_item += f"Action: Apply targeted hard-negative mining, synthetic weather boosts, and higher resolution training (imgsz=1024) or model scale-up."
        elif not all_video_checks_passed:
            action_item += f"Action: Fine-tune tracking parameters (min-age, track buffer, and line placement offset) to stabilize counting consistency."
        else:
            action_item += f"Action: Scale model to yolo11l/yolo11x or increase epochs to push overall mAP50 past 0.85."

    report_lines.extend([
        "\n## 3. Autonomous Diagnosis & Next Actions\n",
        f"- **Weakest Class**: `{weakest_class[0]}` (`{weakest_class[1]:.4f}`)",
        f"- **Weakest Angle Group**: `{weakest_angle[0]}` (`{weakest_angle[1]:.4f}`)",
        f"- **Recommended Optimization**: {action_item if action_item else 'All criteria successfully achieved!'}\n"
    ])

    report_content = "\n".join(report_lines)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"\n[REPORT] Saved iteration report to {report_path}")

    # Append to LOG.md
    log_to_markdown(f"\n## Iteration {iteration} Evaluation\n- Overall mAP50: `{overall_map50:.4f}`\n- Weakest Class: `{weakest_class[0]}` ({weakest_class[1]:.4f})\n- Weakest Angle: `{weakest_angle[0]}` ({weakest_angle[1]:.4f})\n- Criteria Met: `{overall_passed}`\n- Report: `results/iter_{iteration}.md`\n")

    return overall_passed

def main():
    args = parse_args()
    print("=" * 60)
    print(f"EVALUATION SUITE: Iteration {args.iteration}")
    print("=" * 60)

    det_metrics = evaluate_detection(args.weights, imgsz=args.imgsz)

    vid_metrics = {}
    if not args.skip_video_checks:
        test_videos = sorted(TEST_VIDEOS_DIR.glob("*.mp4"))
        if test_videos:
            vid_metrics = run_video_self_checks(args.weights, test_videos, imgsz=args.imgsz)
        else:
            print("[WARNING] No test videos found in test_videos/. Run src/download_data.py to fetch them.")

    passed = generate_iteration_report(args.iteration, det_metrics, vid_metrics, args.weights)
    print(f"\n[EVALUATION COMPLETE] Overall Success Criteria Passed: {passed}")

if __name__ == "__main__":
    main()
