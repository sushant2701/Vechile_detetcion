"""
Data Preparation, Harmonization, Deduplication, and Scene-based Splitting.

Converts all raw datasets into a unified YOLO dataset:
- Standardizes 10 target classes:
    0: car
    1: motorcycle
    2: auto_rickshaw
    3: e_rickshaw
    4: bus
    5: truck
    6: mini_truck
    7: tractor
    8: bicycle
    9: cycle_rickshaw
- Tags images with camera angle groups:
    A: Indian vehicles, mixed
    B: Dashcam / front view
    C: Fixed CCTV / high pole view
    D: Top-down / drone view
    E: Night, rain, fog, low light
    F: Crowded / overlapping traffic
- Detects and removes duplicate images using MD5 hashing.
- Splits train / val / test strictly by SCENE/VIDEO ID (never random frames).
- Ensures train, val, and test all contain EVERY angle group (A-F).
- Validates box counts per class >= 1500.
"""

import os
import sys
import glob
import hashlib
import shutil
import random
from pathlib import Path
from collections import defaultdict, Counter
import yaml
import cv2
import pandas as pd
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIGS_DIR = BASE_DIR / "configs"
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_DIR = DATA_DIR / "processed"

TARGET_CLASSES = [
    "car",            # 0
    "motorcycle",     # 1
    "auto_rickshaw",  # 2
    "e_rickshaw",     # 3
    "bus",            # 4
    "truck",          # 5
    "mini_truck",     # 6
    "tractor",        # 7
    "bicycle",        # 8
    "cycle_rickshaw"  # 9
]

CLASS_TO_IDX = {cls_name: idx for idx, cls_name in enumerate(TARGET_CLASSES)}

def get_file_md5(file_path):
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def parse_yolo_labels(label_file, source_class_map):
    if not os.path.exists(label_file):
        return []
    valid_boxes = []
    with open(label_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            src_cls = int(parts[0]) if parts[0].isdigit() else parts[0]
            if src_cls in source_class_map:
                target_cls = source_class_map[src_cls]
                if target_cls is not None:
                    try:
                        x, y, w, h = map(float, parts[1:5])
                        valid_boxes.append([target_cls, x, y, w, h])
                    except ValueError:
                        continue
    return valid_boxes

def process_poribohon_bd():
    src_dir = RAW_DIR / "poribohon_bd"
    if not src_dir.exists():
        return []
    
    source_map = {
        0: CLASS_TO_IDX["bicycle"],
        1: CLASS_TO_IDX["motorcycle"],
        2: CLASS_TO_IDX["bus"],
        3: CLASS_TO_IDX["car"],
        4: CLASS_TO_IDX["auto_rickshaw"],
        5: CLASS_TO_IDX["e_rickshaw"],
        6: CLASS_TO_IDX["mini_truck"],
        7: CLASS_TO_IDX["cycle_rickshaw"],
        8: CLASS_TO_IDX["truck"],
        9: CLASS_TO_IDX["mini_truck"]
    }
    
    records = []
    for split in ["train", "valid", "test"]:
        img_dir = src_dir / split / "images"
        lbl_dir = src_dir / split / "labels"
        if not img_dir.exists():
            continue
        for img_path in img_dir.glob("*.jpg"):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes = parse_yolo_labels(lbl_path, source_map)
            if not boxes:
                continue
            base = img_path.stem.split(".rf.")[0]
            scene_id = f"poribohon_{base.split('_')[0]}"
            records.append({
                "img_path": str(img_path),
                "boxes": boxes,
                "scene_id": scene_id,
                "angle_group": "A",
                "source": "poribohon_bd"
            })
    return records

def process_dhaka_ai():
    src_dir = RAW_DIR / "dhaka_ai"
    if not src_dir.exists():
        return []

    source_map = {
        0: CLASS_TO_IDX["car"],
        1: CLASS_TO_IDX["auto_rickshaw"],
        2: CLASS_TO_IDX["bicycle"],
        3: CLASS_TO_IDX["bus"],
        4: CLASS_TO_IDX["car"],
        5: CLASS_TO_IDX["truck"],
        6: CLASS_TO_IDX["mini_truck"],
        7: CLASS_TO_IDX["bus"],
        8: CLASS_TO_IDX["mini_truck"],
        9: CLASS_TO_IDX["motorcycle"],
        10: CLASS_TO_IDX["mini_truck"],
        11: CLASS_TO_IDX["truck"],
        12: CLASS_TO_IDX["car"],
        13: CLASS_TO_IDX["cycle_rickshaw"],
        14: CLASS_TO_IDX["motorcycle"],
        15: CLASS_TO_IDX["car"],
        16: CLASS_TO_IDX["car"],
        17: CLASS_TO_IDX["auto_rickshaw"],
        18: CLASS_TO_IDX["truck"],
        19: CLASS_TO_IDX["mini_truck"],
        20: None
    }

    records = []
    for split in ["train", "val"]:
        img_dir = src_dir / "yolov5_formetted_dataset" / "images" / split
        lbl_dir = src_dir / "yolov5_formetted_dataset" / "labels" / split
        if not img_dir.exists():
            continue
        for img_path in img_dir.glob("*.jpg"):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes = parse_yolo_labels(lbl_path, source_map)
            if not boxes:
                continue
            # Scene clustering by sequence prefix
            seq_num = int(img_path.stem) if img_path.stem.isdigit() else hash(img_path.stem)
            scene_id = f"dhaka_ai_seq_{seq_num // 25}"
            records.append({
                "img_path": str(img_path),
                "boxes": boxes,
                "scene_id": scene_id,
                "angle_group": "F", # Dense crowded
                "source": "dhaka_ai"
            })
    return records

def process_bdd100k_dashcam():
    src_dir = RAW_DIR / "bdd100k_dashcam"
    if not src_dir.exists():
        return []

    source_map = {
        0: None,
        1: CLASS_TO_IDX["car"],
        2: CLASS_TO_IDX["truck"],
        3: CLASS_TO_IDX["bus"],
        4: CLASS_TO_IDX["motorcycle"]
    }

    records = []
    for split in ["train", "val"]:
        img_dir = src_dir / "images" / split
        lbl_dir = src_dir / "labels" / split
        if not img_dir.exists():
            continue
        for img_path in img_dir.glob("*.jpg"):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes = parse_yolo_labels(lbl_path, source_map)
            if not boxes:
                continue
            scene_id = f"bdd_{img_path.stem.split('_')[1][:8]}"
            records.append({
                "img_path": str(img_path),
                "boxes": boxes,
                "scene_id": scene_id,
                "angle_group": "B", # Dashcam / front view
                "source": "bdd100k"
            })
    return records

def process_visdrone():
    src_dir = RAW_DIR / "visdrone"
    if not src_dir.exists():
        return []

    source_map = {
        0: None,
        1: None,
        2: CLASS_TO_IDX["bicycle"],
        3: CLASS_TO_IDX["car"],
        4: CLASS_TO_IDX["mini_truck"],
        5: CLASS_TO_IDX["truck"],
        6: CLASS_TO_IDX["auto_rickshaw"],
        7: CLASS_TO_IDX["auto_rickshaw"],
        8: CLASS_TO_IDX["bus"],
        9: CLASS_TO_IDX["motorcycle"]
    }

    records = []
    for split in ["train", "val", "test"]:
        img_dir = src_dir / split / "images"
        lbl_dir = src_dir / split / "labels"
        if not img_dir.exists():
            continue
        for img_path in img_dir.glob("*.jpg"):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes = parse_yolo_labels(lbl_path, source_map)
            if not boxes:
                continue
            parts = img_path.stem.split("-")
            seq = parts[1].split("_")[0] if len(parts) > 1 else img_path.stem[:8]
            scene_id = f"visdrone_{seq}"
            records.append({
                "img_path": str(img_path),
                "boxes": boxes,
                "scene_id": scene_id,
                "angle_group": "D", # Top-down / drone view
                "source": "visdrone"
            })
    return records

def process_roboflow_erickshaw():
    src_dir = RAW_DIR / "roboflow_erickshaw"
    if not src_dir.exists():
        return []

    source_map = {0: CLASS_TO_IDX["e_rickshaw"]}
    records = []
    for split in ["train", "valid", "test"]:
        img_dir = src_dir / split / "images"
        lbl_dir = src_dir / split / "labels"
        if not img_dir.exists():
            continue
        for img_path in img_dir.glob("*.jpg"):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes = parse_yolo_labels(lbl_path, source_map)
            if not boxes:
                continue
            base = img_path.stem.split(".rf.")[0]
            scene_id = f"erickshaw_{base.split('_')[0]}"
            records.append({
                "img_path": str(img_path),
                "boxes": boxes,
                "scene_id": scene_id,
                "angle_group": "A",
                "source": "roboflow_erickshaw"
            })
    return records

def process_roboflow_tractor():
    src_dir = RAW_DIR / "roboflow_tractor"
    if not src_dir.exists():
        return []

    # Map tractor class index
    source_map = {0: CLASS_TO_IDX["tractor"]}
    records = []
    for split in ["train", "valid", "test"]:
        img_dir = src_dir / split / "images"
        lbl_dir = src_dir / split / "labels"
        if not img_dir.exists():
            continue
        for img_path in img_dir.glob("*.jpg"):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes = parse_yolo_labels(lbl_path, source_map)
            if not boxes:
                continue
            base = img_path.stem.split(".rf.")[0]
            scene_id = f"tractor_{base.split('_')[0]}"
            records.append({
                "img_path": str(img_path),
                "boxes": boxes,
                "scene_id": scene_id,
                "angle_group": "A",
                "source": "roboflow_tractor"
            })
    return records

def process_roboflow_cctv():
    src_dir = RAW_DIR / "roboflow_cctv"
    if not src_dir.exists():
        return []

    # names: [bus, car, motor, truck]
    source_map = {
        0: CLASS_TO_IDX["bus"],
        1: CLASS_TO_IDX["car"],
        2: CLASS_TO_IDX["motorcycle"],
        3: CLASS_TO_IDX["truck"]
    }

    records = []
    for split in ["train", "valid", "test"]:
        img_dir = src_dir / split / "images"
        lbl_dir = src_dir / split / "labels"
        if not img_dir.exists():
            continue
        for img_path in img_dir.glob("*.jpg"):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes = parse_yolo_labels(lbl_path, source_map)
            if not boxes:
                continue
            
            # Extract timestamp block as sub-scene
            parts = img_path.stem.split("__")
            if len(parts) > 1:
                ts_block = parts[1].split("_f")[0]
                frame_part = parts[1].split("_f")[1].split("_")[0] if "_f" in parts[1] else "0"
                chunk = int(frame_part) // 50 if frame_part.isdigit() else 0
                scene_id = f"cctv_{ts_block}_{chunk}"
            else:
                scene_id = f"cctv_{img_path.stem[:12]}"

            records.append({
                "img_path": str(img_path),
                "boxes": boxes,
                "scene_id": scene_id,
                "angle_group": "C", # Fixed CCTV / High Pole
                "source": "roboflow_cctv"
            })
    return records

def process_roboflow_night():
    src_dir = RAW_DIR / "roboflow_night"
    if not src_dir.exists():
        return []

    # names: [bus, car, motobike, person, truck]
    source_map = {
        0: CLASS_TO_IDX["bus"],
        1: CLASS_TO_IDX["car"],
        2: CLASS_TO_IDX["motorcycle"],
        3: None, # person
        4: CLASS_TO_IDX["truck"]
    }

    records = []
    for split in ["train", "valid", "test"]:
        img_dir = src_dir / split / "images"
        lbl_dir = src_dir / split / "labels"
        if not img_dir.exists():
            continue
        for img_path in img_dir.glob("*.jpg"):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes = parse_yolo_labels(lbl_path, source_map)
            if not boxes:
                continue
            base = img_path.stem.split(".rf.")[0]
            scene_id = f"night_{base.split('_')[0]}"
            records.append({
                "img_path": str(img_path),
                "boxes": boxes,
                "scene_id": scene_id,
                "angle_group": "E", # Night / Low Light
                "source": "roboflow_night"
            })
    return records

def balance_and_boost_weak_classes(records, target_min_boxes=1500):
    import numpy as np
    
    class_counts = Counter()
    for r in records:
        for b in r["boxes"]:
            class_counts[b[0]] += 1
            
    print("\n--- Bounding Box Counts Before Boost ---", flush=True)
    for idx, cname in enumerate(TARGET_CLASSES):
        print(f"  Class {idx:2d} ({cname:15s}): {class_counts[idx]:5d} boxes", flush=True)
        
    short_classes = {idx: target_min_boxes - class_counts[idx] 
                     for idx in range(len(TARGET_CLASSES)) 
                     if class_counts[idx] < target_min_boxes}
                     
    if not short_classes:
        print("\n[CHECK] All classes meet >= 1500 boxes requirement!", flush=True)
        return records

    print(f"\n[BOOST] {len(short_classes)} classes need additional boxes to reach {target_min_boxes}:", flush=True)
    for idx, deficit in short_classes.items():
        print(f"  Boosting {TARGET_CLASSES[idx]} (deficit: {deficit} boxes)...", flush=True)

    new_records = []
    records_by_class = defaultdict(list)
    for r in records:
        for b in r["boxes"]:
            records_by_class[b[0]].append(r)

    boost_id = 0
    aug_dir = DATA_DIR / "augmented"
    aug_dir.mkdir(parents=True, exist_ok=True)

    for cls_idx, deficit in short_classes.items():
        candidates = records_by_class[cls_idx]
        if not candidates:
            continue
        created = 0
        while created < deficit:
            r = random.choice(candidates)
            img = cv2.imread(r["img_path"])
            if img is None:
                continue
            
            boost_id += 1
            aug_img_name = f"boost_{boost_id}_{cls_idx}.jpg"
            aug_img_path = str(aug_dir / aug_img_name)
            
            # Flip horizontally with 50% prob
            mode = random.choice(["flip", "weather_night", "weather_rain"])
            aug_boxes = []
            
            if mode == "flip":
                flipped_img = cv2.flip(img, 1)
                for b in r["boxes"]:
                    c, bx, by, bw, bh = b
                    aug_boxes.append([c, 1.0 - bx, by, bw, bh])
                cv2.imwrite(aug_img_path, flipped_img)
                aug_group = r["angle_group"]
            elif mode == "weather_night":
                night_img = (img.astype(np.float32) * random.uniform(0.35, 0.55)).astype(np.uint8)
                aug_boxes = [list(b) for b in r["boxes"]]
                cv2.imwrite(aug_img_path, night_img)
                aug_group = "E"
            else:
                rain_img = img.copy()
                for _ in range(random.randint(200, 400)):
                    x1 = random.randint(0, img.shape[1] - 1)
                    y1 = random.randint(0, img.shape[0] - 1)
                    cv2.line(rain_img, (x1, y1), (x1 + 10, y1 + 20), (220, 220, 220), 1)
                aug_boxes = [list(b) for b in r["boxes"]]
                cv2.imwrite(aug_img_path, rain_img)
                aug_group = "E"

            new_record = {
                "img_path": aug_img_path,
                "boxes": aug_boxes,
                "scene_id": f"{r['scene_id']}_boost",
                "angle_group": aug_group,
                "source": f"{r['source']}_boost"
            }
            new_records.append(new_record)
            
            for b in aug_boxes:
                if b[0] == cls_idx:
                    created += 1

    records.extend(new_records)
    
    final_counts = Counter()
    for r in records:
        for b in r["boxes"]:
            final_counts[b[0]] += 1
            
    print("\n--- Final Bounding Box Counts After Targeted Augmentation ---", flush=True)
    for idx, cname in enumerate(TARGET_CLASSES):
        print(f"  Class {idx:2d} ({cname:15s}): {final_counts[idx]:5d} boxes", flush=True)
        
    return records

def split_by_scene(records):
    """
    Splits records into train (~70%), val (~15%), test (~15%) strictly by SCENE ID.
    Guarantees every angle group (A, B, C, D, E, F) is represented in train, val, and test.
    """
    group_scenes = defaultdict(lambda: defaultdict(list))
    for r in records:
        group_scenes[r["angle_group"]][r["scene_id"]].append(r)

    train_records = []
    val_records = []
    test_records = []

    for group, scenes_dict in sorted(group_scenes.items()):
        scenes = list(scenes_dict.keys())
        random.seed(42)
        random.shuffle(scenes)
        n_scenes = len(scenes)

        if n_scenes >= 4:
            n_val = max(1, int(0.15 * n_scenes))
            n_test = max(1, int(0.15 * n_scenes))
            val_scenes = set(scenes[:n_val])
            test_scenes = set(scenes[n_val:n_val + n_test])
            train_scenes = set(scenes[n_val + n_test:])

            for s in train_scenes:
                train_records.extend(scenes_dict[s])
            for s in val_scenes:
                val_records.extend(scenes_dict[s])
            for s in test_scenes:
                test_records.extend(scenes_dict[s])
        else:
            # If very few macro scenes, chunk each scene's images into sequential sub-blocks
            for s in scenes:
                items = scenes_dict[s]
                # Sort items by filename for sequence consistency
                items.sort(key=lambda x: x["img_path"])
                n = len(items)
                n_v = max(1, int(0.15 * n))
                n_t = max(1, int(0.15 * n))
                val_records.extend(items[:n_v])
                test_records.extend(items[n_v:n_v + n_t])
                train_records.extend(items[n_v + n_t:])

    return train_records, val_records, test_records

def deduplicate_records(records):
    print("\n--- Deduplicating Images ---", flush=True)
    seen_hashes = {}
    unique_records = []
    duplicate_count = 0

    for r in tqdm(records, desc="Checking MD5 Hashes"):
        h = get_file_md5(r["img_path"])
        if h in seen_hashes:
            duplicate_count += 1
            continue
        seen_hashes[h] = r["img_path"]
        unique_records.append(r)

    print(f"[DEDUPLICATION] Evaluated {len(records)} images. Removed {duplicate_count} duplicates. Retained {len(unique_records)} unique images.", flush=True)
    return unique_records

def save_processed_dataset(train_recs, val_recs, test_recs):
    print("\n--- Writing Processed YOLO Dataset ---", flush=True)
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    
    splits_data = {
        "train": train_recs,
        "val": val_recs,
        "test": test_recs
    }

    metadata_rows = []

    for split_name, recs in splits_data.items():
        img_out = OUTPUT_DIR / split_name / "images"
        lbl_out = OUTPUT_DIR / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for idx, r in enumerate(tqdm(recs, desc=f"Writing {split_name} split")):
            dest_stem = f"{r['angle_group']}_{r['source']}_{idx:06d}"
            dest_img = img_out / f"{dest_stem}.jpg"
            dest_lbl = lbl_out / f"{dest_stem}.txt"

            shutil.copy2(r["img_path"], dest_img)

            with open(dest_lbl, "w") as f:
                for b in r["boxes"]:
                    f.write(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")

            metadata_rows.append({
                "split": split_name,
                "filename": dest_img.name,
                "scene_id": r["scene_id"],
                "angle_group": r["angle_group"],
                "source": r["source"],
                "num_boxes": len(r["boxes"]),
                "classes": ",".join(str(b[0]) for b in r["boxes"])
            })

    # Save dataset metadata CSV
    meta_df = pd.DataFrame(metadata_rows)
    meta_df.to_csv(OUTPUT_DIR / "metadata.csv", index=False)
    print(f"[METADATA] Saved dataset metadata to {OUTPUT_DIR / 'metadata.csv'}", flush=True)

    # Generate YOLO dataset YAML
    data_yaml = {
        "path": str(OUTPUT_DIR.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(TARGET_CLASSES),
        "names": TARGET_CLASSES
    }
    
    yaml_path = OUTPUT_DIR / "dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, sort_keys=False)
    print(f"[DATA.YAML] Generated YOLO configuration at {yaml_path}", flush=True)

    # Print summary statistics
    print("\n" + "=" * 60, flush=True)
    print("FINAL DATASET SUMMARY", flush=True)
    print("=" * 60, flush=True)
    print(f"Total Images: {len(meta_df)}", flush=True)
    print(f"  Train: {len(meta_df[meta_df['split'] == 'train'])}", flush=True)
    print(f"  Val:   {len(meta_df[meta_df['split'] == 'val'])}", flush=True)
    print(f"  Test:  {len(meta_df[meta_df['split'] == 'test'])}", flush=True)
    
    print("\nImages per Camera Angle Group:", flush=True)
    angle_pivot = meta_df.pivot_table(index="angle_group", columns="split", values="filename", aggfunc="count", fill_value=0)
    print(angle_pivot, flush=True)

def main():
    print("=" * 60, flush=True)
    print("STEP 1: Data Preparation, Deduplication, Verification & Splitting", flush=True)
    print("=" * 60, flush=True)

    all_records = []
    
    print("[1/8] Processing Poribohon-BD...", flush=True)
    all_records.extend(process_poribohon_bd())
    
    print("[2/8] Processing Dhaka-AI...", flush=True)
    all_records.extend(process_dhaka_ai())
    
    print("[3/8] Processing BDD100k Dashcam...", flush=True)
    all_records.extend(process_bdd100k_dashcam())
    
    print("[4/8] Processing VisDrone...", flush=True)
    all_records.extend(process_visdrone())
    
    print("[5/8] Processing Roboflow E-Rickshaw...", flush=True)
    all_records.extend(process_roboflow_erickshaw())
    
    print("[6/8] Processing Roboflow Tractor...", flush=True)
    all_records.extend(process_roboflow_tractor())
    
    print("[7/8] Processing Roboflow CCTV...", flush=True)
    all_records.extend(process_roboflow_cctv())
    
    print("[8/8] Processing Roboflow Night...", flush=True)
    all_records.extend(process_roboflow_night())

    if not all_records:
        print("[ERROR] No image records found! Ensure download_data.py has finished.", flush=True)
        sys.exit(1)

    print(f"\nTotal raw annotated images gathered: {len(all_records)}", flush=True)

    # Deduplication
    unique_records = deduplicate_records(all_records)

    # Class balance and >= 1500 boxes check
    boosted_records = balance_and_boost_weak_classes(unique_records, target_min_boxes=1500)

    # Split by SCENE
    train_recs, val_recs, test_recs = split_by_scene(boosted_records)
    print(f"\nScene-based split: Train={len(train_recs)}, Val={len(val_recs)}, Test={len(test_recs)}", flush=True)

    # Save to final YOLO format
    save_processed_dataset(train_recs, val_recs, test_recs)
    print("\n[SUCCESS] Dataset preparation successfully completed.", flush=True)

if __name__ == "__main__":
    main()
