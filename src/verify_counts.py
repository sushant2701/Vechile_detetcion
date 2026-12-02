"""
Verification Tool: Compares Human Ground-Truth Hand Counts with System Automated Counts.

Reads:
- results/verification_sheet.csv (contains user hand counts: video, class, my_count)
- results/<video>_counts.csv (contains automated system counts)

Outputs:
- Detailed per-class and per-video comparison table
- Error metrics: Absolute Error, Percentage Error (MAPE), Precision/Recall indicators
- Saves full comparison report to results/verification_report.md
"""

import os
import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
SHEET_PATH = RESULTS_DIR / "verification_sheet.csv"
REPORT_PATH = RESULTS_DIR / "verification_report.md"

def parse_args():
    parser = argparse.ArgumentParser(description="Verify System Counts against Human Ground Truth")
    parser.add_argument("--sheet", type=str, default=str(SHEET_PATH), help="Path to filled verification sheet CSV")
    return parser.parse_args()

def verify_counts(sheet_path):
    sheet_file = Path(sheet_path)
    if not sheet_file.exists():
        print(f"[ERROR] Verification sheet not found at: {sheet_file}")
        print("Please ensure results/verification_sheet.csv exists and has been populated.")
        sys.exit(1)

    df_user = pd.read_csv(sheet_file)
    # Check if user has filled counts
    if "my_count" not in df_user.columns or df_user["my_count"].dropna().empty:
        print(f"[INFO] Verification sheet at {sheet_file} is currently empty or has no numeric hand counts.")
        print("To verify, open results/verification_sheet.csv, fill the 'my_count' column with your hand counts, and re-run:")
        print("  python src/verify_counts.py")
        return

    # Filter rows that have user counts
    df_valid = df_user.dropna(subset=["my_count"]).copy()
    df_valid["my_count"] = pd.to_numeric(df_valid["my_count"], errors="coerce")
    df_valid = df_valid.dropna(subset=["my_count"])

    if df_valid.empty:
        print("[INFO] No numeric values found in 'my_count' column.")
        return

    print("=" * 60)
    print("COUNT VERIFICATION: System vs Human Hand Counts")
    print("=" * 60)

    comparison_rows = []
    
    # Group by video
    for video_name, group in df_valid.groupby("video"):
        video_stem = Path(video_name).stem
        # Look for system counts file
        sys_counts_file = RESULTS_DIR / f"{video_stem}_counts.csv"
        sys_counts = {}
        if sys_counts_file.exists():
            df_sys = pd.read_csv(sys_counts_file)
            sys_counts = dict(zip(df_sys["class"], df_sys["count"]))
        else:
            print(f"[WARNING] System counts file not found for video: {video_name} ({sys_counts_file})")

        for _, row in group.iterrows():
            cname = str(row["class"]).strip()
            user_cnt = int(row["my_count"])
            sys_cnt = int(sys_counts.get(cname, 0))

            abs_error = abs(sys_cnt - user_cnt)
            pct_error = (abs_error / max(user_cnt, 1)) * 100.0

            comparison_rows.append({
                "video": video_name,
                "class": cname,
                "human_count": user_cnt,
                "system_count": sys_cnt,
                "abs_error": abs_error,
                "pct_error": pct_error
            })

    df_comp = pd.DataFrame(comparison_rows)

    # Print summary table
    print("\n--- Detailed Comparison Table ---")
    print(df_comp.to_string(index=False))

    mean_abs_error = df_comp["abs_error"].mean()
    mape = df_comp["pct_error"].mean()
    total_human = df_comp["human_count"].sum()
    total_sys = df_comp["system_count"].sum()
    total_diff = abs(total_sys - total_human)
    overall_pct_error = (total_diff / max(total_human, 1)) * 100.0

    print("\n" + "=" * 60)
    print("OVERALL SUMMARY METRICS")
    print("=" * 60)
    print(f"Total Human Ground Truth Count: {total_human}")
    print(f"Total System Automated Count:   {total_sys}")
    print(f"Overall Total Difference:       {total_diff} ({overall_pct_error:.2f}% error)")
    print(f"Mean Absolute Error (per class):{mean_abs_error:.2f}")
    print(f"Mean Absolute Pct Error (MAPE): {mape:.2f}%")

    # Generate Markdown Report
    report_lines = [
        "# Human Ground-Truth Verification Report\n",
        f"Generated automatically from `{sheet_path}`.\n",
        "## Summary Metrics\n",
        f"- **Total Human Count**: `{total_human}`",
        f"- **Total System Count**: `{total_sys}`",
        f"- **Overall Net Error**: `{overall_pct_error:.2f}%`",
        f"- **Mean Absolute Percentage Error (MAPE)**: `{mape:.2f}%`\n",
        "## Detailed Breakdown by Video & Class\n",
        "| Video File | Class | Human Count | System Count | Absolute Error | Pct Error (%) |",
        "|---|---|---|---|---|---|"
    ]

    for _, r in df_comp.iterrows():
        report_lines.append(
            f"| `{r['video']}` | `{r['class']}` | {int(r['human_count'])} | {int(r['system_count'])} | {int(r['abs_error'])} | {r['pct_error']:.2f}% |"
        )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"\n[REPORT] Saved full verification report to: {REPORT_PATH}")

def main():
    args = parse_args()
    verify_counts(args.sheet)

if __name__ == "__main__":
    main()
