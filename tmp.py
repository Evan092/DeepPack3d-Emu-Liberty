import argparse
import glob
import json
import math
from pathlib import Path


def analyze_stability_logs(pattern: str) -> None:
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"No files matched pattern: {pattern}")
        return

    # Trackers for tilt threshold (tipped == True vs False)
    max_false_tilt = -math.inf
    min_true_tilt = math.inf
    tilt_true_samples = []

    # Collect all box records for two-pass wobble analysis
    wobble_false_records = []
    wobble_true_records = []

    # Formula / consistency counters
    total_steps = 0
    total_box_evals = 0
    logic_mismatches = 0
    score_mismatches = 0

    for filepath in files:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        for step in data.get("steps", []):
            total_steps += 1
            boxes = step.get("box_results", [])
            num_boxes = step.get("num_boxes", len(boxes))

            unstable_count = 0
            for box in boxes:
                total_box_evals += 1
                tilt = box["tilt_angle_degrees"]
                tipped = box["tipped"]
                wobbling = box["wobbling"]
                unstable = box["unstable"]

                # 1. Verify unstable == (tipped or wobbling)
                if unstable != (tipped or wobbling):
                    logic_mismatches += 1
                if unstable:
                    unstable_count += 1

                # 2. Update tilt bounds
                if tipped:
                    if tilt < min_true_tilt:
                        min_true_tilt = tilt
                    tilt_true_samples.append((tilt, filepath, step["step_index"], box["id"]))
                else:
                    if tilt > max_false_tilt:
                        max_false_tilt = tilt

                # 3. Store motion metrics for two-pass wobble bounding
                metrics = (
                    box["linear_speed"],
                    box["angular_speed"],
                    box["recent_drift"],
                    filepath,
                    step["step_index"],
                    box["id"],
                )
                if wobbling:
                    wobble_true_records.append(metrics)
                else:
                    wobble_false_records.append(metrics)

            # 4. Verify step stability_score == 1 - (num_unstable_boxes / num_boxes)
            if num_boxes > 0:
                expected_score = 1.0 - (unstable_count / num_boxes)
                logged_score = step.get("stability_score", expected_score)
                if not math.isclose(expected_score, logged_score, rel_tol=1e-5, abs_tol=1e-6):
                    score_mismatches += 1

    print(f"Scanned {len(files)} files | {total_steps} steps | {total_box_evals} box evaluations")
    print(f"Boolean logic mismatches (unstable != tipped or wobbling): {logic_mismatches}")
    print(f"Step score mismatches (score != 1 - unstable/total):       {score_mismatches}")
    print("-" * 72)

    # --- Tilt Threshold Report ---
    print("TILT THRESHOLD (tilt_angle_degrees):")
    print(f"  Max when tipped=False : {max_false_tilt:.8f}°")
    print(f"  Min when tipped=True  : {min_true_tilt:.8f}°")
    if max_false_tilt >= min_true_tilt:
        print("  WARNING: Overlapping bounds! Different episodes likely used different tilt configs.")
    else:
        print(f"  -> True cutoff lies in ({max_false_tilt:.6f}°, {min_true_tilt:.6f}°]")

    if tilt_true_samples:
        tilt_true_samples.sort(key=lambda x: x[0])
        print("  Lowest 5 tipped=True angles:")
        for val, fp, st, bid in tilt_true_samples[:5]:
            print(f"    {val:.6f}°  ({Path(fp).name}, step {st}, box {bid})")
    print("-" * 72)

    # --- Wobble Threshold Report (Two-Pass Isolation) ---
    metric_names = ["linear_speed", "angular_speed", "recent_drift"]
    lower_bounds = [0.0, 0.0, 0.0]

    # Pass 1: Strict lower bounds from wobbling=False (ALL metrics must be <= threshold)
    for idx in range(3):
        if wobble_false_records:
            lower_bounds[idx] = max(rec[idx] for rec in wobble_false_records)

    # Pass 2: Upper bounds from isolated wobbling=True boxes
    # (boxes where the OTHER two metrics are <= their lower bounds, so THIS metric had to trigger)
    upper_bounds = [math.inf, math.inf, math.inf]
    isolated_counts = [0, 0, 0]

    for rec in wobble_true_records:
        for idx in range(3):
            others = [j for j in range(3) if j != idx]
            if all(rec[j] <= lower_bounds[j] for j in others):
                isolated_counts[idx] += 1
                if rec[idx] < upper_bounds[idx]:
                    upper_bounds[idx] = rec[idx]

    print("WOBBLE THRESHOLDS (assuming OR across linear_speed, angular_speed, recent_drift):")
    for idx, name in enumerate(metric_names):
        lb = lower_bounds[idx]
        ub = upper_bounds[idx]
        iso = isolated_counts[idx]
        ub_str = f"{ub:.8f}" if math.isfinite(ub) else "N/A (never triggered in isolation)"
        print(f"  {name}:")
        print(f"    Lower bound (max wobbling=False) : {lb:.8f}")
        print(f"    Upper bound (min isolated True)  : {ub_str}  [isolated triggers: {iso}]")
        if math.isfinite(ub) and lb >= ub:
            print("    WARNING: Overlapping bounds! Configs may vary across files or condition isn't a pure OR.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reverse-engineer stability thresholds from episode JSON logs.")
    parser.add_argument(
        "pattern",
        nargs="?",
        default="stability_ep*.json",
        help="Glob pattern or path to JSON files (default: 'stability_ep*.json')",
    )
    args = parser.parse_args()
    analyze_stability_logs(args.pattern)
