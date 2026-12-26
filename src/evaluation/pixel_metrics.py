import csv
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score



# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MASK_DIR = PROJECT_ROOT / "outputs/evaluation/validation/ground_truth_masks"
ANOMALY_DIR = PROJECT_ROOT / "outputs/evaluation/validation/anomaly_maps"
OUTPUT_DIR = PROJECT_ROOT / "outputs/evaluation/validation/metrics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Evaluation
def evaluate():

    map_files = sorted(ANOMALY_DIR.glob("*_anomaly.npy"))

    if not map_files:
        raise FileNotFoundError(f"No anomaly maps found in {ANOMALY_DIR}")

    results = []

    print("PIXEL-LEVEL EVALUATION\n")
    print(f"Anomaly maps found: {len(map_files)}")

    for index, map_path in enumerate(map_files, start=1):
        stem = map_path.stem.replace("_anomaly", "")
        mask_path = MASK_DIR / f"{stem}_mask.png"

        if not mask_path.exists():
            raise FileNotFoundError(f"Ground-truth mask missing: {mask_path}")

        anomaly_map = np.load(map_path)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise ValueError(f"Could not read mask: {mask_path}")

        if anomaly_map.shape != mask.shape:
            raise ValueError(
                f"Dimension mismatch for {stem}: "
                f"map={anomaly_map.shape}, "
                f"mask={mask.shape}"
            )

        if not np.isfinite(anomaly_map).all():
            raise ValueError(f"Non-finite anomaly scores in {stem}")

        # Ground-truth labels:
        # 1 = ship pixel
        # 0 = background pixel

        y_true = (mask > 0).astype(np.uint8).ravel()
        y_score = anomaly_map.ravel()

        if len(np.unique(y_true)) < 2:
            print(f"Skipping {stem}: only one class in mask.")
            continue

        roc_auc = roc_auc_score(y_true, y_score)
        average_precision = average_precision_score(y_true, y_score)
        ship_pixels = int(y_true.sum())
        background_pixels = int(len(y_true) - ship_pixels)

        results.append({
            "filename": f"{stem}.jpg",
            "ship_pixels": ship_pixels,
            "background_pixels": background_pixels,
            "ship_pixel_ratio": ship_pixels / len(y_true),
            "roc_auc": roc_auc,
            "average_precision": average_precision
        })

        print(
            f"[{index}/{len(map_files)}] "
            f"{stem} | "
            f"ROC-AUC={roc_auc:.4f} | "
            f"AP={average_precision:.4f}"
        )

    if not results:
        raise RuntimeError("No images could be evaluated.")

    
    # Save per-image results
    results_df = pd.DataFrame(results)
    per_image_path = OUTPUT_DIR / "per_image_metrics.csv"
    results_df.to_csv(per_image_path, index=False)

    # Macro-average metrics
    summary = {
        "images_evaluated": len(results_df),
        "mean_roc_auc": results_df["roc_auc"].mean(),
        "std_roc_auc": results_df["roc_auc"].std(),
        "mean_average_precision": (results_df["average_precision"].mean()),
        "std_average_precision": (results_df["average_precision"].std()),
        "mean_ship_pixel_ratio": (results_df["ship_pixel_ratio"].mean())
    }

    summary_path = OUTPUT_DIR / "pixel_metrics_summary.csv"

    pd.DataFrame([summary]).to_csv(summary_path, index=False)

    # printing summary
    print("\nEVALUATION SUMMARY\n")

    for key, value in summary.items():
        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print(f"\nPer-image results: {per_image_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    evaluate()