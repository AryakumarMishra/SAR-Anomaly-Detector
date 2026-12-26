
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.cae import ConvolutionalAutoencoder


# Paths
PATCH_SIZE = 64
STRIDE = 16
INFERENCE_BATCH_SIZE = 128

IMAGE_DIR = PROJECT_ROOT / "data/SSDD/images/train"
ANNOTATION_FILE = PROJECT_ROOT / "data/SSDD/annotations/train.json"
VAL_CSV = PROJECT_ROOT / "data/SSDD/splits/val.csv"
CHECKPOINT = PROJECT_ROOT / "trained_models/checkpoints/best_cae.pth"

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs/evaluation/validation/anomaly_maps"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)



# Load model and checkpoint
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not CHECKPOINT.exists():
    raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

checkpoint = torch.load(CHECKPOINT, map_location=device)

model = ConvolutionalAutoencoder().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("VALIDATION ANOMALY-MAP GENERATION")
print("=" * 45)
print(f"Device: {device}")
print(f"Checkpoint epoch: {checkpoint['epoch']}")
print(f"Checkpoint validation MSE: {checkpoint['val_loss']:.6f}")



# Load validation image names and annotations
with open(VAL_CSV, newline="") as f:
    val_rows = list(csv.DictReader(f))

val_filenames = sorted({row["source_image"] for row in val_rows})

with open(ANNOTATION_FILE) as f:
    annotation_data = json.load(f)

image_info_by_name = {
    item["file_name"]: item for item in annotation_data["images"]
}

annotations_by_id = {}

for ann in annotation_data["annotations"]:
    annotations_by_id.setdefault(ann["image_id"], []).append(ann)

# Keep only filenames represented in the annotation JSON.
missing_metadata = [
    name for name in val_filenames
    if name not in image_info_by_name
]

if missing_metadata:
    raise RuntimeError(
        f"{len(missing_metadata)} validation images are missing "
        "from train.json. Example: {missing_metadata[:5]}"
    )

print(f"Validation images to process: {len(val_filenames)}")




# Sliding-window utilities
def window_starts(length, patch_size, stride):
    """Generate window positions and always include the final edge."""

    if length < patch_size:
        raise ValueError(f"Image dimension {length} is smaller than patch size {patch_size}.")

    starts = list(range(0, length - patch_size + 1, stride))
    final_start = length - patch_size

    if starts[-1] != final_start:
        starts.append(final_start)

    return starts


@torch.no_grad()
def make_anomaly_map(image):
    """
    Generate a full-resolution mean squared reconstruction-error map.

    Overlapping patch errors are averaged for each image pixel.
    """
    height, width = image.shape
    ys = window_starts(height, PATCH_SIZE, STRIDE)
    xs = window_starts(width, PATCH_SIZE, STRIDE)

    patches = []
    positions = []

    for y in ys:
        for x in xs:
            patch = image[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            # Same preprocessing used during CAE training.
            patch = patch.astype(np.float32) / 255.0
            patches.append(patch)
            positions.append((x, y))

    error_sum = np.zeros((height, width), dtype=np.float32)
    coverage = np.zeros((height, width), dtype=np.float32)

    for start in range(0, len(patches), INFERENCE_BATCH_SIZE):
        batch_patches = patches[start:start + INFERENCE_BATCH_SIZE]
        batch_positions = positions[start:start + INFERENCE_BATCH_SIZE]

        batch = torch.from_numpy(np.stack(batch_patches)[:, None, :, :]).to(device)
        reconstructed = model(batch)
        errors = ((reconstructed - batch) ** 2).squeeze(1).cpu().numpy()

        for error, (x, y) in zip(errors, batch_positions):
            error_sum[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ] += error

            coverage[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ] += 1.0

    anomaly_map = error_sum / np.maximum(coverage, 1.0)

    return anomaly_map



# Generate and save all validation anomaly maps
audit_rows = []
processed = 0
skipped = 0

for index, filename in enumerate(val_filenames, start=1):
    image_path = IMAGE_DIR / filename
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        print(f"WARNING: Could not read {filename}. Skipping.")
        skipped += 1
        continue

    info = image_info_by_name[filename]
    image_id = info["id"]

    expected_height = info["height"]
    expected_width = info["width"]
    actual_height, actual_width = image.shape

    if (actual_height != expected_height or actual_width != expected_width):
        raise ValueError(
            f"Dimension mismatch for {filename}: "
            f"JSON={expected_width}x{expected_height}, "
            f"image={actual_width}x{actual_height}"
        )

    anomaly_map = make_anomaly_map(image)

    if not np.isfinite(anomaly_map).all():
        raise ValueError(f"Non-finite values found in anomaly map: {filename}")

    output_path = OUTPUT_DIR / f"{Path(filename).stem}_anomaly.npy"

    np.save(output_path, anomaly_map)

    ship_count = len(annotations_by_id.get(image_id, []))
    audit_rows.append({
        "filename": filename,
        "image_id": image_id,
        "height": actual_height,
        "width": actual_width,
        "ship_count": ship_count,
        "mean_error": float(anomaly_map.mean()),
        "max_error": float(anomaly_map.max()),
        "min_error": float(anomaly_map.min()),
        "anomaly_map_file": output_path.name
    })

    processed += 1

    print(
        f"[{index}/{len(val_filenames)}] "
        f"{filename} | ships={ship_count} | "
        f"mean={anomaly_map.mean():.6f} | "
        f"max={anomaly_map.max():.6f}"
    )



# Save generation audit
audit_path = OUTPUT_DIR / "anomaly_map_audit.csv"

if audit_rows:
    with open(audit_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(audit_rows)

print("\nGENERATION SUMMARY\n")
print(f"Validation images listed: {len(val_filenames)}")
print(f"Successfully processed: {processed}")
print(f"Skipped: {skipped}")
print(f"Images with ships: {sum(row['ship_count'] > 0 for row in audit_rows)}")
print(f"Images without ships: {sum(row['ship_count'] == 0 for row in audit_rows)}")
print(f"Anomaly maps saved in: {OUTPUT_DIR}")
print(f"Audit CSV: {audit_path}")
