
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_annotations(annotation_file):
    """Loading COCO-style SSDD annotations and organize them by image ID."""

    with open(annotation_file, "r") as f:
        data = json.load(f)

    images = data["images"]
    annotations_by_id = {}

    for annotation in data["annotations"]:
        if annotation.get("ignore", 0):
            continue
        annotations_by_id.setdefault(annotation["image_id"], []).append(annotation)

    return images, annotations_by_id


def annotation_to_mask(annotation, height, width):
    """
    Rasterize a single annotation.

    Uses segmentation polygons when valid.
    Falls back to bounding box if polygon data is absent or invalid.

    Returns:
        mask: uint8 binary mask, values 0 and 1
        method: 'polygon' or 'bbox'
    """

    mask = np.zeros((height, width), dtype=np.uint8)
    segmentation = annotation.get("segmentation")
    valid_polygons = []

    if isinstance(segmentation, list):
        for polygon in segmentation:
            if not isinstance(polygon, list) or len(polygon) < 6:
                continue

            if len(polygon) % 2 != 0:
                continue

            points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)

            if not np.isfinite(points).all():
                continue

            points = np.round(points).astype(np.int32)

            # Clip coordinates to image boundaries.
            points[:, 0] = np.clip(points[:, 0], 0, width - 1)
            points[:, 1] = np.clip(points[:, 1], 0, height - 1)

            if len(points) >= 3:
                valid_polygons.append(points)

    if valid_polygons:
        cv2.fillPoly(mask, valid_polygons, 1)
        return mask, "polygon"

    # Bounding-box fallback: COCO bbox format [x, y, w, h].
    bbox = annotation.get("bbox")

    if bbox is not None and len(bbox) == 4:
        x, y, w, h = bbox

        x1 = int(np.floor(x))
        y1 = int(np.floor(y))
        x2 = int(np.ceil(x + w))
        y2 = int(np.ceil(y + h))

        x1 = np.clip(x1, 0, width - 1)
        y1 = np.clip(y1, 0, height - 1)
        x2 = np.clip(x2, 0, width - 1)
        y2 = np.clip(y2, 0, height - 1)

        if x2 >= x1 and y2 >= y1:
            mask[y1:y2 + 1, x1:x2 + 1] = 1

        return mask, "bbox"

    return mask, "invalid"


def generate_image_mask(image_info, annotations):
    """Generate a combined binary ship mask for one image."""

    height = image_info["height"]
    width = image_info["width"]

    combined_mask = np.zeros(
        (height, width), dtype=np.uint8
    )

    polygon_count = 0
    bbox_fallback_count = 0
    invalid_count = 0

    for annotation in annotations:
        mask, method = annotation_to_mask(
            annotation, height, width
        )

        combined_mask = np.maximum(
            combined_mask, mask
        )

        if method == "polygon":
            polygon_count += 1
        elif method == "bbox":
            bbox_fallback_count += 1
        else:
            invalid_count += 1

    return (
        combined_mask,
        polygon_count,
        bbox_fallback_count,
        invalid_count,
    )


def process_split(split):
    """Generate binary ship masks for the selected SSDD split."""

    if split not in {"validation", "test"}:
        raise ValueError(
            "Split must be either 'validation' or 'test'."
        )

    if split == "validation":
        annotation_file = PROJECT_ROOT/ "data/SSDD/annotations/train.json"
        image_dir = PROJECT_ROOT/ "data/SSDD/images/train"
        split_csv = PROJECT_ROOT/ "data/SSDD/splits/val.csv"

        # Only images held out from CAE training.
        import csv

        with open(split_csv, newline="") as f:
            val_rows = list(csv.DictReader(f))

        selected_filenames = {row["source_image"] for row in val_rows}

    else:
        annotation_file = PROJECT_ROOT/ "data/SSDD/annotations/test.json"
        image_dir = PROJECT_ROOT/ "data/SSDD/images/test"
        selected_filenames = None

    output_dir = PROJECT_ROOT/ "outputs/evaluation"/ split/ "ground_truth_masks"

    output_dir.mkdir(parents=True, exist_ok=True)
    images, annotations_by_id = load_annotations(annotation_file)

    if selected_filenames is not None:
        images = [
            image for image in images
            if image["file_name"] in selected_filenames
        ]

    audit_rows = []

    total_ships = 0
    total_polygon = 0
    total_bbox_fallback = 0
    total_invalid = 0

    for image_info in images:
        image_id = image_info["id"]
        filename = image_info["file_name"]

        image_path = image_dir / filename

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            print(f"[SKIP] Could not read: {image_path}")
            continue

        height, width = image.shape

        if (
            height != image_info["height"]
            or width != image_info["width"]
        ):
            print(f"[WARNING] Dimension mismatch: {filename}")

        annotations = annotations_by_id.get(image_id, [])
        mask, polygon_count, bbox_count, invalid_count = generate_image_mask(image_info, annotations)
        output_path = output_dir/ f"{Path(filename).stem}_mask.png"

        # Save binary masks as 0/255 PNG.
        cv2.imwrite(str(output_path), mask * 255)

        total_ships += len(annotations)
        total_polygon += polygon_count
        total_bbox_fallback += bbox_count
        total_invalid += invalid_count

        audit_rows.append({
            "filename": filename,
            "image_id": image_id,
            "width": width,
            "height": height,
            "num_ships": len(annotations),
            "polygon_annotations": polygon_count,
            "bbox_fallbacks": bbox_count,
            "invalid_annotations": invalid_count,
            "mask_pixels": int(mask.sum()),
            "mask_path": str(output_path.relative_to(
                PROJECT_ROOT
            )),
        })

    import csv

    audit_path = output_dir / "mask_audit.csv"

    if audit_rows:
        with open(audit_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=audit_rows[0].keys()
            )
            writer.writeheader()
            writer.writerows(audit_rows)

    print("\nGROUND-TRUTH MASK GENERATION")
    print("=" * 40)
    print(f"Split: {split}")
    print(f"Images processed: {len(audit_rows)}")
    print(f"Ships annotated: {total_ships}")
    print(f"Polygon annotations: {total_polygon}")
    print(f"Bounding-box fallbacks: {total_bbox_fallback}")
    print(f"Invalid annotations: {total_invalid}")
    print(f"Output directory: {output_dir}")
    print(f"Audit CSV: {audit_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    args = parser.parse_args()
    process_split(args.split)