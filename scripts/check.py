import argparse
import hashlib
from collections import Counter
from pathlib import Path
from PIL import Image

IMAGE_EXTS = {".jpg"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()

    split_dir = Path(args.input)
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"

    classes_file = split_dir / "classes.txt"
    classes = [line.strip() for line in classes_file.read_text().splitlines() if line.strip()]
    print("Classes:", {i: name for i, name in enumerate(classes)})

    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    class_counts = Counter()
    positive_imgs = 0
    negative_imgs = 0
    missing_labels = []
    invalid_boxes = []
    corrupt_imgs = []
    seen_hashes = {}
    duplicates = []

    for img_path in images:
        h = hashlib.md5(img_path.read_bytes()).hexdigest()
        if h in seen_hashes:
            duplicates.append((seen_hashes[h], img_path.name))
        else:
            seen_hashes[h] = img_path.name

        try:
            with Image.open(img_path) as im:
                im.verify()
        except Exception:
            corrupt_imgs.append(img_path.name)

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            missing_labels.append(img_path.name)
            continue

        lines = [line.strip() for line in lbl_path.read_text().splitlines() if line.strip()]
        if not lines:
            negative_imgs += 1
            continue

        positive_imgs += 1
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                invalid_boxes.append((img_path.name, line))
                continue
            cls_id = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:])
            valid = (0 <= cls_id < len(classes)) and (0 <= xc <= 1) and (0 <= yc <= 1) and (0 < w <= 1) and (0 < h <= 1)
            if not valid:
                invalid_boxes.append((img_path.name, line))
            else:
                class_counts[classes[cls_id]] += 1

    total_mb = sum(p.stat().st_size for p in images) / (1024 * 1024)
    print(f"\nTotal images   : {len(images)} ({total_mb:.1f} MB)")
    print(f"Positive (≥1)  : {positive_imgs}")
    print(f"Negative (0)   : {negative_imgs}")
    print(f"Total boxes    : {sum(class_counts.values())}")
    print("Boxes per class:", dict(class_counts))
    print(f"\nIssues -> missing_labels={len(missing_labels)}, invalid_boxes={len(invalid_boxes)}, corrupt={len(corrupt_imgs)}, duplicates={len(duplicates)}")


if __name__ == "__main__":
    main()