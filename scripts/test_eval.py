import json, statistics, argparse
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from compute_map import evaluate_predictions

RUNS = [
    ("baseline", "baseline_s2005", 640),
    ("baseline", "baseline_s1524", 640),
    ("baseline", "baseline_s3052", 640),
    ("imgsz960", "imgsz960_s2005", 960),
    ("imgsz960", "imgsz960_s1524", 960),
    ("imgsz960", "imgsz960_s3052", 960),
]

def ground_truth(split_dir):
    image_dir = Path(split_dir) / "images"
    label_dir = Path(split_dir) / "labels"
    ground_truth = {}

    for image_path in sorted(image_dir.glob("*.jpg")):
        with Image.open(image_path) as image:
            w, h = image.size
        boxes = []
        label_path = label_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            for line in label_path.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                xc, yc, bw, bh = map(float, parts[1:])
                boxes.append({
                    "class_id": int(float(parts[0])),
                    "bbox": [
                        round((xc - bw / 2) * w, 2),
                        round((yc - bh / 2) * h, 2),
                        round((xc + bw / 2) * w, 2),
                        round((yc + bh / 2) * h, 2),
                    ],
                })
        ground_truth[image_path.name] = boxes
    return ground_truth

def prediction(weights, split_dir, imgsz):
    model = YOLO(str(weights))
    image_dir = Path(split_dir) / "images"
    predictions = {}

    for image_path in sorted(image_dir.glob("*.jpg")):
        result = model.predict(str(image_path), imgsz=imgsz, conf=0.001, iou=0.5, verbose=False)[0]
        boxes = []

        for box in result.boxes:
            boxes.append({
                "class_id": int(box.cls.item()),
                "score": round(box.conf.item(), 5),
                "bbox":[
                    round(v, 2) for v in box.xyxy[0].tolist()
                ],
            })
        predictions[image_path.name] = boxes
    return predictions

def best_conf_f1(weights, imgsz):
    val_ground_truth = ground_truth("data/val")
    val_predictions = prediction(weights, "data/val", imgsz)
    best_conf, best_f1 = 0.25, -1.0
    for step in range(10, 85, 5):
        c = step / 100.0
        m = evaluate_predictions(val_ground_truth, val_predictions, iou_thr=0.5, conf_thr=c)
        if m["f1"] > best_f1:
            best_conf, best_f1 = c, m["f1"]
    return best_conf, best_f1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt", default="runs/imgsz960_s3052/weights/best.pt")
    args = parser.parse_args()

    output_dir = Path("results/test_eval")
    output_dir.mkdir(parents=True, exist_ok=True)

    weight = args.pt
    val_conf, val_f1 = best_conf_f1(weight, 960)
    print(f"val: conf={val_conf:.2f}, f1={val_f1:.4f}\n")

    test_ground_truth = ground_truth("data/test")
    with open(output_dir / "ground_truth.json", "w") as file:
        json.dump(test_ground_truth, file, indent=2)
    
    grouped = {
        "baseline": [],
        "imgsz960": [],    
    }
    summary = {
        "val_conf": val_conf,
        "runs": {},
    }

    for group, run_name, imgsz in RUNS:
        weights = Path("runs") / run_name / "weights" / "best.pt"
        predictions = prediction(weights, "data/test", imgsz)
        with open(output_dir / f"preds_{run_name}.json", "w") as file:
            json.dump(predictions, file, indent=2)
        metrics = evaluate_predictions(test_ground_truth, predictions, iou_thr=0.5, conf_thr=val_conf)
        grouped[group].append(metrics)
        summary["runs"][run_name] = metrics
        print(f"{run_name:<14} | test mAP@0.5={metrics["mAP@0.5"]:.4f} | P={metrics["precision"]:.4f} | R={metrics["recall"]:.4f}")
    
    for group, items in grouped.items():
        maps = [m["mAP@0.5"] for m in items]
        ps = [m["precision"] for m in items]
        rs = [m["recall"] for m in items]
        print(f"{group:<10} | mAP@0.5: {statistics.mean(maps):.4f} +- {statistics.stdev(maps):.4f} "
              f"| P: {statistics.mean(ps):.4f} +- {statistics.stdev(ps):.4f} "
              f"| R: {statistics.mean(rs):.4f} +- {statistics.stdev(rs):.4f} "
        )
    with open(output_dir / "test_summary.json", "w") as file:
        json.dump(summary, file, indent=2)

if __name__ == "__main__":
    main()