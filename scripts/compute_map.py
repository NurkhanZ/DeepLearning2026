import argparse, json
from pathlib import Path

CLASSES = {0: "cigarette_butt", 1: "paper", 2: "plastic"}

def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    if union > 0:
        return inter / union
    else:
        return 0.0

def ap(rs, ps):
    mp = [0.0] + ps + [0.0]
    mr = [0.0] + rs + [1.0]
    for i in range(len(mp) - 2, -1, -1):
        mp[i] = max(mp[i], mp[i+1])
    ap = 0.0
    for i in range(1, len(mr)):
        if mr[i] != mr[i-1]:
            ap += (mr[i] - mr[i-1]) * mp[i]
    return ap

def evaluate_predictions(ground_truth_by_image, prediction_by_image, iou_thr=0.5, conf_thr=0.25):
    ap_per_class = {}
    total_true_positive, total_false_positive, total_ground_truth = 0, 0, 0

    for class_id, class_name in CLASSES.items():
        ground_truth_class = {}
        num_ground_truth = 0
        for image, boxes in ground_truth_by_image.items():
            class_boxes = [box["bbox"] for box in boxes if box["class_id"] == class_id]
            ground_truth_class[image] = {
                "boxes": class_boxes,
                "matched": [False] * len(class_boxes)
            }
            num_ground_truth += len(class_boxes)
        
        predictions = []
        for image, boxes in prediction_by_image.items():
            for box in boxes:
                if box["class_id"] == class_id:
                    predictions.append((box["score"], image, box["bbox"]))
        predictions.sort(key=lambda x: x[0], reverse=True)
    
        true_positive_cu, false_positive_cu = 0, 0
        recalls, precisions = [], []

        for score, image, pbox in predictions:
            g = ground_truth_class.get(image, {
                "boxes": [],
                "matched": []
            })
            best_iou, best_idx = 0.0, -1
            for idx, gbox in enumerate(g["boxes"]):
                if g["matched"][idx]:
                    continue
                iou = box_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou, best_idx = iou, idx
            
            is_true_positive = best_iou >= iou_thr and best_idx != -1
            if is_true_positive:
                g["matched"][best_idx] = True
                true_positive_cu += 1
            else:
                false_positive_cu += 1
            
            if score >= conf_thr:
                total_true_positive += int(is_true_positive)
                total_false_positive += int(not is_true_positive)
            
            recalls.append(true_positive_cu / num_ground_truth if num_ground_truth > 0 else 0.0)
            precisions.append(true_positive_cu / (true_positive_cu + false_positive_cu))

        ap_per_class[class_name] = round(ap(recalls, precisions), 4)
        total_ground_truth += num_ground_truth
    
    precision = total_true_positive / (total_true_positive + total_false_positive) if (total_true_positive + total_false_positive) > 0 else 0.0
    recall = total_true_positive / total_ground_truth if total_ground_truth > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    map50 = sum(ap_per_class.values()) / len(ap_per_class)

    return {
        "mAP@0.5": round(map50, 4),
        "AP@0.5_per_class": ap_per_class,
        "conf": conf_thr,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": total_true_positive,
        "fp": total_false_positive,
        "fn": total_ground_truth - total_true_positive,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()

    ground_truth = json.loads(Path(args.gt).read_text())
    prediction = json.loads(Path(args.pred).read_text())
    metrics = evaluate_predictions(ground_truth, prediction, iou_thr=args.iou, conf_thr=args.conf)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()