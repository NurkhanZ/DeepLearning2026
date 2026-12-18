import json, argparse
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from compute_map import CLASSES, box_iou

RED = (220, 0, 0)
ORANGE = (0, 100, 255)
BLUE = (230, 140, 0)


COLORS = {0: RED, 1: ORANGE, 2: BLUE}

def draw_boxes(img_rgb, boxes, is_pred=False):
    canvas = img_rgb.copy()
    for b in boxes:
        x1, y1, x2, y2 = map(int, b["bbox"])
        c = COLORS[b["class_id"]]
        label = f"{CLASSES[b['class_id']]} {b['score']:.2f}" if is_pred else CLASSES[b["class_id"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), c, 3)
        cv2.putText(canvas, label, (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    return canvas


def inspect_image(gt_boxes, pred_boxes, iou_thr=0.50):
    matched = set()
    wrong_cls, fp = 0, 0
    for p in pred_boxes:
        best_iou, best_idx = 0.0, -1
        for i, g in enumerate(gt_boxes):
            if i in matched:
                continue
            iou = box_iou(p["bbox"], g["bbox"])
            if iou > best_iou:
                best_iou, best_idx = iou, i
        if best_iou >= iou_thr and best_idx != -1:
            matched.add(best_idx)
            if gt_boxes[best_idx]["class_id"] != p["class_id"]:
                wrong_cls += 1
        else:
            fp += 1
    missed = len(gt_boxes) - len(matched)
    return missed, fp, wrong_cls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", default="results/test_eval/ground_truth.json")
    parser.add_argument("--pred", default="results/test_eval/preds_imgsz960_s3052.json")
    parser.add_argument("--conf", type=float, default=0.5)
    args = parser.parse_args()

    gt = json.loads(Path(args.gt).read_text())
    preds_all= json.loads(Path(args.pred).read_text())
    conf = args.conf

    out_dir = Path("results/error_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    neg_total, neg_with_fp, neg_fp_boxes = 0, 0, 0

    for img_name, gt_boxes in gt.items():
        pred_boxes = [p for p in preds_all.get(img_name, []) if p["score"] >= conf]
        missed, fp, wrong_cls = inspect_image(gt_boxes, pred_boxes)
        is_neg = len(gt_boxes) == 0
        if is_neg:
            neg_total += 1
            if fp > 0:
                neg_with_fp += 1
                neg_fp_boxes += fp
        if missed + fp + wrong_cls > 0:
            records.append({
                "image": img_name, "is_neg": is_neg,
                "gt": gt_boxes, "pred": pred_boxes,
                "missed": missed, "fp": fp, "wrong_cls": wrong_cls,
            })

    print(f"Negative test images: {neg_total} | With >=1 false box: {neg_with_fp} | Total FP boxes on negatives: {neg_fp_boxes}")

    picks = []
    for key in [
        lambda r: r["wrong_cls"] > 0,
        lambda r: r["is_neg"] and r["fp"] > 0,
        lambda r: (not r["is_neg"]) and r["missed"] > 0,
    ]:
        cand = [r for r in records if key(r) and r not in picks]
        cand.sort(key=lambda r: -(r["wrong_cls"] + r["missed"] + r["fp"]))
        picks.extend(cand[:4])

    summary = []
    for idx, r in enumerate(picks[:12], start=1):
        img = cv2.cvtColor(cv2.imread(str(Path("data/test/images") / r["image"])), cv2.COLOR_BGR2RGB)
        fig, axes = plt.subplots(1, 2, figsize=(13, 6))
        axes[0].imshow(draw_boxes(img, r["gt"], is_pred=False))
        axes[0].set_title(f"GT: {r['image']} ({len(r['gt'])} objs)")
        axes[0].axis("off")
        axes[1].imshow(draw_boxes(img, r["pred"], is_pred=True))
        axes[1].set_title(f"Pred (missed={r['missed']}, fp={r['fp']}, wrong_cls={r['wrong_cls']})")
        axes[1].axis("off")
        plt.tight_layout()
        plt.savefig(out_dir / f"error_{idx:02d}.png", dpi=130)
        plt.close(fig)
        summary.append({k: r[k] for k in ["image", "is_neg", "missed", "fp", "wrong_cls"]})

    with open(out_dir / "errors_summary.json", "w") as file:
        json.dump(summary, file, indent=2)
    print(f"Saved {len(summary)} error visuals to {out_dir}")


if __name__ == "__main__":
    main()