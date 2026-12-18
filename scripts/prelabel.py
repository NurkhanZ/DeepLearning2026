import argparse
import json
from pathlib import Path
import torch
from PIL import Image
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL_ID = "IDEA-Research/grounding-dino-base"
PROMPT = "cigarette butt. plastic bottle. plastic cup. snack bag. plastic wrapper. paper. cardboard. tissue. cigarette pack. metal can. dry leaf. twig."
def map_label(text):
    t = text.lower()
    if "can" in t or "metal" in t or "leaf" in t or "twig" in t:
        return None
    if "cigarette pack" in t or "paper" in t or "cardboard" in t or "tissue" in t:
        return "paper"
    if "cigarette" in t:
        return "cigarette_butt"
    if "plastic" in t or "snack" in t or "wrapper" in t or "bottle" in t or "cup" in t:
        return "plastic"
    return None

def run_dino(crop, processor, model, device, box_thr, text_thr):
    cw, ch = crop.size
    inputs = processor(images=crop, text=PROMPT, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    det = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids,
        box_threshold=box_thr, text_threshold=text_thr,
        target_sizes=[(ch, cw)],
    )[0]
    return det["boxes"], det["scores"], det["labels"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--box-thr", type=float, default=0.30)
    parser.add_argument("--text-thr", type=float, default=0.25)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(device)

    tasks = []
    for img_path in sorted(Path(args.input).glob("*.jpg")):
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        mx, my = w // 2, h // 2
        ox, oy = int(w * 0.1), int(h * 0.1)
        windows = [
            (0, 0, w, h),                   # full image
            (0, 0, mx + ox, my + oy),       # top-left
            (mx - ox, 0, w, my + oy),       # top-right
            (0, my - oy, mx + ox, h),       # bottom-left
            (mx - ox, my - oy, w, h),       # bottom-right
        ]

        all_boxes, all_scores, all_labels = [], [], []
        for x0, y0, x1, y1 in windows:
            crop = image.crop((x0, y0, x1, y1))
            b, s, l = run_dino(crop, processor, model, device, args.box_thr, args.text_thr)
            if len(b):
                offset = torch.tensor([x0, y0, x0, y0], device=b.device)
                all_boxes.append(b + offset)
                all_scores.append(s)
                all_labels.extend(l)

        if all_boxes:
            boxes = torch.cat(all_boxes)
            scores = torch.cat(all_scores)
            keep = nms(boxes, scores, iou_threshold=0.45)
        else:
            boxes, scores, keep = [], [], []

        results = []
        for i in keep:
            cls_name = map_label(all_labels[i])
            if cls_name is None:
                continue
            x1, y1, x2, y2 = boxes[i].tolist()
            results.append({
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "original_width": w,
                "original_height": h,
                "score": round(float(scores[i]), 4),
                "value": {
                    "x": x1 / w * 100,
                    "y": y1 / h * 100,
                    "width": (x2 - x1) / w * 100,
                    "height": (y2 - y1) / h * 100,
                    "rectanglelabels": [cls_name],
                },
            })

        tasks.append({
            "data": {"image": f"/data/local-files/?d={img_path.as_posix()}"},
            "predictions": [{"model_version": "grounding-dino-base", "result": results}],
        })

    Path(args.out).write_text(json.dumps(tasks, indent=2))
    print(f"Saved {len(tasks)} pre-labeled tasks to {args.out}")

if __name__ == "__main__":
    main()