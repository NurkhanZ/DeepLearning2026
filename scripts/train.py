import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from ultralytics import YOLO

LOG_FILE = Path("experiments.csv")
LOG_FIELDS = [
    "run_name", "model", "seed", "imgsz", "epochs", "freeze",
    "val_precision", "val_recall", "val_map50", "val_map50_95", "train_time_sec", "device", "command", "notes"
]

def resolve_data(yaml_path, out):
    config = yaml.safe_load(Path(yaml_path).read_text())
    config["path"] = str((Path(yaml_path).parent / config["path"]).resolve())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(config, sort_keys=False))
    return str(out)

def append(row):
    write = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=LOG_FIELDS)
        if write:
            writer.writeheader()
        writer.writerow(row)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--data", default="configs/dataset.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs",type=int, default=50)
    parser.add_argument("--seed", type=int, default=2005)
    parser.add_argument("--freeze", type=int, default=None)
    parser.add_argument("--strong-aug", action="store_true")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    run_dir = Path("runs") / args.name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    
    data = resolve_data(args.data, Path("runs") / f"{args.name}_data.yaml")

    start = time.time()
    model = YOLO(args.model)

    aug_kwargs = {
        "flipud":0.5,
        "degrees": 15.0,
        "mixup": 0.1
    } if args.strong_aug else{}

    model.train(
        data=data, imgsz = args.imgsz, epochs = args.epochs, seed = args.seed, 
        freeze = args.freeze, project="runs", name = args.name, exist_ok = True, deterministic = True, plots = True,
        **aug_kwargs,
    )

    train_time_sec = round(time.time() - start, 1)
    best_pt = run_dir / "weights" / "best.pt"
    val_result = YOLO(str(best_pt)).val(
        data = data, split = "val", imgsz = args.imgsz, workers = 0, plots = False
    )

    out_dir = Path("results") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    for file_name in ["results.csv", "results.png", "PR_curve.png", "confusion_matrix.png"]:
        source = run_dir / file_name
        if source.exists():
            shutil.copy2(source, out_dir / file_name)
    
    row = {
        "run_name": args.name,
        "model": args.model,
        "seed": args.seed,
        "imgsz": args.imgsz,
        "epochs": args.epochs, 
        "freeze": args.freeze if args.freeze is not None else 0, 
        "val_precision": round(float(val_result.box.mp), 4), 
        "val_recall": round(float(val_result.box.mr), 4), 
        "val_map50": round(float(val_result.box.map50), 4), 
        "val_map50_95": round(float(val_result.box.map), 4), 
        "train_time_sec": train_time_sec, 
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", 
        "command": "python " + " ".join(sys.argv), 
        "notes": args.notes
    }
    append(row)
    print("\nLoggedd to experiments.csv:", row)

if __name__ == "__main__":
    main()