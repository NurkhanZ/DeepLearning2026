import argparse
import shutil
import csv
from collections import defaultdict
from pathlib import Path

# Train, val and test sets are split based on photographing sessions (10 min apart) and short bursts (30 seconds),
# which allows us to separate photos of a single object or background, made from different angles in a short period of time,
# This way we can ensure no data leakage through splits.
# Additionally, we save test_unused split that has leftover photos for negative samples that we can add to test split.
# Split from own, real dataset of images made on Almaty streets, capturing trash.

TRAIN_SESSIONS = set(range(1, 19)) # 1-18 sessions,  161 bursts, 2 img/burst
VAL_SESSIONS = set(range(19, 28))  # 19-27 sessions, 100 bursts, 1 img/burst
TEST_SESSIONS = set(range(28, 39)) # 28-38 sessions, 82 bursts,  1 img/burst

def get_split(session_id):
    if session_id in TRAIN_SESSIONS:
        return "train"
    if session_id in VAL_SESSIONS:
        return "val"
    if session_id in TEST_SESSIONS:
        return "test"
    return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="misc/photo_sessions.csv")
    parser.add_argument("--input", required=True) 
    parser.add_argument("--output", default="splits")
    args = parser.parse_args()

    bursts = defaultdict(list)
    with Path(args.csv).open("r", newline="") as file:
        for row in csv.DictReader(file):
            split = get_split(int(row["session_id"]))
            if split:
                bursts[(split, int(row["burst_id"]))].append(row["filename"])

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    counts = defaultdict(int)


    for(split, burst_id), files in sorted(bursts.items()):
        if split == "train":
            unused = []
            if len(files) == 1:
                picked = [files[0]]
            else:
                picked = [files[0], files[-1]]
        else:
            picked = [files[0]]
            if split == "test":
                unused = files[1:]
            else:
                unused = []
    
        target_dir = output_dir / split
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in picked:
            shutil.copy2(input_dir / name, target_dir / name)
            counts[split] += 1
        
        if unused:
            unused_dir = output_dir / "test_unused"
            unused_dir.mkdir(parents=True, exist_ok=True)
            for name in unused:
                shutil.copy2(input_dir / name, unused_dir / name)
                counts["test_unused"] += 1

    for folder, n in sorted(counts.items()):
        print(f"{folder:<11}: {n} images")

if __name__ == "__main__":
    main()