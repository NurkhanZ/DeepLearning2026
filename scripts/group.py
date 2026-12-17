import argparse
import csv
import re
from datetime import datetime
from pathlib import Path

PATTERN = re.compile(r"IMG_(\d{8})_(\d{6})")
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def parse_timestamp(filename):
    match = PATTERN.search(filename)
    if not match:
        return None
    return datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H%M%S")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Folder containing raw photos")
    parser.add_argument("--session-gap-min", type=float, default=10.0)
    parser.add_argument("--burst-gap-sec", type=float, default=30.0)
    parser.add_argument("--out", default="misc/photo_sessions.csv")
    args = parser.parse_args()

    folder = Path(args.input)
    records = []
    unmatched = []

    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        ts = parse_timestamp(path.name)
        if ts is None:
            unmatched.append(path.name)
        else:
            records.append((ts, path.name))

    records.sort(key=lambda x: (x[0], x[1]))

    rows = []
    session_id = 0
    burst_id = 0
    prev_ts = None

    for ts, name in records:
        if prev_ts is None:
            session_id = 1
            burst_id = 1
        else:
            diff_sec = (ts - prev_ts).total_seconds()
            if diff_sec >= args.session_gap_min * 60:
                session_id += 1
                burst_id += 1
            elif diff_sec > args.burst_gap_sec:
                burst_id += 1
        rows.append((name, ts, session_id, burst_id))
        prev_ts = ts

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "timestamp", "session_id", "burst_id"])
        for name, ts, sid, bid in rows:
            writer.writerow([name, ts.isoformat(sep=" "), sid, bid])

    sessions = {}
    for name, ts, sid, bid in rows:
        if sid not in sessions:
            sessions[sid] = {"start": ts, "end": ts, "count": 0, "bursts": set()}
        sessions[sid]["end"] = ts
        sessions[sid]["count"] += 1
        sessions[sid]["bursts"].add(bid)

    print(f"Total matched images: {len(rows)} | Unmatched: {len(unmatched)}")
    print(f"Total sessions (>={args.session_gap_min:.0f}m gap): {len(sessions)}")
    print(f"Total bursts (<={args.burst_gap_sec:.0f}s apart): {burst_id}\n")
    print(f"{'Session':>7} | {'Date':<10} | {'Time Range':<17} | {'Photos':>6} | {'Bursts':>6}")
    print("-" * 58)
    for sid, info in sessions.items():
        date_str = info["start"].strftime("%Y-%m-%d")
        time_str = f"{info['start'].strftime('%H:%M:%S')}-{info['end'].strftime('%H:%M:%S')}"
        print(f"{sid:>7} | {date_str:<10} | {time_str:<17} | {info['count']:>6} | {len(info['bursts']):>6}")

    print(f"\nSaved full mapping to: {out_path}")


if __name__ == "__main__":
    main()

