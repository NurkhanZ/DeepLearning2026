import argparse
from pathlib import Path
from PIL import Image, ImageOps

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--max-size", type=int, default=1280)
    args = parser.parse_args()

    input_dir = Path(args.input)
    for split in ["train", "val", "test"]:
        folder = input_dir / split
        if not folder.exists():
            continue
        count = 0
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() != ".jpg":
                continue
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                image.thumbnail((args.max_size, args.max_size))
                image.save(path, quality=90)
                count += 1
        print(f"{split:<6}:resized {count} images")

if __name__ == "__main__":
    main()