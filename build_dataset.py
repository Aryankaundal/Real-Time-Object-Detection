import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_URL = "https://s3.amazonaws.com/images.cocodataset.org"
ROOT = Path("dataset").resolve()
NAMES = ["person", "mobile_phone", "laptop", "bottle", "cup", "book"]

def process(job):
    split, item = job
    image_path = ROOT / "images" / split / item["file_name"]
    label_path = ROOT / "labels" / split / f"{image_path.stem}.txt"

    W, H = item["width"], item["height"]
    lines = []
    for cls, x, y, w, h in item["boxes"]:
        # keep the box inside the image
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + w, W), min(y + h, H)
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(f"{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                     f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    label_path.write_text("\n".join(lines))

    if image_path.exists():
        return None  # already downloaded
    try:
        url = f"{BASE_URL}/{item['source']}/{item['file_name']}"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        temp = image_path.with_suffix(".part")
        temp.write_bytes(data)
        temp.rename(image_path)
    except Exception as e:
        return f"{item['file_name']}: {e}"

with open("selection.json") as f:
    splits = json.load(f)

for split in splits:
    (ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
    (ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

jobs = [(split, item) for split, items in splits.items() for item in items]
failed = []
with ThreadPoolExecutor(max_workers=16) as pool:
    for n, error in enumerate(pool.map(process, jobs), 1):
        if error:
            failed.append(error)
        if n % 250 == 0 or n == len(jobs):
            print(f"{n}/{len(jobs)} processed, {len(failed)} failed")

yaml = f'path: "{ROOT.as_posix()}"\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n'
yaml += "".join(f"  {i}: {name}\n" for i, name in enumerate(NAMES))
Path("data.yaml").write_text(yaml)

for split in splits:
    print(split, len(list((ROOT / "images" / split).glob("*.jpg"))), "images")
print("Failed:", failed[:5])
