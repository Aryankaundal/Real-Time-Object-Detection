import json
import random
from collections import defaultdict

# Order here defines YOLO IDs 0-5
NAMES = ["person", "cell phone", "laptop", "bottle", "cup", "book"]
TARGET = 1000
random.seed(42)

def load(split):
    with open(f"annotations/instances_{split}.json", encoding="utf-8") as f:
        data = json.load(f)
    name_to_id = {c["name"]: c["id"] for c in data["categories"]}
    coco_to_yolo = {name_to_id[n]: i for i, n in enumerate(NAMES)}

    boxes, crowd = defaultdict(list), set()
    for a in data["annotations"]:
        if a["category_id"] not in coco_to_yolo:
            continue
        if a["iscrowd"]:
            crowd.add(a["image_id"])  # group of objects without individual boxes
        else:
            boxes[a["image_id"]].append([coco_to_yolo[a["category_id"]], *a["bbox"]])

    return [
        {"file_name": im["file_name"], "source": split,
         "width": im["width"], "height": im["height"], "boxes": boxes[im["id"]]}
        for im in data["images"]
        if im["id"] in boxes and im["id"] not in crowd
    ]

def classes(item):
    return {b[0] for b in item["boxes"]}

# Training set: fill the rarest classes first
pool = load("train2017")
random.shuffle(pool)
rarity = sorted(range(6), key=lambda c: sum(c in classes(i) for i in pool))

train, used, counts = [], set(), [0] * 6
for c in rarity:
    for item in pool:
        if counts[c] >= TARGET:
            break
        if c in classes(item) and item["file_name"] not in used:
            train.append(item)
            used.add(item["file_name"])
            for k in classes(item):
                counts[k] += 1

# Validation and test: two halves with no shared images
rest = load("val2017")
random.shuffle(rest)
half = len(rest) // 2
splits = {"train": train, "val": rest[:half], "test": rest[half:]}

with open("selection.json", "w") as f:
    json.dump(splits, f)

for split, items in splits.items():
    print(f"\n{split}: {len(items)} images")
    for c, name in enumerate(NAMES):
        n_images = sum(c in classes(i) for i in items)
        n_boxes = sum(b[0] == c for i in items for b in i["boxes"])
        print(f"{name:12} images={n_images:5} boxes={n_boxes:6}")