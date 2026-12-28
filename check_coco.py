import json

NAMES = ["person", "cell phone", "laptop", "bottle", "cup", "book"]

for split in ["train2017", "val2017"]:
    with open(f"annotations/instances_{split}.json", encoding="utf-8") as f:
        data = json.load(f)

    ids = {c["name"]: c["id"] for c in data["categories"]}
    print(f"\n{split}: {len(data['images'])} images")

    for name in NAMES:
        boxes = [a for a in data["annotations"] if a["category_id"] == ids[name]]
        images = {a["image_id"] for a in boxes}
        print(f"{name:12} id={ids[name]:3} images={len(images):6} boxes={len(boxes):7}")