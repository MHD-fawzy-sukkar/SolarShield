#Count metadata records.
#Count images per anomaly class.
#Check for missing metadata fields.
#Check whether referenced image files exist.

import json 
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = (PROJECT_DIR / "data" / "raw" / "InfraredSolarModules")

METADATA_FILE = DATASET_DIR / "module_metadata.json"
IMAGES_DIR = DATASET_DIR / "images"

def inspect_dataset():
    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    class_counts = Counter()
    missing_images = []
    missing_fields = []

    for image_id, record in metadata.items():
        image_path = record.get("image_filepath")
        anomaly_class = record.get("anomaly_class")

        if not image_path or not anomaly_class:
            missing_fields.append(image_id)
            continue

        class_counts[anomaly_class] += 1

        if not (DATASET_DIR / image_path).is_file():
            missing_images.append(image_id)

    print("total metadata records:", len(metadata))

    print("class distribution:")
    for class_name, count in class_counts.most_common():
        print(f"{class_name}:{count}")  

    print("missing image files:" , len(missing_images))
    print("missing metadata fields", len(missing_fields))
    print("total classes", len(class_counts))


if __name__ == "__main__":
    inspect_dataset()

