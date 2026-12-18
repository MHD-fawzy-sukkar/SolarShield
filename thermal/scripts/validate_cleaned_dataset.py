#Every metadata record has an image path and label.
#Every referenced image actually exists.
#All labels belong to the 12 expected classes.
#No image path is repeated.
#No two remaining files have identical image content.
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "data" / "raw" / "InfraredSolarModules"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

METADATA_FILE = PROCESSED_DIR / "cleaned_metadata.json"

VALID_CLASSES = {
    "Cell", "Cell-Multi", "Cracking", "Hot-Spot",
    "Hot-Spot-Multi", "Shadowing", "Diode",
    "Diode-Multi", "Vegetation", "Soiling",
    "Offline-Module", "No-Anomaly"
}


def validate_dataset():
    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    missing_paths = []
    missing_labels = []
    invalid_labels = []
    missing_files = []
    path_groups = defaultdict(list)
    hash_groups = defaultdict(list)
    class_counts = Counter()

    for image_id, record in metadata.items():
        image_path = record.get("image_filepath")
        anomaly_class = record.get("anomaly_class")

        if not image_path:
            missing_paths.append(image_id)
            continue

        if not anomaly_class:
            missing_labels.append(image_id)
        elif anomaly_class not in VALID_CLASSES:
            invalid_labels.append((image_id, anomaly_class))
        else:
            class_counts[anomaly_class] += 1

        full_path = DATASET_DIR / image_path

        if not full_path.is_file():
            missing_files.append((image_id, image_path))
            continue

        path_groups[str(full_path)].append(image_id)

        image_hash = hashlib.sha256(full_path.read_bytes()).hexdigest()
        hash_groups[image_hash].append(image_id)

    repeated_paths = {
        path: ids for path, ids in path_groups.items()
        if len(ids) > 1
    }

    duplicate_groups = {
        image_hash: ids for image_hash, ids in hash_groups.items()
        if len(ids) > 1
    }

    print("Total records:", len(metadata))
    print("Missing image paths:", len(missing_paths))
    print("Missing labels:", len(missing_labels))
    print("Invalid labels:", len(invalid_labels))
    print("Missing image files:", len(missing_files))
    print("Repeated metadata paths:", len(repeated_paths))
    print("Remaining exact duplicate groups:", len(duplicate_groups))

    print("\nClass distribution:")
    for class_name, count in class_counts.most_common():
        print(f"{class_name}: {count}")

    if duplicate_groups:
        print("\nRemaining duplicate examples:")
        for ids in list(duplicate_groups.values())[:5]:
            print(ids)


if __name__ == "__main__":
    validate_dataset()
