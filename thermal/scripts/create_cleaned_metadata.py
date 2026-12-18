import json
import csv
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_DIR / "data" / "raw" / "InfraredSolarModules"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

METADATA_FILE = DATASET_DIR / "module_metadata.json"
CONFLICT_FILE = PROCESSED_DIR / "conflict_exclusion_list.csv"
DUPLICATE_FILE = PROCESSED_DIR / "duplicate_exclusion_list.csv"

OUTPUT_FILE = PROCESSED_DIR / "cleaned_metadata.json"


def load_excluded_ids(file_path):
    excluded_ids = set()

    with open(file_path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            excluded_ids.add(row["image_id"].strip())

    return excluded_ids


def create_cleaned_metadata():
    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    conflict_ids = load_excluded_ids(CONFLICT_FILE)
    duplicate_ids = load_excluded_ids(DUPLICATE_FILE)

    excluded_ids = conflict_ids | duplicate_ids

    cleaned_metadata = {
        image_id: record
        for image_id, record in metadata.items()
        if image_id not in excluded_ids
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(cleaned_metadata, file, indent=4)

    print("Original metadata records:", len(metadata))
    print("Conflicting images excluded:", len(conflict_ids))
    print("Redundant copies excluded:", len(duplicate_ids))
    print("Total excluded:", len(excluded_ids))
    print("Cleaned metadata records:", len(cleaned_metadata))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    create_cleaned_metadata()