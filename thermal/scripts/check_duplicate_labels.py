import json
import csv
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_DIR / "data" / "raw" / "InfraredSolarModules"
METADATA_FILE = DATASET_DIR / "module_metadata.json"

DUPLICATE_FILE = PROJECT_DIR / "data" / "processed" / "duplicate_report.csv"
OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "duplicate_label_audit.csv"


def check_duplicate_labels():
    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    results = []

    with open(DUPLICATE_FILE, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            image_paths = row["image_paths"].split(";")

            image_ids = [
                Path(path.strip()).stem
                for path in image_paths
            ]

            labels = {
                image_id: metadata.get(image_id, {}).get("anomaly_class")
                for image_id in image_ids
            }

            unique_labels = set(labels.values())

            if None in unique_labels:
                status = "MISSING_LABEL"
            elif len(unique_labels) == 1:
                status = "SAME_LABEL"
            else:
                status = "LABEL_CONFLICT"

            results.append({
                "image_ids": "; ".join(image_ids),
                "labels": "; ".join(
                    f"{image_id}: {label}"
                    for image_id, label in labels.items()
                ),
                "status": status
            })

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
        fieldnames = ["image_ids", "labels", "status"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(results)

    print("Duplicate groups checked:", len(results))
    print("Same labels:", sum(r["status"] == "SAME_LABEL" for r in results))
    print("Label conflicts:", sum(r["status"] == "LABEL_CONFLICT" for r in results))
    print("Missing labels:", sum(r["status"] == "MISSING_LABEL" for r in results))
    print("Report saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    check_duplicate_labels()