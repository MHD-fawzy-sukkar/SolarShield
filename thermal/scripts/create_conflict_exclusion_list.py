import csv
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_DIR / "data" / "processed" / "duplicate_label_audit.csv"
OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "conflict_exclusion_list.csv"


def create_exclusion_list():
    exclusions = []

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["status"] != "LABEL_CONFLICT":
                continue

            image_ids = row["image_ids"].split(";")
            labels = row["labels"].split(";")

            for image_id, label in zip(image_ids, labels):
                image_id = image_id.strip()
                label = label.strip()

                exclusions.append({
                    "image_id": image_id,
                    "label": label.split(": ", 1)[1],
                    "reason": "Identical image has conflicting labels",
                    "action": "Exclude from supervised dataset"
                })

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
        fieldnames = ["image_id", "label", "reason", "action"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(exclusions)

    print("Images excluded:", len(exclusions))
    print("Output saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    create_exclusion_list()