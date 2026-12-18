import csv
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_DIR / "data" / "processed" / "duplicate_label_audit.csv"
OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "duplicate_exclusion_list.csv"


def create_duplicate_exclusion_list():
    exclusions = []

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["status"] != "SAME_LABEL":
                continue

            image_ids = [
                int(image_id.strip())
                for image_id in row["image_ids"].split(";")
            ]

            keep_id = min(image_ids)
            exclude_id = max(image_ids)

            exclusions.append({
                "image_id": exclude_id,
                "kept_image_id": keep_id,
                "label": row["labels"].split(": ", 1)[1].split(";")[0].strip(),
                "reason": "Exact duplicate with matching label"
            })

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
        fieldnames = ["image_id", "kept_image_id", "label", "reason"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(exclusions)

    print("Redundant images identified:", len(exclusions))
    print("Output saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    create_duplicate_exclusion_list()