#Read all 20,000 image files.
#Calculate a SHA-256 hash for each image.
#Compare hashes to identify exact duplicates.
#Report the number of unique images and duplicate groups.
#Save a report so we can inspect the results.

import hashlib
import csv
from pathlib import Path
from collections import defaultdict

PROJECT_DIR = Path(__file__).resolve().parents[1]

IMAGE_DIR = PROJECT_DIR / "data" / "raw" / "InfraredSolarModules" / "images"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
REPORT_FILE = OUTPUT_DIR / "duplicate_report.csv"

#"When a new key appears, automatically create an empty list for it."
hash_groups = defaultdict(list)

for image_path in IMAGE_DIR.rglob("*"):
    if image_path.is_file():
        image_hash = hashlib.sha256()

        with open(image_path,"rb") as image_file:
            for chunk in iter(lambda: image_file.read(8192),b""):
                image_hash.update(chunk)

        hash_groups[image_hash.hexdigest()].append(str(image_path))

total_images = sum(len(paths) for paths in hash_groups.values())

duplicate_group = {
    image_hash: paths
    for image_hash, paths in hash_groups.items()
    if len(paths)>1
}

duplicate_files = sum(
    len(paths) - 1
    for paths in duplicate_group.values()
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(REPORT_FILE, "w", newline="", encoding="utf-8") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["sha256", "duplicate_count", "image_paths"])

    for image_hash, paths in duplicate_group.items():
        writer.writerow([
            image_hash,
            len(paths),
            "; ".join(paths)
        ])
        
    print(f"Total images processed: {total_images}")
    print(f"unique images: {len(hash_groups)}")
    print(f"duplicate groups: {len(duplicate_group)}")
    print(f"duplicate files found: {duplicate_files}")
    print(f"Duplicate report saved to: {REPORT_FILE}")
