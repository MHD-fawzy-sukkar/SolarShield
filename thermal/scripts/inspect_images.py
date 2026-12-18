#Image readability	Detect corrupted or invalid image files.
#Image dimensions	Ensure images have consistent dimensions.
#Image format	Confirm that the files are actually valid JPEG images.

import json 
from pathlib import Path
from PIL import Image
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "InfraredSolarModules"
)

METADATA_FILE = DATASET_DIR / "module_metadata.json"

def inspect_images():
    with open(METADATA_FILE, "r" , encoding="utf-8") as file:
        metadata = json.load(file)

    dimension_count = Counter()
    format_counts = Counter()

    corrupted_images = []
    inspected_images = 0

    for image_id, record in metadata.items():
         image_path = DATASET_DIR / record["image_filepath"]

         try:
             with Image.open(image_path) as img:
                 dimensions = img.size
                 image_format = img.format

                 img.verify()  # Verify that the image is not corrupted
                 dimension_count[dimensions] += 1
                 format_counts[image_format] += 1
                 inspected_images += 1
         except Exception as error:
             corrupted_images.append((image_id, str(error)))

    print("total inspected:", inspected_images)
    print("image dimentions")
    for dimentions, count in dimension_count.most_common():
        print(f"{dimentions}:{count}")

    print("image formats")
    for image_format, count in format_counts.most_common():
        print(f"{image_format}:{count}")

    print("corrupted images:", len(corrupted_images))   

    if corrupted_images:
        print("\nCORRUPTED IMAGE DETAILS:")
        for image in corrupted_images[:10]:
            print(image)


if __name__ == "__main__":
    inspect_images()

