"""Flag visually similar cells for review without changing the prepared splits."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from prepare_elpv import DATASET_ROOT, OUTPUT_DIR


def audit_similarity(root=DATASET_ROOT, splits_dir=OUTPUT_DIR):
    root, splits_dir = Path(root), Path(splits_dir)
    rows = pd.concat([
        pd.read_csv(splits_dir / f"{name}.csv").assign(split=name)
        for name in ("train", "val", "test")
    ]).sort_values("image_path")
    samples = list(rows.itertuples(index=False))
    thumbnails, hashes = [], []
    for row in samples:
        with Image.open(root / row.image_path) as image:
            thumbnails.append(np.asarray(image.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32))
            small = np.asarray(image.resize((9, 8), Image.Resampling.BILINEAR))
            hashes.append(np.packbits(small[:, 1:] > small[:, :-1]))
    thumbnails, hashes = np.stack(thumbnails), np.stack(hashes)
    bit_counts = np.array([byte.bit_count() for byte in range(256)])
    candidates = []
    for index, first in enumerate(samples[:-1]):
        distance = bit_counts[hashes[index] ^ hashes[index + 1:]].sum(axis=1)
        nearby = np.flatnonzero(distance <= 4)
        if not nearby.size:
            continue
        indices = nearby + index + 1
        differences = thumbnails[index] - thumbnails[indices]
        rmse = np.sqrt(np.mean(differences ** 2, axis=(1, 2)))
        for offset in np.flatnonzero(rmse <= 4):
            second = samples[indices[offset]]
            candidates.append((
                float(rmse[offset]), int(distance[nearby[offset]]), first.image_path, second.image_path,
                first.split, second.split, first.label, second.label,
            ))

    output = splits_dir / "near_duplicate_candidates.csv"
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rmse_32px", "dhash_distance", "path_a", "path_b", "split_a", "split_b", "label_a", "label_b"])
        writer.writerows(sorted(candidates))
    print(f"Flagged {len(candidates)} candidate pairs")
    for first, second in combinations(("train", "val", "test"), 2):
        count = sum({pair[4], pair[5]} == {first, second} for pair in candidates)
        print(f"{first} / {second}: {count}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--splits-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    audit_similarity(args.dataset_root, args.splits_dir)
