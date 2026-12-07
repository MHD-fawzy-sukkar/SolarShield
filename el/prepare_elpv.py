"""Validate ELPV images and generate reproducible training splits."""

import argparse
from collections import Counter, defaultdict
from csv import DictReader
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

if __package__:
    from .module_split import split_by_module
else:
    from module_split import split_by_module

HERE = Path(__file__).resolve().parent
DATASET_ROOT = HERE.parent / "elpv-dataset" / "src" / "elpv_dataset" / "data"
OUTPUT_DIR = HERE.parent.parent / "SolarShield_EL_Prepared"
MODULE_OUTPUT_DIR = OUTPUT_DIR.with_name("SolarShield_EL_Module_Prepared")
DEFAULT_REVIEW = HERE / "similarity_groups.csv"
PROBABILITIES = (0, 1 / 3, 2 / 3, 1)
LABEL_MAP = {
    0: "0 (No Defect)",
    1: "1/3 (Low Defect Probability)",
    2: "2/3 (High Defect Probability)",
    3: "1 (Confirmed Defect)",
}
COLUMNS = ["image_path", "probability", "cell_type", "label"]


def pixel_hash(image_path):
    with Image.open(image_path) as image:
        image.verify()
    with Image.open(image_path) as image:
        if (image.format, image.mode, image.size) != ("PNG", "L", (300, 300)):
            raise ValueError(f"unexpected image format: {image.format}, {image.mode}, {image.size}")
        image.load()
        minimum, maximum = image.getextrema()
        if minimum == maximum:
            raise ValueError("constant image")
        # All allowed images have the same mode and dimensions.
        return sha256(image.tobytes()).hexdigest()


def read_samples(root):
    labels_bytes = (root / "labels.csv").read_bytes()
    groups = defaultdict(list)
    excluded = []
    row_count = 0

    for line_number, line in enumerate(labels_bytes.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row_count += 1
        path = ""
        try:
            path, probability, cell_type = line.split()
            image_path = (root / path).resolve()
            if Path(path).is_absolute() or not image_path.is_relative_to(root):
                raise ValueError("expected a relative image path inside the dataset root")
            probability = float(probability)
            if not isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("defect probability must be finite and between 0 and 1")
            label = min(LABEL_MAP, key=lambda index: abs(PROBABILITIES[index] - probability))
            if abs(PROBABILITIES[label] - probability) > 1e-5:
                raise ValueError("unexpected defect probability")
            if cell_type not in {"mono", "poly"}:
                raise ValueError("unexpected cell type")
            digest = pixel_hash(image_path)
            groups[digest].append((line_number, path, probability, cell_type, label))
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
            excluded.append((line_number, path, str(error)))

    samples = []
    content_hash = sha256()
    duplicate_count = 0
    for digest, rows in groups.items():
        if len({(row[3], row[4]) for row in rows}) > 1:
            excluded.extend((row[0], row[1], "identical pixels with conflicting labels or cell types") for row in rows)
            continue
        _, *sample = rows[0]
        samples.append(sample)
        content_hash.update(digest.encode("ascii"))
        duplicate_count += len(rows) - 1
        excluded.extend((row[0], row[1], f"exact duplicate of {sample[0]}") for row in rows[1:])

    return pd.DataFrame(samples, columns=COLUMNS), sorted(excluded), {
        "input_rows": row_count,
        "source_labels_sha256": sha256(labels_bytes).hexdigest(),
        "clean_pixels_sha256": content_hash.hexdigest(),
        "exact_duplicates_removed": duplicate_count,
    }


def apply_similarity_review(splits, review_path):
    source = review_path.read_bytes()
    rows = DictReader(StringIO(source.decode("utf-8-sig")))
    required = {"path_a", "path_b", "label_a", "label_b", "group_for_split"}
    if not required.issubset(rows.fieldnames or ()):
        raise ValueError("Similarity review is missing the pair paths, labels or group_for_split column")

    assignment = {}
    labels = {}
    for name, split in splits.items():
        for row in split.itertuples(index=False):
            assignment[row.image_path] = name
            labels[row.image_path] = str(row.label)

    neighbors = defaultdict(set)
    seen = set()
    grouped_pairs = 0
    for row in rows:
        first, second = row["path_a"], row["path_b"]
        pair = frozenset((first, second))
        if first == second or pair in seen:
            raise ValueError(f"Invalid or repeated pair on similarity review line {rows.line_num}")
        seen.add(pair)
        if first not in labels or second not in labels:
            raise ValueError(f"Unknown image path on similarity review line {rows.line_num}")
        if labels[first] != row["label_a"] or labels[second] != row["label_b"]:
            raise ValueError(f"Image path or label does not match the dataset on review line {rows.line_num}")
        group = row["group_for_split"]
        if group not in {"yes", "no"}:
            raise ValueError(f"Expected yes or no on similarity review line {rows.line_num}")
        if group == "yes":
            neighbors[first].add(second)
            neighbors[second].add(first)
            grouped_pairs += 1

    if not seen:
        raise ValueError("Similarity review does not contain any pairs")

    original = assignment.copy()
    visited = set()
    components = 0
    for path in sorted(neighbors):
        if path in visited:
            continue
        component = {path}
        pending = [path]
        while pending:
            for neighbor in neighbors[pending.pop()] - component:
                component.add(neighbor)
                pending.append(neighbor)
        visited.update(component)
        counts = Counter(original[item] for item in component)
        # Minimize moved cells and favor the held-out split on a tie.
        destination = max(("test", "val", "train"), key=counts.__getitem__)
        for item in component:
            assignment[item] = destination
        components += 1

    all_rows = pd.concat(splits.values(), ignore_index=True)
    destinations = all_rows["image_path"].map(assignment)
    return {name: all_rows[destinations == name] for name in splits}, {
        "file": review_path.name,
        "sha256": sha256(source).hexdigest(),
        "pairs_reviewed": len(seen),
        "pairs_grouped": grouped_pairs,
        "components": components,
        "images_moved": sum(original[item] != name for item, name in assignment.items()),
    }


def prepare_dataset(root=DATASET_ROOT, output=None, seed=42, *, similarity_review=None,
                    module_map=None, require_module_split=False):
    root = Path(root).resolve()
    if module_map is None and similarity_review is None and (root / "module_ids.csv").is_file():
        module_map = root / "module_ids.csv"
    if require_module_split and module_map is None:
        raise ValueError("Module split requires a verified image_path,module_id CSV. Pass --module-map.")
    if module_map is not None and similarity_review is not None:
        raise ValueError("Select one grouping source: module map or similarity review")
    if output is None:
        output = MODULE_OUTPUT_DIR if module_map is not None else OUTPUT_DIR
    output = Path(output).resolve()
    samples, excluded, source = read_samples(root)

    def strata(rows):
        return rows["label"].astype(str) + "_" + rows["cell_type"]

    if module_map is not None:
        splits, module_metadata = split_by_module(samples, {row[1] for row in excluded}, Path(module_map), seed)
        split_details = {"split_strategy": "module_grouped", "module_map": module_metadata}
    else:
        train, remainder = train_test_split(samples, test_size=0.30, random_state=seed, stratify=strata(samples))
        val, test = train_test_split(remainder, test_size=0.50, random_state=seed, stratify=strata(remainder))
        review_path = DEFAULT_REVIEW if similarity_review is None else Path(similarity_review)
        splits, review_metadata = apply_similarity_review({"train": train, "val": val, "test": test}, review_path)
        split_details = {
            "split_strategy": "cell_level_stratified_then_grouped_by_similarity_review",
            "similarity_review": review_metadata,
        }

    expected_strata = set(strata(samples))
    for name, split in splits.items():
        if set(split["label"]) != set(LABEL_MAP):
            raise ValueError(f"{name} must contain every class")
        if module_map is None and set(strata(split)) != expected_strata:
            raise ValueError(f"{name} must contain every observed class/cell-type combination")

    train = splits["train"]
    train_counts = train["label"].value_counts().reindex(LABEL_MAP)
    metadata = {
        **source,
        "total_clean_images": len(samples),
        "excluded_rows": len(excluded),
        **split_details,
        "module_ids_available": module_map is not None,
        "seed": seed,
        "split_sizes": {name: len(split) for name, split in splits.items()},
        "split_class_counts": {
            name: dict(sorted(Counter(split["label"]).items())) for name, split in splits.items()
        },
        "split_class_and_cell_type_counts": {
            name: dict(sorted(Counter(strata(split)).items())) for name, split in splits.items()
        },
        "train_class_counts": {int(label): int(count) for label, count in train_counts.items()},
        "recommended_class_weights": [
            round(len(train) / (len(LABEL_MAP) * count), 4) for count in train_counts
        ],
        "class_balance": {
            "training_default": "class_weighted_cross_entropy",
            "alternative": "train_weighted_sampler_with_unweighted_cross_entropy",
            "evaluation": "original_class_distribution",
        },
    }

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging_dir:
        staging = Path(staging_dir)
        for name, split in splits.items():
            split.to_csv(staging / f"{name}.csv", index=False)
        pd.DataFrame(excluded, columns=["line", "image_path", "reason"]).to_csv(
            staging / "excluded.csv", index=False,
        )
        (staging / "label_map.json").write_text(json.dumps(LABEL_MAP, indent=2) + "\n", encoding="utf-8")
        copyfile(HERE / "elpv_dataset.py", staging / "dataset.py")
        copyfile(HERE / "README.md", staging / "dataset_note.md")
        metadata["split_sha256"] = {
            name: sha256((staging / f"{name}.csv").read_bytes()).hexdigest() for name in splits
        }
        (staging / "dataset_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
        )
        manifest = staging / "dataset_metadata.json"
        for artifact in sorted(staging.iterdir()):
            if artifact != manifest:
                artifact.replace(output / artifact.name)
        manifest.replace(output / manifest.name)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT, help="Directory containing labels.csv")
    parser.add_argument("--output", type=Path, help="Override the output folder for the selected split strategy")
    grouping = parser.add_mutually_exclusive_group()
    grouping.add_argument("--similarity-review", type=Path, help="Use this pair review for a cell-level split")
    grouping.add_argument("--module-map", type=Path, help="Verified image_path,module_id mapping")
    parser.add_argument("--require-module-split", action="store_true", help="Fail if no module map is available")
    args = parser.parse_args()
    try:
        metadata = prepare_dataset(
            args.dataset_root, args.output, similarity_review=args.similarity_review,
            module_map=args.module_map, require_module_split=args.require_module_split,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(metadata, indent=2))
