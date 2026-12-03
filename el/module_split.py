"""Split ELPV cells using a supplied cell-to-module map."""

from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd


def split_by_module(samples, excluded_paths, map_path, seed):
    source = map_path.read_bytes()
    mapping = pd.read_csv(BytesIO(source), dtype=str, keep_default_na=False)
    columns = ["image_path", "module_id"]
    if not set(columns).issubset(mapping.columns):
        raise ValueError("Module map must contain image_path and module_id columns")
    mapping = mapping[columns].apply(lambda column: column.str.strip())
    if (mapping == "").any().any() or mapping["image_path"].duplicated().any():
        raise ValueError("Module map must have one nonempty module ID per image path")

    expected = set(samples["image_path"])
    mapped = set(mapping["image_path"])
    missing = expected - mapped
    unknown = mapped - expected - excluded_paths
    if missing or unknown:
        raise ValueError(
            f"Module map has {len(missing)} missing paths and {len(unknown)} unknown paths. "
            f"Examples: {sorted(missing | unknown)[:5]}"
        )
    cells = samples.merge(mapping, on="image_path", validate="one_to_one")
    mix = cells["label"].astype(str) + "_" + cells["cell_type"]
    distribution = pd.crosstab(cells["module_id"], mix)
    modules = distribution.index.to_numpy()
    if len(modules) < 3:
        raise ValueError("Module-level splitting requires at least three distinct modules")

    bins = distribution.to_numpy()
    sizes = bins.sum(axis=1)
    by_label = pd.crosstab(cells["module_id"], cells["label"]).reindex(distribution.index).to_numpy()
    targets = np.array([0.70, 0.15, 0.15])
    holdout_size = max(1, round(len(modules) * targets[1]))
    rng = np.random.default_rng(seed)
    best = None
    best_score = float("inf")
    for _ in range(2048):
        permutation = rng.permutation(len(modules))
        partitions = np.split(permutation, [-2 * holdout_size, -holdout_size])
        if any((by_label[part].sum(axis=0) == 0).any() for part in partitions):
            continue
        split_sizes = np.array([sizes[part].sum() for part in partitions])
        class_mix = np.stack([bins[part].sum(axis=0) for part in partitions])
        size_error = np.abs(split_sizes / len(cells) - targets).mean()
        mix_error = np.abs(class_mix / bins.sum(axis=0) - targets[:, None]).mean()
        score = size_error + mix_error
        if score < best_score:
            best, best_score = partitions, score

    if best is None:
        raise ValueError("No candidate kept all labels in every split. Review module-level class coverage.")

    module_sets = {name: set(modules[part]) for name, part in zip(("train", "val", "test"), best)}
    splits = {name: cells[cells["module_id"].isin(ids)] for name, ids in module_sets.items()}
    return splits, {
        "file": map_path.name,
        "sha256": sha256(source).hexdigest(),
        "total_modules": len(modules),
        "split_module_counts": {name: len(ids) for name, ids in module_sets.items()},
    }
