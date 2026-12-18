
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

TRAIN_FILE = PROCESSED_DIR / "train.csv"
VAL_FILE = PROCESSED_DIR / "validation.csv"
TEST_FILE = PROCESSED_DIR / "test.csv"


def validate_splits():
    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VAL_FILE)
    test = pd.read_csv(TEST_FILE)

    splits = {
        "Training": train,
        "Validation": validation,
        "Testing": test
    }

    print("Dataset sizes:")
    for name, df in splits.items():
        print(f"{name}: {len(df)}")

    print("\nClass distribution:")
    for name, df in splits.items():
        print(f"\n{name}:")
        print(df["anomaly_class"].value_counts().sort_index())

    train_paths = set(train["image_filepath"])
    val_paths = set(validation["image_filepath"])
    test_paths = set(test["image_filepath"])

    print("\nOverlap checks:")
    print("Training / Validation:", len(train_paths & val_paths))
    print("Training / Testing:", len(train_paths & test_paths))
    print("Validation / Testing:", len(val_paths & test_paths))

    print("\nTotal unique image paths:",
          len(train_paths | val_paths | test_paths))


if __name__ == "__main__":
    validate_splits()
