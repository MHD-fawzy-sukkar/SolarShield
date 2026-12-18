import json 
import pandas as pd 
from pathlib import Path
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

METADATA_FILE = PROCESSED_DIR / "cleaned_metadata.json"

RANDOM_STATE = 42

def split_dataset():
    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata=json.load(file)

    data = []    
    for image_id, record in metadata.items():
        data.append({
            "image_id": image_id,
            "image_filepath": record["image_filepath"],
            "anomaly_class": record["anomaly_class"]
        })

    df = pd.DataFrame(data)    

    train_df, temp_df = train_test_split(
        df,
        test_size=0.3,
        stratify=df["anomaly_class"],
        random_state=RANDOM_STATE
    )

    val_df,test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["anomaly_class"],
        random_state=RANDOM_STATE 
              )
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "validation.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    print("Training records:", len(train_df))
    print("Validation records:", len(val_df))
    print("Testing records:", len(test_df))


if __name__ == "__main__":
    split_dataset()
