
import pandas as pd
from pathlib import Path

DATA_FOLDER = Path("data/datasets")
OUTPUT_FOLDER = Path("data/processed_datasets")

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

for dataset_file in sorted(DATA_FOLDER.glob("train_FD*_descriptive.csv")):

    print(f"\nProcessing {dataset_file.name}...")

    df = pd.read_csv(dataset_file)

    dataset_name = dataset_file.stem.replace(
        "train_", ""
    ).replace("_descriptive", "")

    # Identify constant columns separately for this dataset
    constant_columns = [
        col for col in df.columns
        if df[col].nunique() <= 1
        and col not in ["engine", "cycle", "RUL"]
    ]

    # Remove only constant columns
    processed_df = df.drop(columns=constant_columns)

    # Save processed dataset
    output_file = OUTPUT_FOLDER / f"{dataset_name}_processed.csv"
    processed_df.to_csv(output_file, index=False)

    print("Dataset:", dataset_name)
    print("Original shape:", df.shape)
    print("Processed shape:", processed_df.shape)
    print("Removed columns:", constant_columns)
    print("Saved:", output_file)

print("\nAll four datasets processed successfully!")
