
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_PATH = (
    PROJECT_ROOT
    / "data/raw/nih-chest-xray/Data_Entry_2017_v2020.csv"
)

IMAGE_DIR = (
    PROJECT_ROOT
    / "data/raw/nih-chest-xray/images/extracted"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/processed/classification"
)

RANDOM_STATE = 42
MAX_PER_CLASS = 2000
N_SPLITS = 5

CLASS_NAMES = {
    0: "No Finding",
    1: "Pneumonia",
}


# ============================================================
# Label Processing
# ============================================================

def get_binary_label(finding_labels):
    """
    Convert NIH findings into binary labels.

    0 = No Finding only
    1 = Any finding combination containing Pneumonia

    All other records are excluded.
    """

    if pd.isna(finding_labels):
        return None

    labels = {
        label.strip()
        for label in finding_labels.split("|")
    }

    if labels == {"No Finding"}:
        return 0

    if "Pneumonia" in labels:
        return 1

    return None


# ============================================================
# Main Dataset Preparation
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. Load metadata
    # --------------------------------------------------------

    print("Loading NIH ChestX-ray metadata...")

    df = pd.read_csv(METADATA_PATH)

    print(f"Original metadata records: {len(df)}")

    # --------------------------------------------------------
    # 2. Generate binary labels
    # --------------------------------------------------------

    df["label"] = df["Finding Labels"].apply(get_binary_label)

    df = df.dropna(subset=["label"]).copy()

    df["label"] = df["label"].astype(int)

    print("\nRecords after label filtering:")

    print(
        df["label"]
        .value_counts()
        .sort_index()
        .rename(index=CLASS_NAMES)
    )

    # --------------------------------------------------------
    # 3. Index available PNG images
    # --------------------------------------------------------

    print("\nIndexing available images...")

    image_lookup = {
        path.name: path
        for path in IMAGE_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() == ".png"
    }

    print(f"Available PNG images: {len(image_lookup)}")

    # --------------------------------------------------------
    # 4. Match metadata with existing images
    # --------------------------------------------------------

    df["image_path"] = df["Image Index"].map(
        lambda filename: (
            str(image_lookup[filename].relative_to(IMAGE_DIR))
            if filename in image_lookup
            else None
        )
    )

    missing_images = df["image_path"].isna().sum()

    df = df.dropna(subset=["image_path"]).copy()

    print(f"Metadata records without images: {missing_images}")

    if df.empty:
        raise ValueError("No matching images found.")

    # --------------------------------------------------------
    # 5. Sample the classes
    # --------------------------------------------------------

    print("\nSampling records...")

    sampled_groups = []

    for label in (0, 1):

        class_df = df[df["label"] == label]

        if class_df.empty:
            raise ValueError(
                f"No images available for {CLASS_NAMES[label]}."
            )

        sampled_class = class_df.sample(
            n=min(MAX_PER_CLASS, len(class_df)),
            random_state=RANDOM_STATE,
        )

        sampled_groups.append(sampled_class)

    df = pd.concat(sampled_groups)

    df = df.sample(
        frac=1,
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

    print(f"\nTotal selected images: {len(df)}")

    # --------------------------------------------------------
    # 6. Check unique patient counts
    # --------------------------------------------------------

    patient_counts = (
        df.groupby("label")["Patient ID"]
        .nunique()
    )

    print("\nUnique patients per class:")

    for label, name in CLASS_NAMES.items():
        print(
            f"{name}: {patient_counts.get(label, 0)}"
        )

    min_patient_groups = min(
        patient_counts.get(0, 0),
        patient_counts.get(1, 0),
    )

    if min_patient_groups < 3:
        raise ValueError(
            "Insufficient unique patient groups for splitting."
        )

    n_splits = min(N_SPLITS, min_patient_groups)

    # --------------------------------------------------------
    # 7. Stratified patient-level splitting
    # --------------------------------------------------------

    print(f"\nCreating {n_splits} stratified patient-level folds...")

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    folds = list(
        splitter.split(
            df,
            y=df["label"],
            groups=df["Patient ID"],
        )
    )

    # One fold for test, one for validation,
    # remaining folds for training.

    test_idx = folds[0][1]
    val_idx = folds[1][1]

    excluded_indices = set(test_idx) | set(val_idx)

    train_idx = [
        index
        for index in range(len(df))
        if index not in excluded_indices
    ]

    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()
    test_df = df.iloc[test_idx].copy()

    # --------------------------------------------------------
    # 8. Validate class distribution
    # --------------------------------------------------------

    splits = {
        "Train": train_df,
        "Validation": val_df,
        "Test": test_df,
    }

    print("\nClass distribution:")

    for name, split in splits.items():

        print(f"\n{name}: {len(split)} images")

        distribution = (
            split["label"]
            .value_counts()
            .sort_index()
            .rename(index=CLASS_NAMES)
        )

        print(distribution)

        if split["label"].nunique() != 2:
            raise ValueError(
                f"{name} split does not contain both classes."
            )

    # --------------------------------------------------------
    # 9. Verify patient-level separation
    # --------------------------------------------------------

    train_patients = set(train_df["Patient ID"])
    val_patients = set(val_df["Patient ID"])
    test_patients = set(test_df["Patient ID"])

    train_val_overlap = train_patients & val_patients
    train_test_overlap = train_patients & test_patients
    val_test_overlap = val_patients & test_patients

    print("\nPatient leakage verification:")

    print("Train-Val overlap:", len(train_val_overlap))
    print("Train-Test overlap:", len(train_test_overlap))
    print("Val-Test overlap:", len(val_test_overlap))

    assert not train_val_overlap
    assert not train_test_overlap
    assert not val_test_overlap

    # --------------------------------------------------------
    # 10. Save CSV files
    # --------------------------------------------------------

    columns = [
        "image_path",
        "label",
        "Patient ID",
    ]

    train_df[columns].to_csv(
        OUTPUT_DIR / "train.csv",
        index=False,
    )

    val_df[columns].to_csv(
        OUTPUT_DIR / "val.csv",
        index=False,
    )

    test_df[columns].to_csv(
        OUTPUT_DIR / "test.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 11. Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 50)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 50)

    print(f"Total images: {len(df)}")
    print(f"Training images: {len(train_df)}")
    print(f"Validation images: {len(val_df)}")
    print(f"Testing images: {len(test_df)}")

    print("\nPatient overlap: ZERO")
    print(f"Output directory: {OUTPUT_DIR}")

    print("\nGenerated files:")
    print("- train.csv")
    print("- val.csv")
    print("- test.csv")


if __name__ == "__main__":
    main()
