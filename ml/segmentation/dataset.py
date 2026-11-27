
import json
import random
from pathlib import Path

import torch
from monai.data import DataLoader, Dataset
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    ScaleIntensityRanged,
    RandCropByPosNegLabeld,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASET_ROOT = Path("data/raw/msd-lung/Task06_Lung")

PATCH_SIZE = (64, 64, 64)

BATCH_SIZE = 1
NUM_WORKERS = 0

RANDOM_SEED = 42
VALIDATION_SIZE = 13


# --------------------------------------------------
# Step 1: Discover image-mask pairs
# --------------------------------------------------

def get_image_label_pairs():
    metadata_path = DATASET_ROOT / "dataset.json"

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Dataset metadata not found: {metadata_path}"
        )

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    pairs = []

    for item in metadata["training"]:
        image_path = DATASET_ROOT / item["image"].removeprefix("./")
        label_path = DATASET_ROOT / item["label"].removeprefix("./")

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Training image missing: {image_path}"
            )

        if not label_path.is_file():
            raise FileNotFoundError(
                f"Segmentation mask missing: {label_path}"
            )

        pairs.append({
            "image": str(image_path),
            "label": str(label_path),
        })

    if len(pairs) != metadata["numTraining"]:
        raise ValueError(
            f"Expected {metadata['numTraining']} training pairs, "
            f"found {len(pairs)}."
        )

    print(f"Training image-mask pairs: {len(pairs)}")
    print(f"Segmentation classes: {metadata['labels']}")

    return pairs


# --------------------------------------------------
# Step 2: Shared preprocessing
# --------------------------------------------------

def get_common_preprocessing():
    """
    Apply the same spatial and intensity preprocessing
    to training and validation data.
    """

    return [
        LoadImaged(keys=["image", "label"]),

        EnsureChannelFirstd(
            keys=["image", "label"],
            channel_dim="no_channel",
        ),

        Orientationd(
            keys=["image", "label"],
            axcodes="RAS",
            labels=None,
        ),

        ScaleIntensityRanged(
            keys=["image"],
            a_min=-1000.0,
            a_max=1000.0,
            b_min=0.0,
            b_max=1.0,
            clip=True,
        ),
    ]


# --------------------------------------------------
# Step 3: Training transforms
# --------------------------------------------------

def get_patch_train_transforms():
    """
    Extract four random 64³ patches per volume.

    Use a 3:1 positive-to-negative sampling weight
    to increase exposure to cancer-containing regions.
    """

    return Compose([
        *get_common_preprocessing(),

        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=PATCH_SIZE,
            pos=3,
            neg=1,
            num_samples=4,
            allow_smaller=False,
        ),
    ])


# --------------------------------------------------
# Step 4: Full-volume validation transforms
# --------------------------------------------------

def get_full_volume_validation_transforms():
    """
    Load and preprocess the COMPLETE validation volume.

    Important:
    - No cropping based on the ground-truth label.
    - No random patch sampling.
    - No spatial padding or centre cropping.
    - Image and label receive identical orientation transforms.
    """

    return Compose(
        get_common_preprocessing()
    )


# --------------------------------------------------
# Step 5: Training / validation split
# --------------------------------------------------

def split_dataset():
    """
    Reproduce the existing deterministic 50/13
    volume-level split.

    This is a volume-level split. It should only be
    described as patient-level if patient uniqueness
    has been independently verified.
    """

    data = get_image_label_pairs()

    if len(data) <= VALIDATION_SIZE:
        raise ValueError(
            "Dataset is too small for the requested split."
        )

    indices = list(range(len(data)))

    random_generator = random.Random(RANDOM_SEED)
    random_generator.shuffle(indices)

    validation_indices = indices[:VALIDATION_SIZE]
    training_indices = indices[VALIDATION_SIZE:]

    training_data = [data[i] for i in training_indices]
    validation_data = [data[i] for i in validation_indices]

    print("\nDataset split")
    print("-" * 40)
    print("Training volumes:", len(training_data))
    print("Validation volumes:", len(validation_data))
    print("Random seed:", RANDOM_SEED)

    assert len(training_data) == 50
    assert len(validation_data) == 13

    return training_data, validation_data


# --------------------------------------------------
# Step 6: Create training dataset and loader
# --------------------------------------------------

def create_patch_train_loader():
    """
    Create only the training dataset and patch loader.

    Returns:
        training_dataset
        training_loader

    Useful for independently inspecting training patches
    without constructing the validation dataset.
    """

    training_data, _ = split_dataset()

    training_dataset = Dataset(
        data=training_data,
        transform=get_patch_train_transforms(),
    )

    training_loader = DataLoader(
        training_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )

    return training_dataset, training_loader


# --------------------------------------------------
# Step 7: Create training and validation loaders
# --------------------------------------------------

def create_train_validation_loaders():
    """
    Training:
        Random foreground-aware 64³ patches.

    Validation:
        Complete deterministic CT volumes.
    """

    training_data, validation_data = split_dataset()

    training_dataset = Dataset(
        data=training_data,
        transform=get_patch_train_transforms(),
    )

    validation_dataset = Dataset(
        data=validation_data,
        transform=get_full_volume_validation_transforms(),
    )

    training_loader = DataLoader(
        training_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )

    return (
        training_dataset,
        validation_dataset,
        training_loader,
        validation_loader,
    )


# --------------------------------------------------
# Step 8: Independent full-volume validation loader
# --------------------------------------------------

def create_validation_loader():
    """
    Create a deterministic full-volume validation loader.
    """

    _, validation_data = split_dataset()

    validation_dataset = Dataset(
        data=validation_data,
        transform=get_full_volume_validation_transforms(),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )

    return validation_dataset, validation_loader


# --------------------------------------------------
# Step 9: Validate a full-volume batch
# --------------------------------------------------

def validate_batch(batch):
    image = batch["image"]
    label = batch["label"]

    print("\nFull-volume validation batch")
    print("-" * 50)

    print("Image shape:", tuple(image.shape))
    print("Label shape:", tuple(label.shape))

    print("Image minimum:", float(image.min()))
    print("Image maximum:", float(image.max()))

    print("Unique labels:", torch.unique(label).tolist())

    assert image.ndim == 5
    assert label.ndim == 5
    assert image.shape == label.shape

    assert torch.isfinite(image).all()
    assert torch.isfinite(label).all()

    assert set(torch.unique(label).tolist()).issubset({0.0, 1.0})

    print("FULL-VOLUME BATCH VALIDATION PASSED")


if __name__ == "__main__":
    _, loader = create_validation_loader()

    print("Validation volumes:", len(loader.dataset))

    first_batch = next(iter(loader))

    validate_batch(first_batch)
