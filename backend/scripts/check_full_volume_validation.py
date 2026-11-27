
import gc
import time

import psutil
import torch
from torch.utils.data import Subset

from ml.segmentation.model import build_model
from ml.segmentation.dataset import create_validation_loader
from ml.segmentation.validation import validate_one_epoch
from ml.segmentation.loss import build_segmentation_loss


DEVICE = torch.device("cpu")

CHECKPOINT_PATH = "models/segmentation/best_model.pth"


def print_memory(label):
    process = psutil.Process()

    memory_gb = process.memory_info().rss / (1024 ** 3)

    print(f"{label}: {memory_gb:.2f} GB RAM")


def main():
    torch.set_num_threads(2)

    print("\nMEDISCAN AI - SINGLE VOLUME VALIDATION")
    print("=" * 55)

    print_memory("Initial memory")

    # Load deterministic full-volume validation dataset.
    validation_dataset, _ = create_validation_loader()

    print("Validation dataset size:", len(validation_dataset))

    # Test only the first validation volume.
    single_volume_dataset = Subset(
        validation_dataset,
        [0],
    )

    from monai.data import DataLoader

    single_volume_loader = DataLoader(
        single_volume_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    # Initialize model.
    model = build_model().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Loaded checkpoint epoch:", checkpoint["epoch"])
    print_memory("After model loading")

    loss_function = build_segmentation_loss()

    print("\nStarting full-volume validation...")
    start_time = time.time()

    metrics = validate_one_epoch(
        model,
        single_volume_loader,
        loss_function,
    )

    elapsed = time.time() - start_time

    print("\nRESULTS")
    print("=" * 55)

    print("Volumes evaluated:", metrics["volumes"])
    print("Full-volume Dice:", metrics["dice"])
    print("Global Dice:", metrics["global_dice"])
    print("Precision:", metrics["precision"])
    print("Recall:", metrics["recall"])

    print(f"Execution time: {elapsed:.2f} seconds")

    print_memory("Final memory")

    del model, checkpoint, single_volume_loader
    gc.collect()

    print("\nSingle-volume validation completed.")


if __name__ == "__main__":
    main()
