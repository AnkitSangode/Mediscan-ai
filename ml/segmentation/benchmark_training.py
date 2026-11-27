
import time
import torch
import psutil
import os

from torch.optim import Adam

from ml.segmentation.model import build_model
from ml.segmentation.loss import build_segmentation_loss
from ml.segmentation.dataset import create_patch_train_loader


DEVICE = torch.device("cpu")


def memory_usage():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 3)


def main():
    torch.set_num_threads(2)

    print("MediScan AI - 3D U-Net Training Benchmark")
    print("-" * 50)

    print(f"CPU threads: {torch.get_num_threads()}")
    print(f"Initial RAM usage: {memory_usage():.2f} GB")

    _, loader = create_patch_train_loader()
    batch = next(iter(loader))

    images = batch["image"].to(DEVICE)
    labels = batch["label"].to(DEVICE)

    print("\nInput shape:", tuple(images.shape))
    print("Target shape:", tuple(labels.shape))

    model = build_model().to(DEVICE)
    loss_function = build_segmentation_loss()
    optimizer = Adam(model.parameters(), lr=1e-4)

    print("\nModel initialized.")
    print(f"RAM usage: {memory_usage():.2f} GB")

    start_time = time.time()

    optimizer.zero_grad()

    predictions = model(images)

    print("Forward pass completed.")
    print(f"RAM usage: {memory_usage():.2f} GB")

    loss = loss_function(predictions, labels)

    print("Loss:", loss.item())

    loss.backward()

    print("Backward pass completed.")
    print(f"RAM usage: {memory_usage():.2f} GB")

    optimizer.step()

    elapsed = time.time() - start_time

    print("\nBenchmark summary")
    print("-" * 50)
    print(f"Training step time: {elapsed:.2f} seconds")
    print(f"Final RAM usage: {memory_usage():.2f} GB")
    print("Training step: PASSED")


if __name__ == "__main__":
    main()
