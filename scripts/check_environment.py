
import platform
import torch
import torchvision
import monai
import pydicom

print("=" * 45)
print("MEDISCAN AI - ENVIRONMENT CHECK")
print("=" * 45)

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("MONAI:", monai.__version__)
print("Pydicom:", pydicom.__version__)

print("CUDA available:", torch.cuda.is_available())

# Restrict CPU threads to avoid excessive resource usage.
torch.set_num_threads(2)

print("CPU threads:", torch.get_num_threads())

# Verify tensor computation.
x = torch.randn(1, 3, 224, 224)
print("Tensor shape:", x.shape)
print("Tensor device:", x.device)

print("\nEnvironment verification completed.")
