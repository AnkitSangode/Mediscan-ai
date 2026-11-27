
import torch
from torchvision.models import densenet121, DenseNet121_Weights

torch.set_num_threads(2)

print("Loading DenseNet121...")

model = densenet121(weights=None)
model.eval()

# Smoke test: verify the architecture and forward pass.
x = torch.randn(1, 3, 224, 224)

with torch.inference_mode():
    output = model(x)

print("Model:", model.__class__.__name__)
print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Device:", output.device)
print("DenseNet121 verification passed!")
