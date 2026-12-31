"""Check model wiring with synthetic data only."""
import torch
from resunet.MREDNet_ResUNet import MREDNet_ResUNet

torch.manual_seed(42)
model = MREDNet_ResUNet().eval()
x = torch.randn(2, 1, 64, 64)
with torch.inference_mode():
    y = model(x)
assert x.shape == y.shape and torch.isfinite(y).all()
assert sum(p.numel() for p in model.parameters()) == 2906849
print("PASS: 2,906,849 parameters and finite 64 x 64 outputs")
