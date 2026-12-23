import numpy as np
import torch

# Copy the trained weights out of PyTorch into a plain numpy file,
# so the deployed server doesn't need PyTorch at all.
ckpt = torch.load("model/model.pt")
arrays = {k: v.numpy() for k, v in ckpt["state"].items()}
np.savez("model/weights.npz", base_gamma=ckpt["base_gamma"], base_beta=ckpt["base_beta"], **arrays)
print("saved model/weights.npz with", len(arrays), "weight arrays")