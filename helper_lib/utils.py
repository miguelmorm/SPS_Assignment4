# helper_lib/utils.py
import torch
from pathlib import Path

def save_ckpt(model, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)

def load_ckpt(model, path, map_location="cpu"):
    sd = torch.load(path, map_location=map_location)
    model.load_state_dict(sd)
    return model
