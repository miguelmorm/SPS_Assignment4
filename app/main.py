# app/main.py
from fastapi import FastAPI
from pydantic import BaseModel
import torch
from torchvision.utils import make_grid, save_image
from pathlib import Path

from helper_lib.creator import get_cifar10_loaders
from helper_lib.model import get_model
from helper_lib.trainer import (
    train_diffusion_cifar, ddpm_sample,
    train_ebm_cifar, langevin_sample
)
from helper_lib.utils import save_ckpt, load_ckpt

app = FastAPI(title="Diffusion + EBM (CIFAR-10) API")

CKPTS = Path("checkpoints")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class TrainRequest(BaseModel):
    model_type: str   # "diffusion" or "ebm"
    epochs: int = 1
    batch_size: int = 128

class GenerateRequest(BaseModel):
    model_type: str   # "diffusion" or "ebm"
    num_samples: int = 16

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/train")
def train(req: TrainRequest):
    train_loader, _ = get_cifar10_loaders(batch_size=req.batch_size)
    model = get_model(req.model_type)
    if req.model_type.lower() == "diffusion":
        model = train_diffusion_cifar(model, train_loader, device=DEVICE, epochs=req.epochs, T=200)
    elif req.model_type.lower() == "ebm":
        model = train_ebm_cifar(model, train_loader, device=DEVICE, epochs=req.epochs)
    else:
        return {"error": "model_type must be 'diffusion' or 'ebm'"}
    ckpt_path = CKPTS / f"{req.model_type}.pt"
    save_ckpt(model, ckpt_path)
    return {"message": f"trained and saved to {ckpt_path.as_posix()}"}

@app.post("/generate")
def generate(req: GenerateRequest):
    model = get_model(req.model_type)
    ckpt_path = CKPTS / f"{req.model_type}.pt"
    if not ckpt_path.exists():
        return {"error": f"checkpoint not found: {ckpt_path}"}
    load_ckpt(model, ckpt_path, map_location=DEVICE)
    model.to(DEVICE).eval()

    out_dir = Path("outputs"); out_dir.mkdir(parents=True, exist_ok=True)

    if req.model_type.lower() == "diffusion":
        with torch.no_grad():
            x = ddpm_sample(model, (req.num_samples, 3, 32, 32), device=DEVICE, T=200)
        # de-normalize from [-1,1] -> [0,1]
        x = (x + 1) / 2
    elif req.model_type.lower() == "ebm":
        x0 = torch.randn(req.num_samples, 3, 32, 32, device=DEVICE)
        x = langevin_sample(model, x0, steps=60, device=DEVICE)
        x = (x + 1) / 2
    else:
        return {"error": "model_type must be 'diffusion' or 'ebm'"}

    grid = make_grid(x, nrow=min(8, req.num_samples))
    out_path = out_dir / f"{req.model_type}_samples.png"
    save_image(grid, out_path)
    return {"image": out_path.as_posix()}
