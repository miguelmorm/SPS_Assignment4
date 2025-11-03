# helper_lib/trainer.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial

# --------- Diffusion utilities (DDPM-style) ----------
def make_beta_schedule(T=1000, start=1e-4, end=0.02, device="cpu"):
    betas = torch.linspace(start, end, T, device=device)
    alphas = 1.0 - betas
    alphas_cum = torch.cumprod(alphas, dim=0)
    return betas, alphas, alphas_cum

@torch.no_grad()
def ddpm_sample(model, shape, device, T=100, betas=None, alphas=None, alphas_cum=None):
    if betas is None:
        betas, alphas, alphas_cum = make_beta_schedule(T=T, device=device)
    x = torch.randn(shape, device=device)
    for t in reversed(range(T)):
        t_idx = torch.full((shape[0],), t, device=device, dtype=torch.long)
        eps = model(x, t_idx)
        alpha = alphas[t]
        alpha_bar = alphas_cum[t]
        coef1 = 1 / torch.sqrt(alpha)
        coef2 = (1 - alpha) / torch.sqrt(1 - alpha_bar)
        x = coef1*(x - coef2*eps)
        if t > 0:
            x = x + torch.sqrt(betas[t]) * torch.randn_like(x)
    return x.clamp(-1, 1)

def train_diffusion_cifar(model, loader, device="cpu", epochs=1, T=100, lr=2e-4):
    model.to(device).train()
    betas, alphas, alphas_cum = make_beta_schedule(T=T, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        avg = 0.0
        for i, (x, _) in enumerate(loader):
            x = x.to(device)  # [-1,1]
            b = x.size(0)
            t = torch.randint(0, T, (b,), device=device)
            alpha_bar = alphas_cum[t].view(b, 1, 1, 1)
            eps = torch.randn_like(x)
            # forward noise: x_t = sqrt(alpha_bar)*x0 + sqrt(1-alpha_bar)*eps
            x_t = torch.sqrt(alpha_bar)*x + torch.sqrt(1 - alpha_bar)*eps
            eps_pred = model(x_t, t)
            loss = F.mse_loss(eps_pred, eps)
            opt.zero_grad()
            loss.backward()
            opt.step()
            avg += loss.item()
            if (i+1) % 100 == 0:
                print(f"[Diff] ep{ep+1} it{i+1} loss {avg/100:.4f}")
                avg = 0.0
    model.eval()
    return model

# --------- EBM: Langevin sampling that updates INPUT ----------
def langevin_sample(model, x_start, steps=30, step_size=40.0/255.0, noise=0.005, device="cpu"):
    """
    x_start in [-1,1]. We treat x as a variable and descend energy wrt input.
    """
    x = x_start.clone().detach().to(device)
    x.requires_grad_(True)
    for _ in range(steps):
        energy = model(x).sum()
        grad = torch.autograd.grad(energy, x, create_graph=False)[0]
        x = (x - step_size * grad + noise * torch.randn_like(x)).clamp(-1, 1).detach()
        x.requires_grad_(True)
    return x.detach()

def train_ebm_cifar(model, loader, device="cpu", epochs=1, lr=1e-4, k_langevin=10):
    """
    Very simple objective: minimize E(x_pos) and maximize E(x_neg).
    Negatives are produced by Langevin steps starting from Gaussian noise.
    """
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        avg = 0.0
        for i, (x_pos, _) in enumerate(loader):
            x_pos = x_pos.to(device)           # [-1,1]
            x_neg0 = torch.randn_like(x_pos)   # start from noise
            x_neg = langevin_sample(model, x_neg0, steps=k_langevin, device=device)

            e_pos = model(x_pos).mean()
            e_neg = model(x_neg).mean()

            loss = e_pos - e_neg   # push real down, negatives up
            opt.zero_grad()
            loss.backward()
            opt.step()

            avg += loss.item()
            if (i+1) % 100 == 0:
                print(f"[EBM] ep{ep+1} it{i+1} loss {avg/100:.4f}")
                avg = 0.0
    model.eval()
    return model
