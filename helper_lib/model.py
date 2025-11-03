# helper_lib/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- Diffusion (tiny UNet for 32x32x3) ----------
def timestep_embed(t, dim):
    # sinusoidal embedding
    half = dim // 2
    freq = torch.exp(-torch.arange(half, device=t.device).float() * (torch.log(torch.tensor(10000.0)) / (half - 1)))
    args = t[:, None].float() * freq[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:  # pad
        emb = torch.nn.functional.pad(emb, (0,1))
    return emb

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, tdim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(tdim, out_ch)
        self.skip = (in_ch != out_ch)
        if self.skip:
            self.proj = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x, t):
        h = self.conv1(x)
        h = F.relu(h + self.emb(t)[:, :, None, None])
        h = self.conv2(h)
        if self.skip:
            x = self.proj(x)
        return F.relu(h + x)

class DiffusionUNetSmall(nn.Module):
    """Very small UNet-like ε-predictor for 32x32x3."""
    def __init__(self, img_ch=3, base=64, tdim=128):
        super().__init__()
        self.tdim = tdim
        self.embed = nn.Sequential(
            nn.Linear(tdim, tdim), nn.ReLU(),
            nn.Linear(tdim, tdim),
        )
        # encoder
        self.b1 = ResidualBlock(img_ch, base, tdim)
        self.b2 = ResidualBlock(base, base*2, tdim)
        self.down = nn.Conv2d(base*2, base*2, 4, stride=2, padding=1)  # 32->16
        self.mid = ResidualBlock(base*2, base*2, tdim)
        # decoder
        self.up   = nn.ConvTranspose2d(base*2, base*2, 4, stride=2, padding=1) # 16->32
        self.b3 = ResidualBlock(base*2, base, tdim)
        self.out = nn.Conv2d(base, img_ch, 3, padding=1)

    def forward(self, x, t):
        temb = self.embed(timestep_embed(t, self.tdim))
        h1 = self.b1(x, temb)
        h2 = self.b2(h1, temb)
        h  = self.down(h2)
        h  = self.mid(h, temb)
        h  = self.up(h)
        h  = self.b3(h, temb)
        return self.out(h)  # predict noise ε

# ---------- Energy-Based Model (scalar energy) ----------
class EnergyModelCNN(nn.Module):
    """Outputs scalar energy per image: E(x)."""
    def __init__(self, img_ch=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(img_ch, 64, 3, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 3, padding=1),    nn.LeakyReLU(0.2),
            nn.MaxPool2d(2),  # 32->16
            nn.Conv2d(128, 256, 3, padding=1),   nn.LeakyReLU(0.2),
            nn.MaxPool2d(2),  # 16->8
            nn.Conv2d(256, 256, 3, padding=1),   nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(1),             # -> (B,256,1,1)
        )
        self.head = nn.Linear(256, 1)

    def forward(self, x):
        h = self.net(x)
        h = h.flatten(1)
        e = self.head(h)  # (B,1)
        return e.squeeze(1)  # (B,)

# ---------- selector ----------
def get_model(name: str):
    name = name.lower()
    if name == "diffusion":
        return DiffusionUNetSmall()
    if name == "ebm":
        return EnergyModelCNN()
    raise ValueError(f"Unknown model: {name}")
