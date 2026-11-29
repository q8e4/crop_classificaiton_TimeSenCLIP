"""Minimal TimeSenCLIP inference — standalone, no timesenclip package needed.

    pip install torch einops huggingface_hub
    pip install ftfy regex git+https://github.com/openai/CLIP.git
    python examples/minimal_inference.py
"""
import torch
import torch.nn as nn
from einops.layers.torch import Rearrange

# ── 1. the model definition (must match the checkpoint exactly) ──────────────

class TimeSenCLIPEncoder(nn.Module):
    def __init__(self, dim=512, depth=6, heads=8, mlp_dim=256,
                 time_frames=12, spectral_bands=10):
        super().__init__()
        self.spectral_embedding = nn.Sequential(
            Rearrange('b t c h w -> b t (c h w)'),
            nn.Linear(spectral_bands, dim),
        )
        self.time_pos_encoding = nn.Parameter(torch.zeros(1, time_frames, dim))
        self.time_token = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, mlp_dim, dropout=0.2,
                                           batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=depth)
        self.to_latent = nn.Identity()
        self.mlp_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))

    def inference(self, x):                      # x: (B, 12, 10, 1, 1)
        x = self.spectral_embedding(x)           # -> (B, 12, 512)
        x = x + self.time_pos_encoding
        x = torch.cat([self.time_token.expand(x.size(0), -1, -1), x], dim=1)
        x = self.transformer(x)
        return self.mlp_head(self.to_latent(x[:, 0]))      # -> (B, 512)

# ── 2. weights from HuggingFace ──────────────────────────────────────────────

from huggingface_hub import hf_hub_download

ckpt_path = hf_hub_download("pallavijainpj/TimeSenCLIP", "TimeSenCLIP_1x1.ckpt")
state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]

model = TimeSenCLIPEncoder()
model.load_state_dict(state, strict=True)
model.eval()

# ── 3. the input: 12 monthly composites x 10 bands, ONE pixel ────────────────
# Raw Sentinel-2 L2A reflectance DN (reflectance x 10000), band order:
#   B2 B3 B4 B5 B6 B7 B8 B8A B11 B12
# This example is a real Luxembourg woodland point.

raw = torch.tensor([
    [ 156,  310,  216,  546, 1444, 1795, 1794, 1834,  861,  400],  # Jan
    [   1,    1,    1,    1,    1,    1,    1,    1,    1,    1],  # Feb (all cloud)
    [ 235,  445,  330,  702, 1730, 2145, 2150, 2210, 1170,  560],  # Mar
    [ 310,  600,  445,  980, 2400, 3010, 3050, 3120, 1640,  760],  # Apr
    [ 300,  620,  420, 1050, 2800, 3560, 3620, 3700, 1750,  770],  # May
    [ 280,  600,  390, 1040, 2900, 3700, 3780, 3850, 1700,  730],  # Jun
    [ 285,  610,  400, 1050, 2880, 3680, 3750, 3820, 1730,  750],  # Jul
    [ 295,  615,  420, 1040, 2780, 3540, 3600, 3670, 1780,  790],  # Aug
    [ 300,  600,  440, 1000, 2600, 3300, 3350, 3420, 1800,  830],  # Sep
    [ 280,  540,  400,  870, 2200, 2780, 2820, 2880, 1560,  740],  # Oct
    [ 220,  420,  310,  680, 1700, 2120, 2140, 2190, 1180,  560],  # Nov
    [ 170,  330,  235,  570, 1480, 1840, 1850, 1890,  900,  420],  # Dec
], dtype=torch.float32)

# Sen4Map normalisation constants — these are NOT optional, the model was
# trained with them. Then clamp to [0, 1], as training did.
MEAN = torch.tensor([67.0, 122.0, 93.27, 158.5, 160.77,
                     174.27, 162.27, 149.0, 84.5, 66.27])
STD = torch.tensor([2089.0, 2598.45, 3214.5, 3620.45, 4033.61,
                    4613.0, 4825.45, 4945.72, 5140.84, 4414.45])

x = ((raw - MEAN) / STD).clamp(0, 1)          # (12, 10)
x = x[None, :, :, None, None]                 # (1, 12, 10, 1, 1)

# ── 4. encode ────────────────────────────────────────────────────────────────

with torch.no_grad():
    emb = model.inference(x)
emb = emb / emb.norm(dim=-1, keepdim=True)
print(f"embedding: {tuple(emb.shape)}")

# ── 5. the text side: CLIP turns class names into comparable vectors ─────────

import clip

clip_model, _ = clip.load("ViT-B/32", device="cpu")
clip_model.eval()

CLASSES = ["Artificial Land", "Cropland", "Woodland", "Shrubland",
           "Grassland", "Bare Land", "Water", "Wetlands"]

with torch.no_grad():
    tok = clip.tokenize(CLASSES)
    text = clip_model.encode_text(tok).float()
text = text / text.norm(dim=-1, keepdim=True)

# ── 6. classify ──────────────────────────────────────────────────────────────

logits = (emb @ text.T) / 2 + 1
for score, idx in zip(*[t[0].tolist() for t in logits.topk(3)]):
    print(f"  {CLASSES[idx]:<18} {score:.4f}")
