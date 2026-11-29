"""TimeSenCLIP encoder.

`TimeSenCLIPEncoder` is copied verbatim from upstream `src/models/encoder.py`
so that `load_state_dict(..., strict=True)` succeeds against the published
checkpoint. Only `load_encoder()` is new.
"""

from __future__ import annotations

import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange


class TimeSenCLIPEncoder(nn.Module):
    """Temporal-spectral transformer over a Sentinel-2 pixel time series.

    Args:
        image_size: spatial size of the input patch (1 for the released model).
        dim: embedding width (512, matches CLIP ViT-B/32).
        depth: number of transformer encoder layers.
        heads: attention heads.
        mlp_dim: feed-forward width inside each encoder layer.
        time_frames: number of temporal steps (12 monthly composites).
        spectral_bands: number of Sentinel-2 bands (10).
        dim_head: per-head width; unused by nn.TransformerEncoderLayer, kept for
            config compatibility with upstream.
        dropout: dropout probability inside the transformer.
        dropout_type: temporal/spectral augmentation. Use "None" at inference.
    """

    def __init__(
        self, image_size=1, dim=512, depth=6, heads=8, mlp_dim=256,
        time_frames=12, spectral_bands=10, dim_head=64,
        dropout=0.1, dropout_type='TSMixAug'
    ):
        super().__init__()

        self.time_frames = time_frames
        self.spectral_bands = spectral_bands
        self.dim = dim
        self.dropout_type = dropout_type
        patch_dim = spectral_bands * image_size * image_size

        self.spectral_embedding = nn.Sequential(
            Rearrange('b t c h w -> b t (c h w)'),
            nn.Linear(patch_dim, dim),
        )

        self.time_pos_encoding = nn.Parameter(torch.zeros(1, time_frames, dim))
        self.time_token = nn.Parameter(torch.zeros(1, 1, dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=mlp_dim,
            dropout=dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        self.to_latent = nn.Identity()
        self.mlp_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))

    def forward(self, x):
        """Training-time forward with augmentation. Input (B, T, C, H, W)."""
        B, T, S, H, W = x.shape
        assert T == self.time_frames, f"Expected T={self.time_frames}, but got {T}"

        if self.dropout_type == 'TSMS':
            spectral_mask = self._spectral_dropout(S)
            x = x[:, :, spectral_mask]

        x = self.spectral_embedding(x)

        if self.dropout_type != 'None' and torch.rand(1).item() > 0.5:
            if self.dropout_type == 'TSMixAug':
                x, mask = self._tsmixaug(x)
            elif self.dropout_type in ['RandomTS', 'TSMS']:
                mask = self._random_temporal_dropout(x)
                x = x[:, mask]
        else:
            mask = torch.ones(x.size(1), dtype=torch.bool)

        time_pos = self.time_pos_encoding.expand(B, -1, -1)
        if self.training:
            if x.size(1) > 1:
                time_pos = time_pos[:, mask]
            else:
                time_pos = time_pos.mean(dim=1, keepdim=True)
        x = x + time_pos

        time_token = self.time_token.expand(B, -1, -1)
        x = torch.cat([time_token.to(x.dtype), x], dim=1)

        x = self.transformer(x)
        x = self.to_latent(x[:, 0])
        return self.mlp_head(x)

    def inference(self, x):
        """Augmentation-free forward. Input (B, T, C, H, W) -> (B, dim).

        Accepts T in {1, 4, 12}: T=12 uses the full positional encoding,
        T=4 collapses it to quarterly medians, T=1 takes the first position.
        """
        B, T, S, H, W = x.shape
        x = self.spectral_embedding(x)

        b, n, d = x.shape
        time_pos = self.time_pos_encoding.expand(b, -1, -1)

        if n == 1:
            time_pos = F.interpolate(
                time_pos.permute(0, 2, 1).unsqueeze(-1),
                size=(1, 1), mode='nearest',
            ).squeeze(-1).permute(0, 2, 1)
        elif n == 4:
            time_pos = time_pos.view(b, 4, 3, d).median(dim=2).values

        x = x + time_pos

        time_token = self.time_token.expand(b, -1, -1)
        x = torch.cat([time_token.to(x.dtype), x], dim=1)

        x = self.transformer(x)
        x = self.to_latent(x[:, 0])
        return self.mlp_head(x)

    # ── Augmentation helpers (training only) ─────────────────────────────────

    def _random_temporal_dropout(self, x, min_frames=1, max_frames=11):
        total = x.shape[1]
        num_to_keep = random.randint(min_frames, min(max_frames, total))
        selected_indices = torch.randperm(total)[:num_to_keep]
        mask = torch.zeros(total, dtype=torch.bool)
        mask[selected_indices] = True
        return mask

    def _quarter_drop(self, x):
        total = x.shape[1]
        quarter = 3
        start = random.randint(0, total - quarter)
        mask = torch.ones(total, dtype=torch.bool)
        mask[start:start + quarter] = False
        return mask

    def _spectral_dropout(self, S, min_bands=3):
        if torch.rand(1).item() <= 0.3:
            return torch.ones(S, dtype=torch.bool)
        num_to_keep = random.randint(min_bands, S)
        mask = torch.zeros(S, dtype=torch.bool)
        mask[:3] = True
        remaining = torch.randperm(S - 3)[:num_to_keep - 3]
        mask[3:][remaining] = True
        return mask

    def _tsmixaug(self, x):
        if torch.rand(1).item() > 0.5:
            x = torch.median(x, dim=1, keepdim=True).values
            mask = torch.ones(x.size(1), dtype=torch.bool)
        else:
            mask = self._quarter_drop(x)
            x = x[:, mask]
        return x, mask


# ── Checkpoint loading ───────────────────────────────────────────────────────

_ENCODER_ROOTS = {
    "time_pos_encoding", "time_token", "spectral_embedding",
    "transformer", "to_latent", "mlp_head",
}
_WRAPPER_PREFIXES = ("learner.ts_encoder.", "ts_encoder.", "TS_ViT.", "module.")


def _strip_wrapper(state_dict: dict) -> dict:
    """Return bare encoder keys, stripping any Lightning/DDP wrapper prefix."""
    if any(k.split(".")[0] in _ENCODER_ROOTS for k in state_dict):
        return state_dict
    out = {}
    for prefix in _WRAPPER_PREFIXES:
        out.update({k[len(prefix):]: v for k, v in state_dict.items()
                    if k.startswith(prefix)})
    return out or state_dict


def load_encoder(
    checkpoint_path: str,
    device: str = "cpu",
    image_size: int = 1,
    time_frames: int = 12,
    spectral_bands: int = 10,
    dim: int = 512,
    depth: int = 6,
    heads: int = 8,
    mlp_dim: int = 256,
    dim_head: int = 64,
) -> TimeSenCLIPEncoder:
    """Build the encoder and load published weights. Returns an eval()-mode model.

    `dropout_type` is forced to "None" so no augmentation is applied and
    `forward()` agrees with `inference()` for T == time_frames.
    """
    model = TimeSenCLIPEncoder(
        image_size=image_size, dim=dim, depth=depth, heads=heads,
        mlp_dim=mlp_dim, time_frames=time_frames, spectral_bands=spectral_bands,
        dim_head=dim_head, dropout=0.2, dropout_type="None",
    )

    # torch>=2.6 defaults weights_only=True; the .ckpt is a plain tensor dict.
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    state = _strip_wrapper(ckpt)

    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
