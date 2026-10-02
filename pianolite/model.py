"""PianoLite: key-aligned tokens with a retained time axis.

Input  : pixel_values [B, T, C, H, W]  (grayscale 144 x 810 by default)
Output : logits       [B, T, 4, 88]  in onset / key hold / offset / velocity order,
         supervised at every position of the window.

The default configuration is the paper model: one token per key (three height bands
concatenated), eleven blocks in the order C C T C C T C C T C C, where C is a cross-key
block (local self-attention over keys -2..+2 with a learned relative-position bias) and
T is a temporal block (Conformer-style depthwise convolution along time), a shared
temporal readout head for the four note outputs, and an optional fingering head.

The other options reproduce the ablations of the paper: cross-key operator
(`spatial_mixing`), temporal operator (`temporal_mixing`), block order (`layer_pattern`),
and tokenizers without key alignment (`tokenizer = grid_linear | grid_pool`).
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch import nn

TASK_ORDER = ("onset", "frame", "offset", "velocity")   # "frame" = key hold


def _as_2tuple(x, name: str) -> Tuple[int, int]:
    if isinstance(x, int):
        return int(x), int(x)
    if isinstance(x, (list, tuple)) and len(x) == 2:
        return int(x[0]), int(x[1])
    raise ValueError(f"{name} must be int or length-2 list/tuple, got {x!r}")


class KeyTokenizer(nn.Module):
    """Key-aligned patchify: [B,T,C,H,W] -> [B,T,W_tokens,d].

    The width is cut into one column per key (plus padding columns) and the height into
    bands. One projection is shared across the bands, and the band embeddings are
    concatenated in height order, so band identity is kept by position in the token.
    """

    def __init__(self, image_size: Tuple[int, int], patch_size: Tuple[int, int],
                 num_channels: int, hidden_size: int):
        super().__init__()
        height, width = image_size
        band_height, col_width = patch_size
        if height % band_height != 0 or width % col_width != 0:
            raise ValueError(f"image_size {image_size} must be divisible by patch_size {patch_size}")
        self.num_bands = height // band_height
        self.num_width_tokens = width // col_width
        self.band_height = band_height
        self.col_width = col_width
        if hidden_size % self.num_bands != 0:
            raise ValueError(f"hidden_size {hidden_size} must be divisible by num_bands {self.num_bands}")
        self.band_dim = hidden_size // self.num_bands
        self.projection = nn.Linear(num_channels * band_height * col_width, self.band_dim)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = pixel_values.shape
        x = pixel_values.reshape(B, T, C, self.num_bands, self.band_height, self.num_width_tokens, self.col_width)
        x = x.permute(0, 1, 5, 3, 2, 4, 6).reshape(B, T, self.num_width_tokens, self.num_bands, -1)
        x = self.projection(x)                                   # [B,T,W,bands,band_dim]
        return x.reshape(B, T, self.num_width_tokens, self.num_bands * self.band_dim)


class GridTokenizer(nn.Module):
    """Generic ViT-style patchify without key alignment (ablation): [B,T,C,H,W] ->
    [B,T,(H/ph)*(W/pw),d]. A 48x18 patch is two keys wide, so no token is a key."""

    def __init__(self, image_size, patch_size, num_channels: int, hidden_size: int):
        super().__init__()
        height, width = image_size
        ph, pw = patch_size
        if height % ph != 0 or width % pw != 0:
            raise ValueError(f"image_size {image_size} must be divisible by patch_size {patch_size}")
        self.grid_h, self.grid_w = height // ph, width // pw
        self.ph, self.pw = ph, pw
        self.num_width_tokens = self.grid_h * self.grid_w
        self.projection = nn.Linear(num_channels * ph * pw, hidden_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = pixel_values.shape
        x = pixel_values.reshape(B, T, C, self.grid_h, self.ph, self.grid_w, self.pw)
        x = x.permute(0, 1, 3, 5, 2, 4, 6).reshape(B, T, self.grid_h * self.grid_w, -1)
        return self.projection(x)


class SpatialBlock(nn.Module):
    """Cross-key block: pre-LN mixing across the key axis within each frame, then an MLP.

    mixing: "local_attention" (paper model; keys k-r..k+r with a learned relative bias),
    "attention" (global), "conv" (depthwise convolution over keys), or "none".
    """

    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int,
                 mixing: str = "local_attention", conv_kernel: int = 5):
        super().__init__()
        if mixing not in {"attention", "none", "conv", "local_attention"}:
            raise ValueError(f"spatial mixing must be attention|none|conv|local_attention, got {mixing!r}")
        self.mixing = mixing
        self.local_radius = int(conv_kernel) // 2
        self.norm1 = nn.LayerNorm(hidden_size)
        # constructed for every mixing mode so that all checkpoints share one parameter layout
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        if mixing == "conv":
            if conv_kernel % 2 == 0:
                raise ValueError(f"spatial conv kernel must be odd, got {conv_kernel}")
            self.key_conv = nn.Conv1d(hidden_size, hidden_size, int(conv_kernel),
                                      padding=int(conv_kernel) // 2, groups=hidden_size)
            self.key_conv_out = nn.Linear(hidden_size, hidden_size)
        if mixing == "local_attention":
            self.rel_bias = nn.Parameter(torch.zeros(2 * self.local_radius + 1))
        self.norm2 = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(nn.Linear(hidden_size, intermediate_size), nn.GELU(),
                                 nn.Linear(intermediate_size, hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, W, d = x.shape
        seq = x.reshape(B * T, W, d)
        if self.mixing == "attention":
            normed = self.norm1(seq)
            seq = seq + self.attn(normed, normed, normed, need_weights=False)[0]
        elif self.mixing == "local_attention":
            normed = self.norm1(seq)
            idx = torch.arange(W, device=x.device)
            dist = idx[None, :] - idx[:, None]                   # j - k
            blocked = dist.abs() > self.local_radius
            bias = torch.zeros(W, W, device=x.device, dtype=normed.dtype)
            bias[~blocked] = self.rel_bias.to(normed.dtype)[dist[~blocked] + self.local_radius]
            bias = bias.masked_fill(blocked, float("-inf"))
            seq = seq + self.attn(normed, normed, normed, attn_mask=bias, need_weights=False)[0]
        elif self.mixing == "conv":
            normed = self.norm1(seq).transpose(1, 2)             # [B*T, d, W]
            mixed = self.key_conv(normed).transpose(1, 2)
            seq = seq + self.key_conv_out(nn.functional.gelu(mixed))
        seq = seq + self.mlp(self.norm2(seq))
        return seq.reshape(B, T, W, d)


class TemporalConvBlock(nn.Module):
    """Temporal block: LN -> pointwise GLU -> depthwise Conv1d along T -> GELU -> pointwise,
    with a residual, applied to each key's sequence with weights shared across keys."""

    def __init__(self, hidden_size: int, kernel_size: int):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"temporal kernel must be odd, got {kernel_size}")
        self.norm = nn.LayerNorm(hidden_size)
        self.pw_in = nn.Linear(hidden_size, 2 * hidden_size)
        self.dwconv = nn.Conv1d(hidden_size, hidden_size, kernel_size,
                                padding=kernel_size // 2, groups=hidden_size)
        self.act = nn.GELU()
        self.pw_out = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, W, d = x.shape
        z = nn.functional.glu(self.pw_in(self.norm(x)), dim=-1)
        z = self.dwconv(z.permute(0, 2, 3, 1).reshape(B * W, d, T))
        z = z.reshape(B, W, d, T).permute(0, 3, 1, 2)
        return x + self.pw_out(self.act(z))


class TemporalAttnBlock(nn.Module):
    """Ablation: self-attention along T per key, with a learned bias per relative offset."""

    def __init__(self, hidden_size: int, num_heads: int, num_frames: int):
        super().__init__()
        self.num_frames = int(num_frames)
        self.norm = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.rel_bias = nn.Parameter(torch.zeros(2 * self.num_frames - 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, W, d = x.shape
        seq = x.permute(0, 2, 1, 3).reshape(B * W, T, d)
        normed = self.norm(seq)
        idx = torch.arange(T, device=x.device)
        bias = self.rel_bias[(idx[None, :] - idx[:, None]) + (self.num_frames - 1)]
        seq = seq + self.attn(normed, normed, normed, attn_mask=bias.to(normed.dtype), need_weights=False)[0]
        return seq.reshape(B, W, T, d).permute(0, 2, 1, 3)


class TaskTemporalHead(nn.Module):
    """Transcription head: depthwise temporal convolution, then a per-position linear layer."""

    def __init__(self, hidden_size: int, kernel_size: int, out_dim: int):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"head kernel must be odd, got {kernel_size}")
        self.dwconv = nn.Conv1d(hidden_size, hidden_size, kernel_size,
                                padding=kernel_size // 2, groups=hidden_size)
        self.act = nn.GELU()
        self.out = nn.Linear(hidden_size, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, K, d = x.shape
        z = self.dwconv(x.permute(0, 2, 3, 1).reshape(B * K, d, T))
        z = z.reshape(B, K, d, T).permute(0, 3, 1, 2)
        return self.out(self.act(z))


class FingerSTHead(nn.Module):
    """Fingering head: [B,T,88,d] -> [B,T,88,classes] with two 5x5 convolutions over
    (time, key) and a 1x1 output layer."""

    def __init__(self, hidden: int, classes: int, mid: int = 192, kernel: int = 5):
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv2d(hidden, mid, kernel, padding=pad), nn.GELU(),
            nn.Conv2d(mid, mid, kernel, padding=pad), nn.GELU(),
            nn.Conv2d(mid, classes, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class PianoLite(nn.Module):
    def __init__(
        self,
        num_frames: int = 25,
        image_size: Sequence[int] = (144, 810),
        patch_size: Sequence[int] = (48, 9),
        num_channels: int = 1,
        hidden_size: int = 384,
        num_attention_heads: int = 6,
        intermediate_size: int = 1536,
        layer_pattern: str = "sstsstsstss",
        temporal_kernel: int = 15,
        temporal_mixing: str = "conv",
        spatial_mixing: str = "local_attention",
        spatial_conv_kernel: int = 5,
        shared_head_kernel: int = 9,
        keep: int = 88,
        tokenizer: str = "key",
        finger_aux_classes: int = 0,
        finger_head_arch: str = "st",
        verbose: bool = True,
    ):
        """layer_pattern uses 's' for a cross-key block and 't' for a temporal block.
        finger_aux_classes = 11 (ten fingers + background) adds the fingering head."""
        super().__init__()
        image_size = _as_2tuple(image_size, "image_size")
        patch_size = _as_2tuple(patch_size, "patch_size")
        self.num_frames = int(num_frames)
        self.keep = int(keep)
        self.num_tasks = len(TASK_ORDER)
        self.hidden_size = int(hidden_size)

        if tokenizer not in {"key", "grid_pool", "grid_linear"}:
            raise ValueError(f"tokenizer must be key|grid_pool|grid_linear, got {tokenizer!r}")
        self.tokenizer_mode = tokenizer
        self.token_to_key = None
        if tokenizer == "key":
            self.tokenizer = KeyTokenizer(image_size, patch_size, num_channels, hidden_size)
        else:
            self.tokenizer = GridTokenizer(image_size, patch_size, num_channels, hidden_size)
            if tokenizer == "grid_linear":       # learned map from grid tokens to the 88 keys
                self.token_to_key = nn.Linear(self.tokenizer.num_width_tokens, self.keep)
        W = self.tokenizer.num_width_tokens
        if tokenizer == "key" and W < self.keep:
            raise ValueError(f"need at least {self.keep} width tokens, got {W}")

        self.key_pos_embed = nn.Parameter(torch.zeros(1, 1, W, hidden_size))
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, self.num_frames, 1, hidden_size))
        nn.init.trunc_normal_(self.key_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.temporal_pos_embed, std=0.02)

        temporal_mixing = str(temporal_mixing).lower()
        if temporal_mixing not in {"conv", "attention"}:
            raise ValueError(f"temporal_mixing must be conv|attention, got {temporal_mixing!r}")
        pattern = layer_pattern.replace(" ", "").lower()
        if not pattern or set(pattern) - {"s", "t"}:
            raise ValueError(f"layer_pattern must be a string of 's'/'t', got {layer_pattern!r}")
        self.layer_pattern = pattern
        blocks = []
        for kind in pattern:
            if kind == "s":
                blocks.append(SpatialBlock(hidden_size, num_attention_heads, intermediate_size,
                                           mixing=spatial_mixing, conv_kernel=int(spatial_conv_kernel)))
            elif temporal_mixing == "attention":
                blocks.append(TemporalAttnBlock(hidden_size, num_attention_heads, self.num_frames))
            else:
                blocks.append(TemporalConvBlock(hidden_size, int(temporal_kernel)))
        self.blocks = nn.ModuleList(blocks)
        self.final_norm = nn.LayerNorm(hidden_size)

        self.shared_head = TaskTemporalHead(
            hidden_size, int(shared_head_kernel),
            out_dim=self.num_tasks * self.keep if tokenizer == "grid_pool" else self.num_tasks)

        self.finger_aux_classes = int(finger_aux_classes)
        if finger_head_arch not in {"linear", "st"}:
            raise ValueError(f"finger_head_arch must be linear|st, got {finger_head_arch!r}")
        self.finger_head = None
        if self.finger_aux_classes > 0:
            self.finger_head = (nn.Linear(hidden_size, self.finger_aux_classes) if finger_head_arch == "linear"
                                else FingerSTHead(hidden_size, self.finger_aux_classes))
        self.last_finger_logits = None     # [B,T,88,classes] of the latest forward, used by the fingering loss

        if verbose:
            total = sum(p.numel() for p in self.parameters())
            print(f"[PianoLite] pattern {pattern} | tokenizer {tokenizer} | cross-key {spatial_mixing} | "
                  f"temporal {temporal_mixing} | frames {self.num_frames} | "
                  f"fingering head {finger_head_arch if self.finger_head is not None else 'none'} | "
                  f"{total / 1e6:.2f} M parameters")

    def _middle_keep(self, x: torch.Tensor) -> torch.Tensor:
        """Drop the padding columns on both sides, keeping the 88 key tokens."""
        W = x.size(2)
        left = (W - self.keep) // 2
        right = W - self.keep - left
        return x[:, :, left:] if right == 0 else x[:, :, left:-right]

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if pixel_values.ndim == 4:
            pixel_values = pixel_values.unsqueeze(2)
        if pixel_values.ndim != 5:
            raise ValueError(f"expected [B,T,C,H,W], got {tuple(pixel_values.shape)}")
        if pixel_values.shape[1] != self.num_frames:
            raise ValueError(f"model was built for num_frames={self.num_frames}, got T={pixel_values.shape[1]}")

        x = self.tokenizer(pixel_values) + self.temporal_pos_embed + self.key_pos_embed
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        if self.tokenizer_mode == "grid_pool":
            x = x.mean(dim=2, keepdim=True)                       # per-frame global pooling
        elif self.tokenizer_mode == "grid_linear":
            x = self.token_to_key(x.transpose(-1, -2)).transpose(-1, -2)
        else:
            x = self._middle_keep(x)                               # [B,T,88,d] key-level features

        self.last_finger_logits = self.finger_head(x) if self.finger_head is not None else None
        logits = self.shared_head(x)                               # [B,T,88,4] (grid_pool: [B,T,1,4*88])
        if self.tokenizer_mode == "grid_pool":
            return logits.reshape(logits.shape[0], logits.shape[1], self.num_tasks, self.keep).contiguous()
        return logits.permute(0, 1, 3, 2).contiguous()             # [B,T,4,88]


def build_model(model_cfg: dict) -> PianoLite:
    """Build from the `model` section of a config."""
    return PianoLite(**(model_cfg.get("kwargs") or {}))
