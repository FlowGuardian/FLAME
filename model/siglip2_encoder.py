"""轻量化SigLIP-2视觉编码器实现."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import VisualEncoderConfig
from .vit_blocks import MLP, MultiheadSelfAttention


def _space_to_depth(x: torch.Tensor, ratio: int) -> torch.Tensor:
    """像素洗牌，将H*W压缩到通道维."""
    if ratio <= 1:
        return x
    return nn.PixelUnshuffle(ratio)(x)


def _dynamic_split(x: torch.Tensor, num_grids: int = 2):
    """动态切分高分辨率图像，保留全局缩略."""
    b, c, h, w = x.shape
    thumbnail = F.adaptive_avg_pool2d(x, (h // num_grids, w // num_grids))
    splits = [thumbnail]
    gh, gw = h // num_grids, w // num_grids
    for i in range(num_grids):
        for j in range(num_grids):
            splits.append(x[:, :, i * gh : (i + 1) * gh, j * gw : (j + 1) * gw])
    return splits


class SigLIP2VisualEncoder(nn.Module):
    """Sigmoid对比学习风格的轻量视觉编码器."""

    def __init__(self, config: VisualEncoderConfig):
        super().__init__()
        self.config = config
        self.space2depth = lambda x: _space_to_depth(x, config.shuffle_ratio)
        s2d_factor = config.shuffle_ratio * config.shuffle_ratio
        in_channels = config.in_channels * s2d_factor

        patch_dim = in_channels * config.patch_size * config.patch_size
        self.patch_embed = nn.Linear(patch_dim, config.embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        self.pos_embed = None  # 延迟生成以适配不同token数

        encoder_layers = []
        for _ in range(config.depth):
            encoder_layers.append(
                TransformerBlock(
                    dim=config.embed_dim,
                    num_heads=config.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    dropout=config.dropout,
                    attn_dropout=config.attn_dropout,
                    drop_path=config.drop_path,
                )
            )
        self.blocks = nn.ModuleList(encoder_layers)
        self.norm = nn.LayerNorm(config.embed_dim)
        self.proj = nn.Linear(config.embed_dim, config.proj_dim, bias=False)

    def _build_pos_embed(self, token_count: int, device: torch.device) -> torch.Tensor:
        if self.pos_embed is None or self.pos_embed.shape[1] != token_count + 1:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, token_count + 1, self.config.embed_dim, device=device)
            )
        return self.pos_embed

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            images: (B, C=1, H, W)
        Returns:
            visual_tokens: (B, T, proj_dim)
            attn_maps: list of attention maps for剪枝评估
        """
        b = images.size(0)
        x = self.space2depth(images)
        splits = _dynamic_split(x)
        tokens_list = []
        for split in splits:
            tokens_list.append(self._patchify(split))
        x = torch.cat(tokens_list, dim=1)  # (B, total_patches, dim)
        cls = self.cls_token.expand(b, -1, -1)
        pos = self._build_pos_embed(x.size(1), device=x.device)
        x = torch.cat([cls, x], dim=1) + pos

        attn_maps = []
        for blk in self.blocks:
            x, attn = blk(x, return_attn=True)
            attn_maps.append(attn)
        x = self.norm(x)
        tokens = self.proj(x)
        tokens, keep_mask = self._sparsify(tokens, keep_ratio=self.config.token_keep_ratio)
        return tokens, torch.stack(attn_maps) * keep_mask.mean().clamp(min=1e-6)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        ph = pw = self.config.patch_size
        x = x.unfold(2, ph, ph).unfold(3, pw, pw)  # (B, C, H/ph, W/pw, ph, pw)
        x = x.contiguous().view(b, c, -1, ph, pw).permute(0, 2, 1, 3, 4)
        x = x.flatten(3)  # (B, num_patches, patch_dim)
        return self.patch_embed(x)

    def _sparsify(self, tokens: torch.Tensor, keep_ratio: float) -> Tuple[torch.Tensor, torch.Tensor]:
        if keep_ratio >= 1.0:
            return tokens, torch.ones_like(tokens[..., 0])
        scores = tokens.norm(dim=-1)
        k = max(1, int(scores.size(1) * keep_ratio))
        topk = scores.topk(k, dim=1)
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask.scatter_(dim=1, index=topk.indices, value=True)
        tokens = tokens * mask.unsqueeze(-1)
        return tokens, mask


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        attn_dropout: float,
        drop_path: float,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiheadSelfAttention(
            dim=dim, num_heads=num_heads, dropout=attn_dropout
        )
        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(dim, hidden_dim, dropout)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        attn_out, attn_map = self.attn(self.norm1(x), need_weights=True)
        x = x + self.drop_path(attn_out)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        if return_attn:
            return x, attn_map
        return x


class DropPath(nn.Module):
    """Stochastic depth."""

    def __init__(self, drop_prob: float):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.size(0),) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor

