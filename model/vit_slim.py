"""ViT-Slim小型语言模型."""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .config import ViTSlimConfig
from .vit_blocks import CrossAttention, MLP, MultiheadSelfAttention
from .siglip2_encoder import DropPath


class ViTSlim(nn.Module):
    def __init__(self, config: ViTSlimConfig):
        super().__init__()
        self.config = config
        self.token_embed = nn.Embedding(config.vocab_size, config.embed_dim)
        self.pos_embed = nn.Embedding(config.max_position_embeddings, config.embed_dim)
        self.layers = nn.ModuleList(
            [
                ViTSlimBlock(
                    dim=config.embed_dim,
                    num_heads=config.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    dropout=config.dropout,
                    attn_dropout=config.attn_dropout,
                    drop_path=config.drop_path,
                    enable_cross=config.cross_attn,
                )
                for _ in range(config.depth)
            ]
        )
        self.norm = nn.LayerNorm(config.embed_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        visual_tokens: Optional[torch.Tensor] = None,
        visual_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, list]:
        b, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_embed(input_ids) + self.pos_embed(positions)

        attn_logs = []
        for blk in self.layers:
            x, attn = blk(x, visual_tokens=visual_tokens, visual_mask=visual_mask)
            if attn is not None:
                attn_logs.append(attn)
        x = self.norm(x)
        return x, attn_logs


class ViTSlimBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        attn_dropout: float,
        drop_path: float,
        enable_cross: bool,
    ):
        super().__init__()
        self.enable_cross = enable_cross
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = MultiheadSelfAttention(dim, num_heads, dropout=attn_dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = (
            CrossAttention(dim, num_heads, dropout=attn_dropout) if enable_cross else None
        )
        self.norm3 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(dim, hidden_dim, dropout)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        visual_tokens: Optional[torch.Tensor],
        visual_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, attn_map = self.self_attn(self.norm1(x), need_weights=True)
        x = x + self.drop_path(attn_out)
        cross_map = None
        if self.enable_cross and visual_tokens is not None:
            # 单流跨模态：以文本为query，视觉为kv
            q = self.norm2(x)
            cross_out, cross_map = self.cross_attn(q, visual_tokens, kv_padding_mask=visual_mask, need_weights=True)
            x = x + self.drop_path(cross_out)
        x = x + self.drop_path(self.mlp(self.norm3(x)))
        return x, cross_map if cross_map is not None else attn_map


