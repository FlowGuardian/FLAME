"""基础Transformer块，供SigLIP-2与ViT-Slim复用."""

from typing import Optional, Tuple

import torch
import torch.nn as nn


class MultiheadSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )

    def forward(
        self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None, need_weights: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out, attn = self.attn(x, x, x, key_padding_mask=key_padding_mask, need_weights=need_weights)
        return out, attn if need_weights else None


class CrossAttention(nn.Module):
    """单流跨模态注意力."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out, attn = self.attn(q, kv, kv, key_padding_mask=kv_padding_mask, need_weights=need_weights)
        return out, attn if need_weights else None


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


