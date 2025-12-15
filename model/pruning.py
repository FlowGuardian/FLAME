"""注意力头剪枝与稀疏重建工具."""

from typing import Iterable, Tuple

import torch
import torch.nn as nn


def attention_head_entropy(attn: torch.Tensor) -> torch.Tensor:
    """
    计算注意力头熵值（公式I_h）.
    Args:
        attn: (B, num_heads, seq, seq) 注意力概率
    Returns:
        熵值 (num_heads,)
    """
    # 平均batch与query维度
    attn = attn.clamp(min=1e-6)
    avg = attn.mean(dim=(0, 2))
    entropy = -(avg * torch.log(avg)).sum(dim=-1)
    return entropy


def prune_attention_heads(
    attn_modules: Iterable[nn.MultiheadAttention], importance: torch.Tensor, prune_ratio: float = 0.3
) -> Tuple[int, torch.Tensor]:
    """
    按熵值剪枝低重要性注意力头.
    Args:
        attn_modules: 模型中的MHA层列表
        importance: (num_heads,) 熵值，低者更重要
        prune_ratio: 剪枝比例
    Returns:
        (实际剪枝数, 保留头mask)
    """
    num_heads = importance.numel()
    k = max(1, int(num_heads * prune_ratio))
    # 熵低->重要，熵高->冗余
    _, prune_idx = importance.topk(k, largest=True)
    keep_mask = torch.ones(num_heads, dtype=torch.bool, device=importance.device)
    keep_mask[prune_idx] = False
    for attn in attn_modules:
        _shrink_multihead(attn, keep_mask)
    return k, keep_mask


def _shrink_multihead(attn: nn.MultiheadAttention, keep_mask: torch.Tensor) -> None:
    """压缩MultiheadAttention权重到保留的头."""
    num_heads = attn.num_heads
    head_dim = attn.embed_dim // num_heads
    keep_indices = keep_mask.nonzero(as_tuple=False).squeeze(1)
    if keep_indices.numel() == num_heads:
        return
    def _reshape(w: torch.Tensor):
        return w.view(num_heads, head_dim, -1)[keep_indices].reshape(-1, w.size(-1))
    attn.in_proj_weight.data = _reshape(attn.in_proj_weight.data)
    if attn.in_proj_bias is not None:
        attn.in_proj_bias.data = _reshape(attn.in_proj_bias.data.unsqueeze(-1)).squeeze(-1)
    attn.out_proj.weight.data = attn.out_proj.weight.data.view(-1, num_heads, head_dim)
    attn.out_proj.weight.data = attn.out_proj.weight.data[:, keep_indices].reshape(attn.embed_dim, -1)
    attn.num_heads = keep_indices.numel()
    attn.head_dim = head_dim


def sparse_weight_reconstruction(weight: torch.Tensor, fisher_diag: torch.Tensor, target_sparsity: float) -> torch.Tensor:
    """
    根据Fisher对角近似执行稀疏重建（公式2/3）.
    仅保留影响大的权重，其余置零。
    """
    flat_w = weight.view(-1)
    flat_f = fisher_diag.view(-1)
    k = max(1, int(flat_w.numel() * (1 - target_sparsity)))
    score = flat_w.pow(2) * flat_f
    _, top_idx = score.topk(k)
    mask = torch.zeros_like(flat_w, dtype=torch.bool)
    mask[top_idx] = True
    recovered = torch.zeros_like(flat_w)
    recovered[top_idx] = flat_w[top_idx]
    return recovered.view_as(weight)


