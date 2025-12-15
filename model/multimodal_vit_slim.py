"""SigLIP-2 + ViT-Slim多模态小模型."""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .config import MultimodalConfig
from .siglip2_encoder import SigLIP2VisualEncoder
from .vit_slim import ViTSlim


class MultimodalViTSlim(nn.Module):
    def __init__(self, config: Optional[MultimodalConfig] = None):
        super().__init__()
        self.config = config or MultimodalConfig()
        self.visual = SigLIP2VisualEncoder(self.config.visual)
        self.text = ViTSlim(self.config.text)
        proj_dim = self.config.projector_dim or self.config.text.embed_dim
        self.visual_projector = nn.Linear(self.config.visual.proj_dim, proj_dim)
        self.gate = nn.Parameter(torch.tensor(1.0))  # 控制视觉token强度

    def forward(
        self,
        input_ids: torch.Tensor,
        images: Optional[torch.Tensor] = None,
        visual_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        visual_tokens, visual_attn = (None, None)
        logs = {}
        if images is not None:
            visual_tokens, visual_attn = self.visual(images)
            visual_tokens = self.visual_projector(visual_tokens) * self.gate.tanh()
            logs["visual_attn"] = visual_attn
            # 对齐总token长度限制
            visual_tokens, visual_mask = self._truncate_visual(visual_tokens, visual_mask)
        text_hidden, text_attn = self.text(
            input_ids=input_ids, visual_tokens=visual_tokens, visual_mask=visual_mask
        )
        logs["text_attn"] = text_attn
        return text_hidden, logs

    def _truncate_visual(
        self, visual_tokens: torch.Tensor, visual_mask: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        max_tokens = self.config.max_total_tokens
        # 输入长度限制：总tokens<=1024
        if visual_tokens is None:
            return None, visual_mask
        b, t, _ = visual_tokens.shape
        spare = max_tokens
        if t > spare:
            visual_tokens = visual_tokens[:, :spare]
            if visual_mask is not None:
                visual_mask = visual_mask[:, :spare]
        return visual_tokens, visual_mask


