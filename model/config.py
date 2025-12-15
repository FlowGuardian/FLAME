"""配置定义：SigLIP-2视觉编码器与ViT-Slim多模态模型."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class VisualEncoderConfig:
    image_size: int = 224
    patch_size: int = 14
    in_channels: int = 1  # 灰度图像
    embed_dim: int = 256
    proj_dim: int = 256
    depth: int = 6
    num_heads: int = 4
    mlp_ratio: float = 3.0
    shuffle_ratio: int = 2  # 像素洗牌压缩空间分辨率
    dropout: float = 0.0
    attn_dropout: float = 0.0
    drop_path: float = 0.0
    token_keep_ratio: float = 0.7  # 稀疏化投影保留比例


@dataclass
class ViTSlimConfig:
    vocab_size: int = 32000
    max_position_embeddings: int = 1024
    embed_dim: int = 512
    num_heads: int = 8
    depth: int = 12
    mlp_ratio: float = 3.0
    dropout: float = 0.0
    attn_dropout: float = 0.0
    drop_path: float = 0.0
    cross_attn: bool = True  # 允许跨模态注意力


@dataclass
class MultimodalConfig:
    visual: VisualEncoderConfig = VisualEncoderConfig()
    text: ViTSlimConfig = ViTSlimConfig()
    projector_dim: Optional[int] = None  # 若提供则对视觉token进行线性映射
    max_total_tokens: int = 1024  # 约束总token长度
    lambda_reg: float = 1e-3  # 用于稀疏重建的正则权重


