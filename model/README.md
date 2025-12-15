## 轻量化多模态小语言模型（SigLIP-2 + ViT-Slim）

- `SigLIP2VisualEncoder`：对灰度二进制熵图/内存行为图像执行像素洗牌与动态切分，提取紧凑视觉 token，并通过稀疏投影控制token数量。
- `ViTSlim`：剪枝后的精简Transformer，小型词嵌入与跨模态注意力实现文本-视觉融合，总长度控制在`max_position_embeddings`。
- `MultimodalViTSlim`：将视觉token映射到文本嵌入空间后送入单流跨模态注意力，便于在边缘设备部署。
- `pruning.py`：实现注意力头熵度量、重要性剪枝以及基于Fisher对角近似的稀疏重建，覆盖公式中熵评估、稀疏约束与重建目标。

快速使用示例：

```python
import torch
from model import MultimodalViTSlim, MultimodalConfig

cfg = MultimodalConfig()
model = MultimodalViTSlim(cfg)
images = torch.randn(2, 1, 224, 224)  # 灰度图
input_ids = torch.randint(0, cfg.text.vocab_size, (2, 128))

hidden, logs = model(input_ids=input_ids, images=images)
```


