"""FLAME-RL模型训练脚本.

使用OpenRLHF进行强化学习训练，适配多模态模型。
"""

import argparse
import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

# 导入OpenRLHF组件
from openrlhf.utils import get_strategy, get_tokenizer
from openrlhf.trainer.ppo_trainer import BasePPOTrainer
from openrlhf.models import Actor

# 导入FLAME模型
from model import MultimodalViTSlim, MultimodalConfig

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MultimodalMalwareDataset(Dataset):
    """多模态恶意软件检测数据集."""

    def __init__(
        self,
        multimodal_dir: str,
        max_samples: Optional[int] = None,
    ):
        """
        Args:
            multimodal_dir: 多模态特征目录
            max_samples: 最大样本数
        """
        self.multimodal_dir = Path(multimodal_dir)
        self.samples = []
        
        # 加载所有多模态特征文件
        for json_file in sorted(self.multimodal_dir.glob("multimodal_*.json")):
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    sample_id = data.get("sample_id", json_file.stem)
                    image_file = self.multimodal_dir / f"image_{sample_id}.npy"
                    
                    if image_file.exists():
                        self.samples.append({
                            "sample_id": sample_id,
                            "image_file": str(image_file),
                            "entropy": data.get("entropy", 0.0),
                            "sample_type": data.get("sample_type", "unknown"),
                        })
            except Exception as e:
                logger.warning(f"加载样本失败 {json_file}: {e}")
        
        if max_samples:
            self.samples = self.samples[:max_samples]
        
        logger.info(f"加载了 {len(self.samples)} 个样本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 加载图像
        image = np.load(sample["image_file"])
        if image.ndim == 2:
            image = image[np.newaxis, :, :]  # (1, H, W)
        
        # 归一化
        image = image.astype(np.float32) / 255.0
        
        # 标签
        label = 1 if sample["sample_type"] == "malicious" else 0
        
        return {
            "image": torch.from_numpy(image),
            "entropy": torch.tensor(sample["entropy"], dtype=torch.float32),
            "label": torch.tensor(label, dtype=torch.long),
            "sample_id": sample["sample_id"],
        }


class MultimodalActor(Actor):
    """适配多模态模型的Actor."""

    def __init__(
        self,
        pretrain: Optional[str] = None,
        multimodal_config: Optional[MultimodalConfig] = None,
        **kwargs,
    ):
        """
        Args:
            pretrain: 预训练模型路径（如果使用）
            multimodal_config: 多模态模型配置
            **kwargs: Actor的其他参数
        """
        # 如果提供了pretrain，使用标准Actor初始化
        if pretrain:
            super().__init__(pretrain=pretrain, **kwargs)
            # 替换模型为多模态模型
            multimodal_config = multimodal_config or MultimodalConfig()
            self.model = MultimodalViTSlim(multimodal_config)
        else:
            # 直接使用多模态模型
            multimodal_config = multimodal_config or MultimodalConfig()
            self.model = MultimodalViTSlim(multimodal_config)
            # 初始化必要的属性
            self.config = multimodal_config.text
            self.temperature = kwargs.get("temperature", 1.0)

    def forward(
        self,
        images: torch.Tensor,
        entropy_values: Optional[torch.Tensor] = None,
        return_output: bool = False,
        **kwargs,
    ):
        """
        前向传播.
        
        Args:
            images: 图像tensor (B, C, H, W)
            entropy_values: 熵值tensor (B,)
            return_output: 是否返回完整输出
            **kwargs: 其他参数
        """
        # 创建文本输入（使用熵值）
        batch_size = images.shape[0]
        device = images.device
        
        # 简化的文本输入（实际应用中需要使用tokenizer）
        input_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
        
        # 多模态模型前向传播
        hidden_states, logs = self.model(
            input_ids=input_ids,
            images=images,
        )
        
        # 生成logits（用于分类）
        # 这里简化处理，实际应用中需要添加分类头
        logits = hidden_states.mean(dim=1)  # (B, hidden_dim)
        
        # 添加分类头（如果不存在）
        if not hasattr(self.model, "classifier"):
            self.model.classifier = torch.nn.Linear(
                logits.shape[-1],
                2,  # 二分类：恶意/良性
            ).to(device)
        
        logits = self.model.classifier(logits)  # (B, 2)
        
        if return_output:
            return {
                "logits": logits,
                "hidden_states": hidden_states,
                **logs,
            }
        return logits


def train(
    args,
    multimodal_dir: str,
    output_dir: str,
):
    """
    训练函数.
    
    Args:
        args: 训练参数
        multimodal_dir: 多模态特征目录
        output_dir: 输出目录
    """
    logger.info("=" * 60)
    logger.info("FLAME-RL训练开始")
    logger.info("=" * 60)
    
    # 配置策略
    strategy = get_strategy(args)
    strategy.setup_distributed()
    
    # 创建数据集
    train_dataset = MultimodalMalwareDataset(
        multimodal_dir=multimodal_dir,
        max_samples=args.max_samples,
    )
    
    # 创建数据加载器
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    
    # 配置模型
    multimodal_config = MultimodalConfig()
    
    if args.pretrain:
        # 使用预训练模型
        model = MultimodalActor(
            pretrain=args.pretrain,
            multimodal_config=multimodal_config,
            attn_implementation=args.attn_implementation,
            bf16=args.bf16,
            load_in_4bit=args.load_in_4bit,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            target_modules=args.target_modules,
            lora_dropout=args.lora_dropout,
            ds_config=strategy.get_ds_train_config(is_actor=True),
            packing_samples=args.packing_samples,
        )
    else:
        # 从头训练
        model = MultimodalActor(
            multimodal_config=multimodal_config,
            attn_implementation=args.attn_implementation,
            bf16=args.bf16,
            ds_config=strategy.get_ds_train_config(is_actor=True),
        )
    
    strategy.print(model)
    
    # 配置优化器
    optim = strategy.create_optimizer(
        model,
        lr=args.actor_learning_rate,
        betas=args.adam_betas,
        weight_decay=args.l2,
    )
    
    # 配置学习率调度器
    from transformers import get_scheduler
    num_training_steps = len(train_dataloader) * args.max_epochs
    scheduler = get_scheduler(
        name=args.lr_scheduler,
        optimizer=optim,
        num_warmup_steps=int(num_training_steps * args.lr_warmup_ratio),
        num_training_steps=num_training_steps,
    )
    
    # 准备模型和优化器
    (model, optim, scheduler) = strategy.prepare((model, optim, scheduler))
    
    # 训练循环
    model.train()
    global_step = 0
    
    for epoch in range(args.max_epochs):
        logger.info(f"Epoch {epoch + 1}/{args.max_epochs}")
        
        for batch_idx, batch in enumerate(train_dataloader):
            # 移动数据到设备
            images = batch["image"].to(strategy.device)
            labels = batch["label"].to(strategy.device)
            entropy_values = batch["entropy"].to(strategy.device)
            
            # 前向传播
            outputs = model(
                images=images,
                entropy_values=entropy_values,
                return_output=True,
            )
            
            logits = outputs["logits"]
            
            # 计算损失
            loss_fn = torch.nn.CrossEntropyLoss()
            loss = loss_fn(logits, labels)
            
            # 反向传播
            strategy.backward(loss)
            strategy.step(optim, scheduler)
            
            global_step += 1
            
            # 日志记录
            if global_step % args.logging_steps == 0:
                accuracy = (logits.argmax(dim=1) == labels).float().mean()
                logger.info(
                    f"Step {global_step}: Loss={loss.item():.4f}, "
                    f"Accuracy={accuracy.item():.4f}"
                )
            
            # 保存检查点
            if global_step % args.save_steps == 0:
                strategy.save_model(model, None, output_dir)
                logger.info(f"检查点已保存: {output_dir}")
    
    # 最终保存
    strategy.save_model(model, None, output_dir)
    logger.info("训练完成")


def main():
    parser = argparse.ArgumentParser(description="FLAME-RL模型训练脚本")
    
    # 数据配置
    parser.add_argument("--multimodal_dir", type=str, required=True, help="多模态特征目录")
    parser.add_argument("--output_dir", type=str, default="./ckpt/flame_rl", help="输出目录")
    parser.add_argument("--max_samples", type=int, default=None, help="最大样本数")
    
    # 模型配置
    parser.add_argument("--pretrain", type=str, default=None, help="预训练模型路径")
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2", help="注意力实现")
    parser.add_argument("--bf16", action="store_true", default=False, help="使用bfloat16")
    parser.add_argument("--load_in_4bit", action="store_true", default=False, help="4位量化")
    
    # LoRA配置
    parser.add_argument("--lora_rank", type=int, default=0, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--target_modules", type=str, nargs="*", default="all-linear", help="LoRA目标模块")
    parser.add_argument("--lora_dropout", type=float, default=0, help="LoRA dropout")
    
    # 训练配置
    parser.add_argument("--train_batch_size", type=int, default=8, help="训练批次大小")
    parser.add_argument("--max_epochs", type=int, default=10, help="最大训练轮数")
    parser.add_argument("--actor_learning_rate", type=float, default=1e-5, help="Actor学习率")
    parser.add_argument("--l2", type=float, default=0.01, help="权重衰减")
    parser.add_argument("--adam_betas", type=float, nargs=2, default=(0.9, 0.95), help="Adam betas")
    parser.add_argument("--lr_scheduler", type=str, default="cosine", help="学习率调度器")
    parser.add_argument("--lr_warmup_ratio", type=float, default=0.03, help="学习率预热比例")
    
    # 日志和保存配置
    parser.add_argument("--logging_steps", type=int, default=10, help="日志记录步数")
    parser.add_argument("--save_steps", type=int, default=100, help="保存检查点步数")
    
    # DeepSpeed配置
    parser.add_argument("--local_rank", type=int, default=-1, help="本地rank")
    parser.add_argument("--zero_stage", type=int, default=2, help="DeepSpeed ZeRO stage")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=False, help="梯度检查点")
    parser.add_argument("--packing_samples", action="store_true", default=False, help="打包样本")
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 开始训练
    train(args, args.multimodal_dir, args.output_dir)


if __name__ == "__main__":
    main()


