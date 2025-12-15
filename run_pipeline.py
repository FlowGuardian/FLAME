"""FLAME-RL完整流程运行脚本.

整合feature_extract -> multimodal_behavior_construction -> model的完整流程。
"""

import argparse
import json
import os
import logging
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
import torch
from tqdm import tqdm

# 导入各个模块
from feature_extract import FilelessMalwareFeatureExtractor
from multi_modal_behavior_construction import MultimodalBehaviorBuilder
from model import MultimodalViTSlim, MultimodalConfig

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FLAMEPipeline:
    """FLAME-RL完整流程管道."""

    def __init__(
        self,
        # 目录配置
        sample_dir: str = "./samples",
        vm_dir: str = "./vms",
        dump_dir: str = "./memory_dumps",
        feature_extract_dir: str = "./extracted_features",
        multimodal_dir: str = "./multimodal_features",
        output_dir: str = "./pipeline_output",
        # 特征提取配置
        vm_profile: str = "Win7SP1x64",
        volatility_profile: str = "Win7SP1x64",
        # 多模态构建配置
        image_height: Optional[int] = None,
        image_width: Optional[int] = None,
        auto_image_size: bool = True,
        # 模型配置
        model_config: Optional[MultimodalConfig] = None,
    ):
        """
        初始化FLAME-RL管道.
        
        Args:
            sample_dir: 样本存储目录
            vm_dir: 虚拟机存储目录
            dump_dir: 内存转储存储目录
            feature_extract_dir: 特征提取输出目录
            multimodal_dir: 多模态特征输出目录
            output_dir: 最终输出目录
            vm_profile: 虚拟机配置文件
            volatility_profile: Volatility配置文件
            image_height: 图像高度
            image_width: 图像宽度
            auto_image_size: 自动计算图像尺寸
            model_config: 模型配置
        """
        # 创建输出目录
        self.multimodal_dir = Path(multimodal_dir)
        self.multimodal_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化各个组件
        logger.info("初始化特征提取器...")
        self.feature_extractor = FilelessMalwareFeatureExtractor(
            sample_dir=sample_dir,
            vm_dir=vm_dir,
            dump_dir=dump_dir,
            output_dir=feature_extract_dir,
            vm_profile=vm_profile,
            volatility_profile=volatility_profile,
        )
        
        logger.info("初始化多模态构建器...")
        self.multimodal_builder = MultimodalBehaviorBuilder(
            image_height=image_height,
            image_width=image_width,
            auto_image_size=auto_image_size,
        )
        
        logger.info("初始化多模态模型...")
        self.model_config = model_config or MultimodalConfig()
        self.model = MultimodalViTSlim(self.model_config)
        self.model.eval()  # 设置为评估模式
        
        logger.info("FLAME-RL管道初始化完成")

    def extract_features(
        self,
        malicious_dir: Optional[str] = None,
        benign_dir: Optional[str] = None,
        vm_name: str = "Windows7_VM",
        execution_time: int = 30,
        max_samples: Optional[int] = None,
    ) -> List[Dict]:
        """
        步骤1: 提取特征.
        
        Args:
            malicious_dir: 恶意软件目录
            benign_dir: 良性软件目录
            vm_name: 虚拟机名称
            execution_time: 执行时间（秒）
            max_samples: 最大样本数
            
        Returns:
            features_list: 特征列表
        """
        logger.info("=" * 60)
        logger.info("步骤1: 特征提取")
        logger.info("=" * 60)
        
        # 收集样本
        malicious_samples, benign_samples = self.feature_extractor.collect_samples(
            malicious_dir=malicious_dir,
            benign_dir=benign_dir,
        )
        
        # 限制样本数
        all_samples = malicious_samples + benign_samples
        if max_samples:
            all_samples = all_samples[:max_samples]
        
        logger.info(f"准备处理 {len(all_samples)} 个样本")
        
        # 处理样本
        features_list = self.feature_extractor.process_batch_samples(
            samples=all_samples,
            vm_name=vm_name,
            execution_time=execution_time,
        )
        
        logger.info(f"特征提取完成: {len(features_list)} 个样本")
        return features_list

    def build_multimodal_features(
        self,
        features_list: List[Dict],
    ) -> List[Dict]:
        """
        步骤2: 构建多模态特征.
        
        Args:
            features_list: 特征列表
            
        Returns:
            multimodal_features_list: 多模态特征列表
        """
        logger.info("=" * 60)
        logger.info("步骤2: 多模态特征构建")
        logger.info("=" * 60)
        
        multimodal_features_list = []
        
        for i, features in enumerate(tqdm(features_list, desc="构建多模态特征")):
            try:
                # 读取二进制数据
                sample_id = features.get("sample_id", f"sample_{i}")
                binary_file = features.get("dump_file", "").replace(".raw", "_features.json")
                binary_file = binary_file.replace("_features.json", ".bin")
                binary_file = Path(self.feature_extractor.output_dir) / f"binary_{sample_id}.bin"
                
                if not binary_file.exists():
                    logger.warning(f"二进制文件不存在: {binary_file}")
                    continue
                
                # 读取二进制数据
                with open(binary_file, "rb") as f:
                    binary_data = np.frombuffer(f.read(), dtype=np.uint8)
                
                # 构建多模态特征
                multimodal_features = self.multimodal_builder.build_multimodal_features(
                    binary_data,
                    apply_lle=True,
                    apply_morphology=True,
                    calculate_entropy=True,
                )
                
                # 添加元数据
                multimodal_features["sample_id"] = sample_id
                multimodal_features["sample_type"] = features.get("sample_type", "unknown")
                
                # 保存多模态特征
                output_file = self.multimodal_dir / f"multimodal_{sample_id}.json"
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump({
                        "sample_id": multimodal_features["sample_id"],
                        "sample_type": multimodal_features["sample_type"],
                        "image_shape": multimodal_features["image_shape"],
                        "entropy": float(multimodal_features["entropy"]) if multimodal_features["entropy"] else None,
                        "gray_image_shape": multimodal_features["gray_image"].shape if multimodal_features.get("gray_image") is not None else None,
                    }, f, indent=2, ensure_ascii=False)
                
                # 保存灰度图像（用于模型输入）
                if multimodal_features.get("gray_image_processed") is not None:
                    image_file = self.multimodal_dir / f"image_{sample_id}.npy"
                    np.save(image_file, multimodal_features["gray_image_processed"])
                    multimodal_features["image_file"] = str(image_file)
                
                multimodal_features_list.append(multimodal_features)
                
            except Exception as e:
                logger.error(f"构建多模态特征失败 {sample_id}: {e}")
                continue
        
        logger.info(f"多模态特征构建完成: {len(multimodal_features_list)} 个样本")
        return multimodal_features_list

    def prepare_model_inputs(
        self,
        multimodal_features_list: List[Dict],
        max_samples: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        步骤3: 准备模型输入.
        
        Args:
            multimodal_features_list: 多模态特征列表
            max_samples: 最大样本数
            
        Returns:
            model_inputs: 模型输入字典
        """
        logger.info("=" * 60)
        logger.info("步骤3: 准备模型输入")
        logger.info("=" * 60)
        
        if max_samples:
            multimodal_features_list = multimodal_features_list[:max_samples]
        
        images_list = []
        entropy_list = []
        labels_list = []
        
        for features in tqdm(multimodal_features_list, desc="准备模型输入"):
            try:
                # 加载图像
                if features.get("image_file"):
                    image = np.load(features["image_file"])
                elif features.get("gray_image_processed") is not None:
                    image = features["gray_image_processed"]
                else:
                    continue
                
                # 转换为tensor格式 (1, H, W) -> (1, 1, H, W)
                if image.ndim == 2:
                    image = image[np.newaxis, np.newaxis, :, :]
                elif image.ndim == 3:
                    image = image[np.newaxis, :, :, :]
                
                # 归一化到[0, 1]
                image = image.astype(np.float32) / 255.0
                
                images_list.append(torch.from_numpy(image))
                
                # 熵值
                entropy = features.get("entropy", 0.0)
                if entropy is None:
                    entropy = 0.0
                entropy_list.append(entropy)
                
                # 标签（恶意=1，良性=0）
                sample_type = features.get("sample_type", "unknown")
                label = 1 if sample_type == "malicious" else 0
                labels_list.append(label)
                
            except Exception as e:
                logger.error(f"准备模型输入失败: {e}")
                continue
        
        if not images_list:
            logger.error("没有有效的图像数据")
            return {}
        
        # 堆叠为batch
        images_tensor = torch.cat(images_list, dim=0)
        entropy_tensor = torch.tensor(entropy_list, dtype=torch.float32)
        labels_tensor = torch.tensor(labels_list, dtype=torch.long)
        
        # 创建文本输入（使用熵值作为文本特征）
        # 这里简化处理，实际应用中可能需要更复杂的文本编码
        text_inputs = entropy_tensor.unsqueeze(1)  # (batch_size, 1)
        
        model_inputs = {
            "images": images_tensor,
            "entropy_values": entropy_tensor,
            "labels": labels_tensor,
            "text_inputs": text_inputs,
        }
        
        logger.info(f"模型输入准备完成: {len(images_list)} 个样本")
        logger.info(f"图像形状: {images_tensor.shape}")
        logger.info(f"熵值形状: {entropy_tensor.shape}")
        
        return model_inputs

    def run_inference(
        self,
        model_inputs: Dict[str, torch.Tensor],
        device: str = "cpu",
    ) -> Dict[str, torch.Tensor]:
        """
        步骤4: 运行模型推理.
        
        Args:
            model_inputs: 模型输入
            device: 设备（'cpu' 或 'cuda'）
            
        Returns:
            outputs: 模型输出
        """
        logger.info("=" * 60)
        logger.info("步骤4: 模型推理")
        logger.info("=" * 60)
        
        if not model_inputs:
            logger.error("模型输入为空")
            return {}
        
        # 移动模型和输入到设备
        self.model = self.model.to(device)
        images = model_inputs["images"].to(device)
        
        # 创建文本输入ID（简化处理）
        # 实际应用中需要使用tokenizer
        batch_size = images.shape[0]
        input_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
        
        with torch.no_grad():
            outputs, logs = self.model(
                input_ids=input_ids,
                images=images,
            )
        
        # 提取输出
        predictions = {
            "hidden_states": outputs,
            "labels": model_inputs["labels"].to(device),
            "entropy_values": model_inputs["entropy_values"].to(device),
        }
        
        logger.info(f"推理完成: {outputs.shape}")
        return predictions

    def save_results(
        self,
        predictions: Dict[str, torch.Tensor],
        multimodal_features_list: List[Dict],
    ):
        """
        步骤5: 保存结果.
        
        Args:
            predictions: 预测结果
            multimodal_features_list: 多模态特征列表
        """
        logger.info("=" * 60)
        logger.info("步骤5: 保存结果")
        logger.info("=" * 60)
        
        # 保存预测结果
        results_file = self.output_dir / "predictions.pt"
        torch.save(predictions, results_file)
        logger.info(f"预测结果已保存: {results_file}")
        
        # 保存统计信息
        stats = {
            "total_samples": len(multimodal_features_list),
            "predictions_shape": list(predictions["hidden_states"].shape),
            "labels_distribution": {
                "malicious": int((predictions["labels"] == 1).sum().item()),
                "benign": int((predictions["labels"] == 0).sum().item()),
            },
        }
        
        stats_file = self.output_dir / "statistics.json"
        with open(stats_file, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        logger.info(f"统计信息已保存: {stats_file}")

    def run_full_pipeline(
        self,
        malicious_dir: Optional[str] = None,
        benign_dir: Optional[str] = None,
        vm_name: str = "Windows7_VM",
        execution_time: int = 30,
        max_samples: Optional[int] = None,
        device: str = "cpu",
        skip_extraction: bool = False,
    ):
        """
        运行完整流程.
        
        Args:
            malicious_dir: 恶意软件目录
            benign_dir: 良性软件目录
            vm_name: 虚拟机名称
            execution_time: 执行时间（秒）
            max_samples: 最大样本数
            device: 设备
            skip_extraction: 跳过特征提取步骤（使用已有特征）
        """
        logger.info("=" * 60)
        logger.info("FLAME-RL完整流程开始")
        logger.info("=" * 60)
        
        # 步骤1: 特征提取
        if not skip_extraction:
            features_list = self.extract_features(
                malicious_dir=malicious_dir,
                benign_dir=benign_dir,
                vm_name=vm_name,
                execution_time=execution_time,
                max_samples=max_samples,
            )
        else:
            # 加载已有特征
            logger.info("跳过特征提取，加载已有特征...")
            features_list = []
            feature_dir = Path(self.feature_extractor.output_dir)
            for json_file in feature_dir.glob("features_*.json"):
                with open(json_file, "r", encoding="utf-8") as f:
                    features_list.append(json.load(f))
            logger.info(f"加载了 {len(features_list)} 个特征文件")
        
        if not features_list:
            logger.error("没有可用的特征数据")
            return
        
        # 步骤2: 构建多模态特征
        multimodal_features_list = self.build_multimodal_features(features_list)
        
        if not multimodal_features_list:
            logger.error("没有可用的多模态特征")
            return
        
        # 步骤3: 准备模型输入
        model_inputs = self.prepare_model_inputs(multimodal_features_list, max_samples=max_samples)
        
        if not model_inputs:
            logger.error("模型输入准备失败")
            return
        
        # 步骤4: 运行模型推理
        predictions = self.run_inference(model_inputs, device=device)
        
        if not predictions:
            logger.error("模型推理失败")
            return
        
        # 步骤5: 保存结果
        self.save_results(predictions, multimodal_features_list)
        
        logger.info("=" * 60)
        logger.info("FLAME-RL完整流程完成")
        logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="FLAME-RL完整流程运行脚本")
    
    # 目录配置
    parser.add_argument("--sample_dir", type=str, default="./samples", help="样本存储目录")
    parser.add_argument("--vm_dir", type=str, default="./vms", help="虚拟机存储目录")
    parser.add_argument("--dump_dir", type=str, default="./memory_dumps", help="内存转储存储目录")
    parser.add_argument("--feature_extract_dir", type=str, default="./extracted_features", help="特征提取输出目录")
    parser.add_argument("--multimodal_dir", type=str, default="./multimodal_features", help="多模态特征输出目录")
    parser.add_argument("--output_dir", type=str, default="./pipeline_output", help="最终输出目录")
    
    # 特征提取配置
    parser.add_argument("--malicious_dir", type=str, default=None, help="恶意软件目录")
    parser.add_argument("--benign_dir", type=str, default=None, help="良性软件目录")
    parser.add_argument("--vm_name", type=str, default="Windows7_VM", help="虚拟机名称")
    parser.add_argument("--execution_time", type=int, default=30, help="样本执行时间（秒）")
    parser.add_argument("--max_samples", type=int, default=None, help="最大样本数")
    parser.add_argument("--skip_extraction", action="store_true", help="跳过特征提取步骤")
    
    # 多模态配置
    parser.add_argument("--image_height", type=int, default=None, help="图像高度")
    parser.add_argument("--image_width", type=int, default=None, help="图像宽度")
    parser.add_argument("--auto_image_size", action="store_true", default=True, help="自动计算图像尺寸")
    
    # 设备配置
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="设备")
    
    args = parser.parse_args()
    
    # 创建管道
    pipeline = FLAMEPipeline(
        sample_dir=args.sample_dir,
        vm_dir=args.vm_dir,
        dump_dir=args.dump_dir,
        feature_extract_dir=args.feature_extract_dir,
        multimodal_dir=args.multimodal_dir,
        output_dir=args.output_dir,
    )
    
    # 运行完整流程
    pipeline.run_full_pipeline(
        malicious_dir=args.malicious_dir,
        benign_dir=args.benign_dir,
        vm_name=args.vm_name,
        execution_time=args.execution_time,
        max_samples=args.max_samples,
        device=args.device,
        skip_extraction=args.skip_extraction,
    )


if __name__ == "__main__":
    main()


