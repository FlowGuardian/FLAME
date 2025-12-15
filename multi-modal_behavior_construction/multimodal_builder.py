"""多模态行为数据构建主流程.

整合B2M映射、LLE降维、形态学处理和熵值计算，构建完整的多模态特征。
"""

import numpy as np
from typing import Optional, Tuple, Dict, List
from .b2m_mapping import B2MMapper
from .lle_reduction import LLEReducer
from .morphology import MorphologyProcessor
from .entropy_calc import BinaryEntropyCalculator


class MultimodalBehaviorBuilder:
    """多模态行为数据构建器.
    
    完整的处理流程：
    1. 二进制数据预处理（解压缩、反编译等）
    2. B2M映射：二进制 -> 灰度图像
    3. LLE降维：高维图像 -> 低维表示
    4. 形态学处理：增强图像可读性
    5. 熵值计算：提取二进制熵值特征
    """

    def __init__(
        self,
        # B2M参数
        image_height: Optional[int] = None,
        image_width: Optional[int] = None,
        auto_image_size: bool = True,
        # LLE参数
        lle_n_neighbors: int = 12,
        lle_n_components: int = 2,
        lle_reg: float = 1e-3,
        # 形态学参数
        morphology_structure_size: int = 3,
        morphology_iterations: int = 1,
        morphology_operation: str = "opening",
        # 熵值计算参数
        entropy_context_length: int = 8,
        entropy_smoothing: float = 1e-10,
    ):
        """
        Args:
            image_height: B2M映射的目标图像高度
            image_width: B2M映射的目标图像宽度
            auto_image_size: 自动计算图像尺寸
            lle_n_neighbors: LLE的最近邻数量
            lle_n_components: LLE降维后的维度
            lle_reg: LLE正则化系数
            morphology_structure_size: 形态学结构元素大小
            morphology_iterations: 形态学操作迭代次数
            morphology_operation: 形态学操作类型（'opening', 'closing', 'erode', 'dilate'）
            entropy_context_length: 熵值计算的上下文长度
            entropy_smoothing: 熵值计算的平滑系数
        """
        # 初始化各个组件
        self.b2m_mapper = B2MMapper(
            target_height=image_height,
            target_width=image_width,
            auto_size=auto_image_size,
        )
        
        self.lle_reducer = LLEReducer(
            n_neighbors=lle_n_neighbors,
            n_components=lle_n_components,
            reg=lle_reg,
        )
        
        self.morphology_processor = MorphologyProcessor(
            structure_size=morphology_structure_size,
            iterations=morphology_iterations,
        )
        
        self.entropy_calculator = BinaryEntropyCalculator(
            context_length=entropy_context_length,
            smoothing=entropy_smoothing,
        )
        
        self.morphology_operation = morphology_operation

    def preprocess_binary_data(
        self,
        binary_data: np.ndarray,
    ) -> np.ndarray:
        """
        二进制数据预处理（解压缩、反编译等）.
        
        注意：这里只做基本的预处理，实际的解压缩和反编译
        需要根据具体的数据格式实现。
        
        Args:
            binary_data: 原始二进制数据
            
        Returns:
            processed_data: 预处理后的二进制数据
        """
        # 基本预处理：确保数据格式正确
        if not isinstance(binary_data, np.ndarray):
            binary_data = np.array(binary_data, dtype=np.uint8)
        
        # 移除无效数据（如果需要）
        # 这里可以根据实际需求添加解压缩、反编译等操作
        
        return binary_data

    def build_multimodal_features(
        self,
        binary_data: np.ndarray,
        apply_lle: bool = True,
        apply_morphology: bool = True,
        calculate_entropy: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        构建多模态特征.
        
        Args:
            binary_data: 二进制数据序列，形状为 (N,)
            apply_lle: 是否应用LLE降维
            apply_morphology: 是否应用形态学处理
            calculate_entropy: 是否计算熵值
            
        Returns:
            features: 特征字典，包含：
                - 'binary_data': 预处理后的二进制数据
                - 'gray_image': 灰度图像矩阵 (H, W)
                - 'gray_image_processed': 形态学处理后的灰度图像 (H, W)
                - 'lle_embedding': LLE降维后的嵌入 (N_pixels, d) 或 None
                - 'entropy': 二进制熵值（标量）
                - 'entropy_map': 局部熵值图（如果计算）或 None
        """
        # 步骤1: 预处理
        processed_binary = self.preprocess_binary_data(binary_data)
        
        # 步骤2: B2M映射
        gray_image, (h, w) = self.b2m_mapper.map_to_matrix(processed_binary)
        
        features = {
            "binary_data": processed_binary,
            "gray_image": gray_image,
            "image_shape": (h, w),
        }
        
        # 步骤3: 形态学处理
        if apply_morphology:
            gray_image_processed = self.morphology_processor.process(
                gray_image,
                operations=self.morphology_operation,
            )
            features["gray_image_processed"] = gray_image_processed
        else:
            features["gray_image_processed"] = gray_image
        
        # 步骤4: LLE降维
        if apply_lle:
            # 将图像展平为一维向量
            image_flat = gray_image.flatten().reshape(1, -1)
            # 如果像素数太少，跳过LLE
            if image_flat.shape[1] >= self.lle_reducer.n_neighbors + 1:
                try:
                    lle_embedding = self.lle_reducer.fit_transform(image_flat)
                    features["lle_embedding"] = lle_embedding
                except Exception as e:
                    print(f"LLE降维失败: {e}")
                    features["lle_embedding"] = None
            else:
                features["lle_embedding"] = None
        else:
            features["lle_embedding"] = None
        
        # 步骤5: 熵值计算
        if calculate_entropy:
            entropy = self.entropy_calculator.calculate_entropy(processed_binary)
            features["entropy"] = entropy
            
            # 可选：计算局部熵值图
            try:
                entropy_map = self.entropy_calculator.calculate_entropy_map(
                    gray_image,
                    window_size=8,
                    stride=4,
                )
                features["entropy_map"] = entropy_map
            except Exception as e:
                print(f"熵值图计算失败: {e}")
                features["entropy_map"] = None
        else:
            features["entropy"] = None
            features["entropy_map"] = None
        
        return features

    def build_batch_features(
        self,
        binary_data_list: List[np.ndarray],
        apply_lle: bool = True,
        apply_morphology: bool = True,
        calculate_entropy: bool = True,
    ) -> List[Dict[str, np.ndarray]]:
        """
        批量构建多模态特征.
        
        Args:
            binary_data_list: 二进制数据列表
            apply_lle: 是否应用LLE降维
            apply_morphology: 是否应用形态学处理
            calculate_entropy: 是否计算熵值
            
        Returns:
            features_list: 特征字典列表
        """
        features_list = []
        
        for binary_data in binary_data_list:
            features = self.build_multimodal_features(
                binary_data,
                apply_lle=apply_lle,
                apply_morphology=apply_morphology,
                calculate_entropy=calculate_entropy,
            )
            features_list.append(features)
        
        return features_list

    def extract_visual_features(
        self,
        gray_image: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """
        从灰度图像中提取视觉特征（不包含二进制数据）.
        
        Args:
            gray_image: 灰度图像矩阵，形状为 (H, W)
            
        Returns:
            features: 视觉特征字典
        """
        features = {"gray_image": gray_image}
        
        # 形态学处理
        gray_image_processed = self.morphology_processor.process(
            gray_image,
            operations=self.morphology_operation,
        )
        features["gray_image_processed"] = gray_image_processed
        
        # LLE降维
        image_flat = gray_image.flatten().reshape(1, -1)
        if image_flat.shape[1] >= self.lle_reducer.n_neighbors + 1:
            try:
                lle_embedding = self.lle_reducer.fit_transform(image_flat)
                features["lle_embedding"] = lle_embedding
            except Exception:
                features["lle_embedding"] = None
        else:
            features["lle_embedding"] = None
        
        return features

