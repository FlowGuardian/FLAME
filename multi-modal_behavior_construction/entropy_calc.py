"""二进制数据熵值计算.

基于预测熵计算二进制数据的熵值。
公式：H_{pred}(x) = -1/N * sum_{i=1}^{N} sum_{b in {0,1}} p(x_i = b | x_{<i}) * log p(x_i = b | x_{<i})
"""

import numpy as np
from typing import Optional, Union
from collections import defaultdict


class BinaryEntropyCalculator:
    """二进制熵值计算器.
    
    基于上下文条件概率计算二进制序列的预测熵。
    """

    def __init__(
        self,
        context_length: int = 8,
        smoothing: float = 1e-10,
    ):
        """
        Args:
            context_length: 用于预测的上下文长度（历史窗口大小）
            smoothing: 拉普拉斯平滑系数，避免log(0)
        """
        self.context_length = context_length
        self.smoothing = smoothing

    def _build_context_model(
        self,
        binary_data: np.ndarray,
    ) -> dict:
        """
        构建上下文条件概率模型.
        
        Args:
            binary_data: 二进制数据序列
            
        Returns:
            context_model: 字典，键为上下文（字符串），值为(0, 1)的概率分布
        """
        context_model = defaultdict(lambda: [self.smoothing, self.smoothing])
        
        # 滑动窗口统计条件概率
        for i in range(self.context_length, len(binary_data)):
            # 获取上下文
            context = tuple(
                binary_data[i - self.context_length : i].astype(int)
            )
            # 获取下一个比特
            next_bit = int(binary_data[i])
            
            # 更新计数
            context_model[context][next_bit] += 1
        
        # 归一化为概率
        for context in context_model:
            total = sum(context_model[context])
            context_model[context] = [
                count / total for count in context_model[context]
            ]
        
        return context_model

    def calculate_entropy(
        self,
        binary_data: np.ndarray,
        context_model: Optional[dict] = None,
    ) -> float:
        """
        计算二进制数据的预测熵.
        
        Args:
            binary_data: 二进制数据序列，形状为 (N,)，值域 {0, 1}
            context_model: 预训练的上下文模型（如果为None，则从数据中学习）
            
        Returns:
            entropy: 预测熵值
        """
        if not isinstance(binary_data, np.ndarray):
            binary_data = np.array(binary_data, dtype=np.uint8)
        
        # 确保数据是二进制的
        if binary_data.max() > 1:
            # 如果值域不是{0,1}，进行二值化
            binary_data = (binary_data > 127).astype(np.uint8)
        
        N = len(binary_data)
        if N < self.context_length + 1:
            # 数据太短，使用简单的熵计算
            return self._simple_entropy(binary_data)
        
        # 构建或使用上下文模型
        if context_model is None:
            context_model = self._build_context_model(binary_data)
        
        # 计算预测熵
        # H_{pred}(x) = -1/N * sum_{i=1}^{N} sum_{b in {0,1}} p(x_i = b | x_{<i}) * log p(x_i = b | x_{<i})
        entropy_sum = 0.0
        valid_count = 0
        
        for i in range(self.context_length, N):
            # 获取上下文
            context = tuple(
                binary_data[i - self.context_length : i].astype(int)
            )
            
            # 获取条件概率分布
            if context in context_model:
                probs = context_model[context]
            else:
                # 如果上下文未见过，使用均匀分布
                probs = [0.5, 0.5]
            
            # 计算当前比特的熵贡献
            # sum_{b in {0,1}} p(x_i = b | x_{<i}) * log p(x_i = b | x_{<i})
            entropy_contrib = 0.0
            for b in [0, 1]:
                p = probs[b]
                if p > self.smoothing:
                    entropy_contrib += p * np.log2(p)
            
            entropy_sum += -entropy_contrib
            valid_count += 1
        
        if valid_count == 0:
            return 0.0
        
        # 平均熵
        entropy = entropy_sum / valid_count
        
        return entropy

    def _simple_entropy(self, binary_data: np.ndarray) -> float:
        """简单的熵计算（用于数据太短的情况）."""
        if len(binary_data) == 0:
            return 0.0
        
        # 计算0和1的频率
        counts = np.bincount(binary_data, minlength=2)
        probs = counts / len(binary_data)
        
        # 计算熵
        entropy = 0.0
        for p in probs:
            if p > self.smoothing:
                entropy -= p * np.log2(p)
        
        return entropy

    def calculate_batch_entropy(
        self,
        binary_data_list: list,
    ) -> np.ndarray:
        """
        批量计算多个二进制序列的熵值.
        
        Args:
            binary_data_list: 二进制数据列表
            
        Returns:
            entropies: 熵值数组，形状为 (batch_size,)
        """
        entropies = []
        for data in binary_data_list:
            entropy = self.calculate_entropy(data)
            entropies.append(entropy)
        
        return np.array(entropies)

    def calculate_entropy_map(
        self,
        binary_matrix: np.ndarray,
        window_size: int = 8,
        stride: int = 4,
    ) -> np.ndarray:
        """
        计算二进制矩阵的局部熵值图（滑动窗口）.
        
        Args:
            binary_matrix: 二进制矩阵，形状为 (H, W)
            window_size: 滑动窗口大小
            stride: 滑动步长
            
        Returns:
            entropy_map: 熵值图，形状为 (H', W')
        """
        H, W = binary_matrix.shape
        entropy_map = []
        
        for i in range(0, H - window_size + 1, stride):
            row_entropies = []
            for j in range(0, W - window_size + 1, stride):
                # 提取窗口
                window = binary_matrix[i : i + window_size, j : j + window_size]
                # 展平为一维序列
                window_flat = window.flatten()
                # 计算熵
                entropy = self.calculate_entropy(window_flat)
                row_entropies.append(entropy)
            entropy_map.append(row_entropies)
        
        return np.array(entropy_map)

