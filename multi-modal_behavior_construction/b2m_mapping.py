"""B2M (Binary to Matrix) 映射算法.

将二进制数据映射为灰度图像矩阵。
公式：M_{i,j} = B'_{i \cdot w + j}
其中 i = 0, 1, ..., h-1, j = 0, 1, ..., w-1
"""

import numpy as np
from typing import Optional, Tuple


class B2MMapper:
    """二进制到矩阵映射器.
    
    将一维二进制数据序列映射为二维灰度图像矩阵。
    """

    def __init__(
        self,
        target_height: Optional[int] = None,
        target_width: Optional[int] = None,
        auto_size: bool = True,
    ):
        """
        Args:
            target_height: 目标图像高度（行数）
            target_width: 目标图像宽度（列数）
            auto_size: 如果为True，自动计算合适的尺寸（接近正方形）
        """
        self.target_height = target_height
        self.target_width = target_width
        self.auto_size = auto_size

    def map_to_matrix(
        self,
        binary_data: np.ndarray,
        height: Optional[int] = None,
        width: Optional[int] = None,
    ) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        将二进制数据映射为灰度矩阵.
        
        Args:
            binary_data: 一维二进制数据数组，形状为 (N,)
            height: 目标高度（如果为None，使用self.target_height或自动计算）
            width: 目标宽度（如果为None，使用self.target_width或自动计算）
            
        Returns:
            matrix: 二维灰度矩阵，形状为 (h, w)，值域 [0, 255]
            (h, w): 实际使用的图像尺寸
        """
        if not isinstance(binary_data, np.ndarray):
            binary_data = np.array(binary_data, dtype=np.uint8)
        
        # 确保数据是一维的
        if binary_data.ndim > 1:
            binary_data = binary_data.flatten()
        
        N = len(binary_data)
        
        # 确定目标尺寸
        if height is None:
            height = self.target_height
        if width is None:
            width = self.target_width
            
        if height is None or width is None:
            if self.auto_size:
                # 自动计算接近正方形的尺寸
                sqrt_N = int(np.sqrt(N))
                height = sqrt_N
                width = (N + sqrt_N - 1) // sqrt_N  # 向上取整
            else:
                raise ValueError("必须指定height和width，或启用auto_size")
        
        # 计算需要的总元素数
        total_elements = height * width
        
        # 如果数据不足，进行零填充
        if N < total_elements:
            padded_data = np.zeros(total_elements, dtype=binary_data.dtype)
            padded_data[:N] = binary_data
            binary_data = padded_data
        elif N > total_elements:
            # 如果数据过多，截断
            binary_data = binary_data[:total_elements]
        
        # 按照行优先顺序重塑为矩阵
        # M_{i,j} = B'_{i \cdot w + j}
        matrix = binary_data.reshape(height, width)
        
        # 如果原始数据是0-1二进制，转换为0-255灰度值
        if matrix.max() <= 1:
            matrix = matrix * 255
        
        # 确保数据类型为uint8
        matrix = matrix.astype(np.uint8)
        
        return matrix, (height, width)

    def map_batch(
        self,
        binary_data_list: list,
        height: Optional[int] = None,
        width: Optional[int] = None,
    ) -> Tuple[np.ndarray, list]:
        """
        批量映射二进制数据到矩阵.
        
        Args:
            binary_data_list: 二进制数据列表，每个元素为一维数组
            height: 目标高度
            width: 目标宽度
            
        Returns:
            matrices: 三维数组，形状为 (batch_size, h, w)
            shapes: 每个样本的实际尺寸列表
        """
        matrices = []
        shapes = []
        
        for data in binary_data_list:
            matrix, shape = self.map_to_matrix(data, height, width)
            matrices.append(matrix)
            shapes.append(shape)
        
        # 如果所有矩阵尺寸相同，堆叠为批量数组
        if len(set(shapes)) == 1:
            matrices = np.stack(matrices, axis=0)
        else:
            # 尺寸不一致时，保持为列表
            pass
        
        return matrices, shapes

