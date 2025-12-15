"""形态学处理：膨胀（Dilation）和腐蚀（Erosion）操作.

用于增强灰度图像的可读性，在保留有用信息的同时消除噪声干扰。
"""

import numpy as np
from typing import Optional, Tuple
from scipy.ndimage import binary_erosion, binary_dilation, grey_erosion, grey_dilation
from scipy.ndimage import generate_binary_structure, iterate_structure


class MorphologyProcessor:
    """形态学处理器.
    
    提供膨胀、腐蚀等形态学操作，用于图像预处理。
    """

    def __init__(
        self,
        structure_size: int = 3,
        iterations: int = 1,
        use_binary: bool = False,
    ):
        """
        Args:
            structure_size: 结构元素的大小（通常为3x3或5x5）
            iterations: 形态学操作的迭代次数
            use_binary: 如果为True，先将图像二值化再处理
        """
        self.structure_size = structure_size
        self.iterations = iterations
        self.use_binary = use_binary
        
        # 生成结构元素
        self.structure = self._create_structure()

    def _create_structure(self) -> np.ndarray:
        """创建结构元素."""
        # 创建基本的十字形结构
        base = generate_binary_structure(2, 1)  # 4连通
        if self.structure_size > 3:
            # 迭代扩展结构元素
            structure = iterate_structure(base, self.structure_size - 2)
        else:
            structure = base
        return structure.astype(np.uint8)

    def erode(
        self,
        image: np.ndarray,
        threshold: Optional[int] = None,
    ) -> np.ndarray:
        """
        腐蚀操作：缩小前景区域，去除小的噪声点.
        
        Args:
            image: 输入灰度图像，形状为 (H, W)，值域 [0, 255]
            threshold: 二值化阈值（如果use_binary=True或手动指定）
            
        Returns:
            eroded: 腐蚀后的图像
        """
        if image.ndim != 2:
            raise ValueError("输入图像必须是2D灰度图像")
        
        # 如果使用二值化处理
        if self.use_binary or threshold is not None:
            if threshold is None:
                threshold = 128  # 默认阈值
            binary_image = (image >= threshold).astype(np.uint8)
            eroded = binary_erosion(
                binary_image,
                structure=self.structure,
                iterations=self.iterations,
            ).astype(np.uint8) * 255
        else:
            # 灰度腐蚀
            eroded = grey_erosion(
                image,
                structure=self.structure,
                size=(self.structure_size, self.structure_size),
            )
        
        return eroded.astype(np.uint8)

    def dilate(
        self,
        image: np.ndarray,
        threshold: Optional[int] = None,
    ) -> np.ndarray:
        """
        膨胀操作：扩大前景区域，填充小的空洞.
        
        Args:
            image: 输入灰度图像，形状为 (H, W)，值域 [0, 255]
            threshold: 二值化阈值（如果use_binary=True或手动指定）
            
        Returns:
            dilated: 膨胀后的图像
        """
        if image.ndim != 2:
            raise ValueError("输入图像必须是2D灰度图像")
        
        # 如果使用二值化处理
        if self.use_binary or threshold is not None:
            if threshold is None:
                threshold = 128
            binary_image = (image >= threshold).astype(np.uint8)
            dilated = binary_dilation(
                binary_image,
                structure=self.structure,
                iterations=self.iterations,
            ).astype(np.uint8) * 255
        else:
            # 灰度膨胀
            dilated = grey_dilation(
                image,
                structure=self.structure,
                size=(self.structure_size, self.structure_size),
            )
        
        return dilated.astype(np.uint8)

    def opening(
        self,
        image: np.ndarray,
        threshold: Optional[int] = None,
    ) -> np.ndarray:
        """
        开运算：先腐蚀后膨胀，用于去除小的噪声点.
        
        Args:
            image: 输入灰度图像
            threshold: 二值化阈值
            
        Returns:
            opened: 开运算后的图像
        """
        eroded = self.erode(image, threshold)
        opened = self.dilate(eroded, threshold)
        return opened

    def closing(
        self,
        image: np.ndarray,
        threshold: Optional[int] = None,
    ) -> np.ndarray:
        """
        闭运算：先膨胀后腐蚀，用于填充小的空洞.
        
        Args:
            image: 输入灰度图像
            threshold: 二值化阈值
            
        Returns:
            closed: 闭运算后的图像
        """
        dilated = self.dilate(image, threshold)
        closed = self.erode(dilated, threshold)
        return closed

    def process(
        self,
        image: np.ndarray,
        operations: str = "opening",
        threshold: Optional[int] = None,
    ) -> np.ndarray:
        """
        应用形态学处理流程.
        
        Args:
            image: 输入灰度图像
            operations: 操作类型（'erode', 'dilate', 'opening', 'closing'）
            threshold: 二值化阈值
            
        Returns:
            processed: 处理后的图像
        """
        if operations == "erode":
            return self.erode(image, threshold)
        elif operations == "dilate":
            return self.dilate(image, threshold)
        elif operations == "opening":
            return self.opening(image, threshold)
        elif operations == "closing":
            return self.closing(image, threshold)
        else:
            raise ValueError(
                f"未知的操作类型: {operations}. "
                "可选: 'erode', 'dilate', 'opening', 'closing'"
            )

