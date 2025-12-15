"""多模态行为数据构建模块.

本模块提供二进制数据到多模态特征的转换功能，包括：
- B2M映射：将二进制数据映射为灰度图像
- LLE降维：局部线性嵌入降维
- 形态学处理：膨胀、腐蚀等操作
- 熵值计算：二进制数据熵值提取
"""

from .b2m_mapping import B2MMapper
from .lle_reduction import LLEReducer
from .morphology import MorphologyProcessor
from .entropy_calc import BinaryEntropyCalculator
from .multimodal_builder import MultimodalBehaviorBuilder

__all__ = [
    "B2MMapper",
    "LLEReducer",
    "MorphologyProcessor",
    "BinaryEntropyCalculator",
    "MultimodalBehaviorBuilder",
]

