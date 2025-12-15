"""无文件恶意攻击特征提取模块.

本模块提供从虚拟机内存转储中提取无文件恶意攻击特征的功能，包括：
- 样本收集：恶意软件和非恶意软件样本收集
- CnC检测：命令和控制服务器活动检测
- 虚拟机管理：VMWare快照和内存转储提取
- Volatility集成：内存分析工具集成
- 特征提取：进程、DLL、服务、网络、注册表等特征提取
"""

from .sample_collector import SampleCollector
from .cnc_detector import CNCDetector
from .vm_manager import VMManager
from .memory_dump import MemoryDumpExtractor
from .volatility_integration import VolatilityExtractor
from .feature_extractor import FeatureExtractor
from .main_pipeline import FilelessMalwareFeatureExtractor

__all__ = [
    "SampleCollector",
    "CNCDetector",
    "VMManager",
    "MemoryDumpExtractor",
    "VolatilityExtractor",
    "FeatureExtractor",
    "FilelessMalwareFeatureExtractor",
]


