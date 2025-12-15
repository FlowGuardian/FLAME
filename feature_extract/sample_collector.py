"""样本收集模块.

收集恶意软件和非恶意软件样本，用于无文件恶意攻击检测。
"""

import os
import json
import hashlib
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class SampleInfo:
    """样本信息."""
    sample_id: str
    file_path: str
    file_hash: str
    file_size: int
    sample_type: str  # 'malicious' or 'benign'
    source: str  # 样本来源
    collection_time: str
    metadata: Dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class SampleCollector:
    """样本收集器.
    
    负责收集和管理恶意软件和非恶意软件样本。
    """

    def __init__(
        self,
        sample_dir: str = "./samples",
        malicious_dir: Optional[str] = None,
        benign_dir: Optional[str] = None,
    ):
        """
        Args:
            sample_dir: 样本根目录
            malicious_dir: 恶意软件样本目录（如果为None，使用sample_dir/malicious）
            benign_dir: 良性软件样本目录（如果为None，使用sample_dir/benign）
        """
        self.sample_dir = Path(sample_dir)
        self.malicious_dir = Path(malicious_dir) if malicious_dir else self.sample_dir / "malicious"
        self.benign_dir = Path(benign_dir) if benign_dir else self.sample_dir / "benign"
        
        # 创建目录
        self.malicious_dir.mkdir(parents=True, exist_ok=True)
        self.benign_dir.mkdir(parents=True, exist_ok=True)
        
        # 样本信息数据库
        self.samples_db: List[SampleInfo] = []
        self.db_path = self.sample_dir / "samples_db.json"

    def calculate_file_hash(self, file_path: str, algorithm: str = "sha256") -> str:
        """
        计算文件哈希值.
        
        Args:
            file_path: 文件路径
            algorithm: 哈希算法（'md5', 'sha1', 'sha256'）
            
        Returns:
            hash_value: 文件哈希值
        """
        hash_obj = hashlib.new(algorithm)
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_obj.update(chunk)
        return hash_obj.hexdigest()

    def add_sample(
        self,
        file_path: str,
        sample_type: str,
        source: str = "unknown",
        metadata: Optional[Dict] = None,
    ) -> SampleInfo:
        """
        添加样本到收集器.
        
        Args:
            file_path: 样本文件路径
            sample_type: 样本类型（'malicious' 或 'benign'）
            source: 样本来源
            metadata: 额外元数据
            
        Returns:
            sample_info: 样本信息对象
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"样本文件不存在: {file_path}")
        
        if sample_type not in ["malicious", "benign"]:
            raise ValueError(f"无效的样本类型: {sample_type}，必须是 'malicious' 或 'benign'")
        
        # 计算文件哈希
        file_hash = self.calculate_file_hash(file_path)
        file_size = os.path.getsize(file_path)
        
        # 检查是否已存在
        existing = self.find_sample_by_hash(file_hash)
        if existing:
            logger.warning(f"样本已存在: {file_hash}")
            return existing
        
        # 生成样本ID
        sample_id = f"{sample_type}_{file_hash[:16]}"
        
        # 确定目标目录
        target_dir = self.malicious_dir if sample_type == "malicious" else self.benign_dir
        
        # 复制文件到目标目录（可选，也可以只记录路径）
        target_path = target_dir / f"{sample_id}_{os.path.basename(file_path)}"
        
        # 如果文件不在目标目录，复制它
        if Path(file_path).resolve() != target_path.resolve():
            import shutil
            shutil.copy2(file_path, target_path)
            file_path = str(target_path)
        
        # 创建样本信息
        from datetime import datetime
        sample_info = SampleInfo(
            sample_id=sample_id,
            file_path=file_path,
            file_hash=file_hash,
            file_size=file_size,
            sample_type=sample_type,
            source=source,
            collection_time=datetime.now().isoformat(),
            metadata=metadata or {},
        )
        
        # 添加到数据库
        self.samples_db.append(sample_info)
        self.save_database()
        
        logger.info(f"添加样本: {sample_id} ({sample_type})")
        return sample_info

    def find_sample_by_hash(self, file_hash: str) -> Optional[SampleInfo]:
        """根据哈希值查找样本."""
        for sample in self.samples_db:
            if sample.file_hash == file_hash:
                return sample
        return None

    def get_samples(
        self,
        sample_type: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[SampleInfo]:
        """
        获取样本列表.
        
        Args:
            sample_type: 样本类型过滤（'malicious' 或 'benign'）
            limit: 返回数量限制
            
        Returns:
            samples: 样本信息列表
        """
        samples = self.samples_db
        
        if sample_type:
            samples = [s for s in samples if s.sample_type == sample_type]
        
        if limit:
            samples = samples[:limit]
        
        return samples

    def load_database(self):
        """从文件加载样本数据库."""
        if self.db_path.exists():
            try:
                with open(self.db_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.samples_db = [SampleInfo(**item) for item in data]
                logger.info(f"加载了 {len(self.samples_db)} 个样本记录")
            except Exception as e:
                logger.error(f"加载数据库失败: {e}")
                self.samples_db = []
        else:
            self.samples_db = []

    def save_database(self):
        """保存样本数据库到文件."""
        try:
            data = [asdict(sample) for sample in self.samples_db]
            with open(self.db_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"保存数据库失败: {e}")

    def scan_directory(
        self,
        directory: str,
        sample_type: str,
        source: str = "directory_scan",
        recursive: bool = True,
    ) -> List[SampleInfo]:
        """
        扫描目录并添加所有样本.
        
        Args:
            directory: 要扫描的目录
            sample_type: 样本类型
            source: 样本来源
            recursive: 是否递归扫描子目录
            
        Returns:
            samples: 添加的样本列表
        """
        directory = Path(directory)
        if not directory.exists():
            logger.warning(f"目录不存在: {directory}")
            return []
        
        samples = []
        pattern = "**/*" if recursive else "*"
        
        for file_path in directory.glob(pattern):
            if file_path.is_file():
                try:
                    sample_info = self.add_sample(
                        str(file_path),
                        sample_type=sample_type,
                        source=source,
                    )
                    samples.append(sample_info)
                except Exception as e:
                    logger.error(f"添加样本失败 {file_path}: {e}")
        
        logger.info(f"从 {directory} 扫描并添加了 {len(samples)} 个样本")
        return samples

    def get_statistics(self) -> Dict:
        """获取样本统计信息."""
        total = len(self.samples_db)
        malicious = sum(1 for s in self.samples_db if s.sample_type == "malicious")
        benign = total - malicious
        
        total_size = sum(s.file_size for s in self.samples_db)
        
        return {
            "total_samples": total,
            "malicious_samples": malicious,
            "benign_samples": benign,
            "total_size_bytes": total_size,
            "total_size_mb": total_size / (1024 * 1024),
        }


