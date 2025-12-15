"""无文件恶意攻击特征提取主流程.

整合所有模块，实现完整的无文件恶意攻击特征提取流程。
"""

import os
import json
import time
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from dataclasses import asdict
import logging

from .sample_collector import SampleCollector, SampleInfo
from .cnc_detector import CNCDetector, CNCServerInfo
from .vm_manager import VMManager, VMInfo
from .memory_dump import MemoryDumpExtractor
from .volatility_integration import VolatilityExtractor
from .feature_extractor import FeatureExtractor

logger = logging.getLogger(__name__)


class FilelessMalwareFeatureExtractor:
    """无文件恶意攻击特征提取器.
    
    完整的特征提取流程：
    1. 收集恶意软件和非恶意软件样本
    2. 检测CnC服务器活动状态
    3. 在虚拟机中执行样本并创建快照
    4. 提取内存转储
    5. 使用Volatility提取特征
    6. 格式化为二进制数据
    """

    def __init__(
        self,
        # 目录配置
        sample_dir: str = "./samples",
        vm_dir: str = "./vms",
        dump_dir: str = "./memory_dumps",
        output_dir: str = "./extracted_features",
        # 组件配置
        vm_profile: str = "Win7SP1x64",
        volatility_profile: str = "Win7SP1x64",
    ):
        """
        Args:
            sample_dir: 样本存储目录
            vm_dir: 虚拟机存储目录
            dump_dir: 内存转储存储目录
            output_dir: 特征输出目录
            vm_profile: 虚拟机配置文件
            volatility_profile: Volatility配置文件
        """
        # 初始化各个组件
        self.sample_collector = SampleCollector(sample_dir=sample_dir)
        self.cnc_detector = CNCDetector()
        self.vm_manager = VMManager(vm_dir=vm_dir)
        self.memory_dump_extractor = MemoryDumpExtractor(dump_dir=dump_dir)
        self.volatility_extractor = VolatilityExtractor(
            profile=volatility_profile,
            output_dir=output_dir,
        )
        self.feature_extractor = FeatureExtractor()
        
        # 输出目录
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 加载样本数据库
        self.sample_collector.load_database()

    def collect_samples(
        self,
        malicious_dir: Optional[str] = None,
        benign_dir: Optional[str] = None,
    ) -> Tuple[List[SampleInfo], List[SampleInfo]]:
        """
        收集样本.
        
        Args:
            malicious_dir: 恶意软件目录
            benign_dir: 良性软件目录
            
        Returns:
            (malicious_samples, benign_samples): 恶意和良性样本列表
        """
        logger.info("开始收集样本...")
        
        malicious_samples = []
        benign_samples = []
        
        if malicious_dir:
            malicious_samples = self.sample_collector.scan_directory(
                malicious_dir,
                sample_type="malicious",
                source="directory_scan",
            )
        
        if benign_dir:
            benign_samples = self.sample_collector.scan_directory(
                benign_dir,
                sample_type="benign",
                source="directory_scan",
            )
        
        logger.info(
            f"收集完成: {len(malicious_samples)} 个恶意样本, "
            f"{len(benign_samples)} 个良性样本"
        )
        
        return malicious_samples, benign_samples

    def detect_cnc_servers(
        self,
        server_list: List[Dict[str, any]],
    ) -> List[CNCServerInfo]:
        """
        检测CnC服务器活动状态.
        
        Args:
            server_list: 服务器列表
            
        Returns:
            cnc_servers: CnC服务器信息列表
        """
        logger.info("开始检测CnC服务器...")
        
        cnc_servers = self.cnc_detector.detect_multiple_servers(server_list)
        
        active_count = sum(1 for s in cnc_servers if s.is_active)
        logger.info(f"检测完成: {len(cnc_servers)} 个服务器, {active_count} 个活动")
        
        return cnc_servers

    def execute_sample_in_vm(
        self,
        sample: SampleInfo,
        vm_name: str,
        execution_time: int = 30,
        snapshot_name: Optional[str] = None,
    ) -> Optional[str]:
        """
        在虚拟机中执行样本并创建快照.
        
        Args:
            sample: 样本信息
            vm_name: 虚拟机名称
            execution_time: 执行时间（秒）
            snapshot_name: 快照名称（如果为None，自动生成）
            
        Returns:
            snapshot_name: 快照名称
        """
        logger.info(f"在虚拟机 {vm_name} 中执行样本: {sample.sample_id}")
        
        vm_info = self.vm_manager.get_vm_info(vm_name)
        if vm_info is None:
            logger.error(f"虚拟机未注册: {vm_name}")
            return None
        
        # 生成快照名称
        if snapshot_name is None:
            snapshot_name = f"snapshot_{sample.sample_id}_{int(time.time())}"
        
        # 确保虚拟机运行
        if not vm_info.is_running:
            logger.info(f"启动虚拟机: {vm_name}")
            if not self.vm_manager.start_vm(vm_name, gui=False):
                logger.error("启动虚拟机失败")
                return None
            time.sleep(10)  # 等待虚拟机启动
        
        # 复制样本到虚拟机（需要实现）
        # 这里假设样本已经通过共享文件夹或其他方式可访问
        
        # 执行样本
        # 注意：实际执行需要根据样本类型选择执行方式
        # 例如：.exe文件直接执行，脚本文件使用相应解释器
        sample_path_in_vm = f"C:\\temp\\{os.path.basename(sample.file_path)}"
        
        # 执行命令（示例）
        command = f'"{sample_path_in_vm}"'
        success, output = self.vm_manager.execute_in_vm(
            vm_name,
            command,
            wait=False,
        )
        
        if not success:
            logger.warning(f"执行样本失败: {output}")
        
        # 等待执行
        logger.info(f"等待 {execution_time} 秒以观察样本行为...")
        time.sleep(execution_time)
        
        # 创建快照
        logger.info(f"创建快照: {snapshot_name}")
        if self.vm_manager.create_snapshot(vm_name, snapshot_name):
            return snapshot_name
        else:
            logger.error("创建快照失败")
            return None

    def extract_features_from_sample(
        self,
        sample: SampleInfo,
        snapshot_name: str,
        vm_name: str,
    ) -> Optional[Dict]:
        """
        从样本的内存转储中提取特征.
        
        Args:
            sample: 样本信息
            snapshot_name: 快照名称
            vm_name: 虚拟机名称
            
        Returns:
            features: 提取的特征字典
        """
        logger.info(f"从样本 {sample.sample_id} 提取特征...")
        
        # 提取内存转储
        vm_info = self.vm_manager.get_vm_info(vm_name)
        if vm_info is None:
            logger.error(f"虚拟机未注册: {vm_name}")
            return None
        
        dump_file = self.memory_dump_extractor.extract_from_snapshot(
            vm_info.vmx_path,
            snapshot_name,
            output_filename=f"dump_{sample.sample_id}.raw",
        )
        
        if dump_file is None:
            logger.error("提取内存转储失败")
            return None
        
        # 使用Volatility提取特征
        volatility_features = self.volatility_extractor.extract_all_features(
            dump_file,
            save_output=True,
        )
        
        # 格式化为结构化特征
        extracted_features = self.feature_extractor.extract_all_features(
            volatility_features,
        )
        
        # 添加元数据
        extracted_features["sample_id"] = sample.sample_id
        extracted_features["sample_type"] = sample.sample_type
        extracted_features["snapshot_name"] = snapshot_name
        extracted_features["dump_file"] = dump_file
        
        # 保存特征
        output_file = self.output_dir / f"features_{sample.sample_id}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            # 转换dataclass为字典
            features_dict = {
                "sample_id": extracted_features["sample_id"],
                "sample_type": extracted_features["sample_type"],
                "snapshot_name": extracted_features["snapshot_name"],
                "dump_file": extracted_features["dump_file"],
                "processes": [
                    {
                        "pid": p.pid,
                        "ppid": p.ppid,
                        "name": p.name,
                        "path": p.path,
                    }
                    for p in extracted_features["processes"]
                ],
                "dlls": [
                    {
                        "pid": d.pid,
                        "base_address": d.base_address,
                        "size": d.size,
                        "name": d.name,
                        "path": d.path,
                    }
                    for d in extracted_features["dlls"]
                ],
                "services": [
                    {
                        "name": s.name,
                        "display_name": s.display_name,
                        "state": s.state,
                        "binary_path": s.binary_path,
                    }
                    for s in extracted_features["services"]
                ],
                "network_connections": [
                    {
                        "local_address": n.local_address,
                        "local_port": n.local_port,
                        "remote_address": n.remote_address,
                        "remote_port": n.remote_port,
                        "protocol": n.protocol,
                        "state": n.state,
                        "pid": n.pid,
                    }
                    for n in extracted_features["network_connections"]
                ],
                "binary_data_size": len(extracted_features["binary_data"]),
            }
            json.dump(features_dict, f, indent=2, ensure_ascii=False)
        
        # 保存二进制数据
        binary_file = self.output_dir / f"binary_{sample.sample_id}.bin"
        with open(binary_file, "wb") as f:
            f.write(extracted_features["binary_data"])
        
        logger.info(f"特征已保存: {output_file}, {binary_file}")
        
        return extracted_features

    def process_sample(
        self,
        sample: SampleInfo,
        vm_name: str,
        execution_time: int = 30,
    ) -> Optional[Dict]:
        """
        处理单个样本的完整流程.
        
        Args:
            sample: 样本信息
            vm_name: 虚拟机名称
            execution_time: 执行时间（秒）
            
        Returns:
            features: 提取的特征
        """
        logger.info(f"处理样本: {sample.sample_id}")
        
        # 1. 在虚拟机中执行样本并创建快照
        snapshot_name = self.execute_sample_in_vm(
            sample,
            vm_name,
            execution_time=execution_time,
        )
        
        if snapshot_name is None:
            logger.error("创建快照失败")
            return None
        
        # 2. 提取特征
        features = self.extract_features_from_sample(
            sample,
            snapshot_name,
            vm_name,
        )
        
        return features

    def process_batch_samples(
        self,
        samples: List[SampleInfo],
        vm_name: str,
        execution_time: int = 30,
    ) -> List[Dict]:
        """
        批量处理样本.
        
        Args:
            samples: 样本列表
            vm_name: 虚拟机名称
            execution_time: 每个样本的执行时间
            
        Returns:
            features_list: 特征列表
        """
        features_list = []
        
        for i, sample in enumerate(samples, 1):
            logger.info(f"处理样本 {i}/{len(samples)}: {sample.sample_id}")
            
            try:
                features = self.process_sample(
                    sample,
                    vm_name,
                    execution_time=execution_time,
                )
                if features:
                    features_list.append(features)
            except Exception as e:
                logger.error(f"处理样本失败 {sample.sample_id}: {e}")
            
            # 在处理下一个样本前，恢复到干净快照（如果需要）
            # vm_manager.revert_to_snapshot(vm_name, "clean_snapshot")
        
        logger.info(f"批量处理完成: {len(features_list)}/{len(samples)} 成功")
        return features_list

    def get_statistics(self) -> Dict:
        """获取处理统计信息."""
        sample_stats = self.sample_collector.get_statistics()
        
        # 统计提取的特征文件
        feature_files = list(self.output_dir.glob("features_*.json"))
        binary_files = list(self.output_dir.glob("binary_*.bin"))
        
        return {
            "samples": sample_stats,
            "extracted_features": len(feature_files),
            "binary_files": len(binary_files),
        }


