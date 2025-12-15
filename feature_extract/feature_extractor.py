"""特征提取模块.

从Volatility提取的原始数据中提取和格式化特征信息，
转换为可用于机器学习模型的二进制数据格式。
"""

import json
import hashlib
import struct
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
from dataclasses import dataclass, asdict
import numpy as np
import logging

logger = logging.getLogger(__name__)


@dataclass
class ProcessFeature:
    """进程特征."""
    pid: int
    ppid: int
    name: str
    path: str
    create_time: Optional[str] = None
    exit_time: Optional[str] = None
    binary_data: Optional[bytes] = None


@dataclass
class DLLFeature:
    """DLL特征."""
    pid: int
    base_address: int
    size: int
    name: str
    path: str
    binary_data: Optional[bytes] = None


@dataclass
class ServiceFeature:
    """服务特征."""
    name: str
    display_name: str
    state: str
    binary_path: Optional[str] = None
    binary_data: Optional[bytes] = None


@dataclass
class NetworkFeature:
    """网络连接特征."""
    local_address: str
    local_port: int
    remote_address: str
    remote_port: int
    protocol: str
    state: str
    pid: Optional[int] = None
    binary_data: Optional[bytes] = None


@dataclass
class RegistryFeature:
    """注册表特征."""
    hive_name: str
    key_path: str
    value_name: Optional[str] = None
    value_type: Optional[str] = None
    value_data: Optional[bytes] = None
    binary_data: Optional[bytes] = None


class FeatureExtractor:
    """特征提取器.
    
    从Volatility提取的原始数据中提取结构化特征，
    并转换为二进制数据格式用于后续处理。
    """

    def __init__(self):
        """初始化特征提取器."""
        pass

    def extract_process_features(
        self,
        processes: List[Dict],
    ) -> List[ProcessFeature]:
        """
        提取进程特征.
        
        Args:
            processes: Volatility提取的进程列表
            
        Returns:
            process_features: 进程特征列表
        """
        process_features = []
        
        for proc in processes:
            try:
                feature = ProcessFeature(
                    pid=int(proc.get("PID", 0)),
                    ppid=int(proc.get("PPID", 0)),
                    name=proc.get("ImageFileName", proc.get("Name", "")),
                    path=proc.get("ImagePathName", proc.get("FullPath", "")),
                    create_time=proc.get("CreateTime", proc.get("Created", None)),
                    exit_time=proc.get("ExitTime", None),
                )
                
                # 转换为二进制数据
                feature.binary_data = self._process_to_binary(feature)
                process_features.append(feature)
            except Exception as e:
                logger.error(f"提取进程特征失败: {e}")
        
        return process_features

    def extract_dll_features(
        self,
        dlls: List[Dict],
    ) -> List[DLLFeature]:
        """
        提取DLL特征.
        
        Args:
            dlls: Volatility提取的DLL列表
            
        Returns:
            dll_features: DLL特征列表
        """
        dll_features = []
        
        for dll in dlls:
            try:
                feature = DLLFeature(
                    pid=int(dll.get("PID", 0)),
                    base_address=int(dll.get("Base", dll.get("BaseAddress", 0))),
                    size=int(dll.get("Size", 0)),
                    name=dll.get("Name", ""),
                    path=dll.get("FullName", dll.get("Path", "")),
                )
                
                # 转换为二进制数据
                feature.binary_data = self._dll_to_binary(feature)
                dll_features.append(feature)
            except Exception as e:
                logger.error(f"提取DLL特征失败: {e}")
        
        return dll_features

    def extract_service_features(
        self,
        services: List[Dict],
    ) -> List[ServiceFeature]:
        """
        提取服务特征.
        
        Args:
            services: Volatility提取的服务列表
            
        Returns:
            service_features: 服务特征列表
        """
        service_features = []
        
        for svc in services:
            try:
                feature = ServiceFeature(
                    name=svc.get("ServiceName", svc.get("Name", "")),
                    display_name=svc.get("DisplayName", ""),
                    state=svc.get("State", ""),
                    binary_path=svc.get("BinaryPath", svc.get("Path", None)),
                )
                
                # 转换为二进制数据
                feature.binary_data = self._service_to_binary(feature)
                service_features.append(feature)
            except Exception as e:
                logger.error(f"提取服务特征失败: {e}")
        
        return service_features

    def extract_network_features(
        self,
        connections: List[Dict],
    ) -> List[NetworkFeature]:
        """
        提取网络连接特征.
        
        Args:
            connections: Volatility提取的网络连接列表
            
        Returns:
            network_features: 网络连接特征列表
        """
        network_features = []
        
        for conn in connections:
            try:
                # 解析地址和端口
                local_addr = conn.get("LocalAddress", "")
                local_port = int(conn.get("LocalPort", 0))
                remote_addr = conn.get("RemoteAddress", "")
                remote_port = int(conn.get("RemotePort", 0))
                protocol = conn.get("Protocol", "TCP")
                state = conn.get("State", "")
                pid = conn.get("PID", None)
                
                feature = NetworkFeature(
                    local_address=local_addr,
                    local_port=local_port,
                    remote_address=remote_addr,
                    remote_port=remote_port,
                    protocol=protocol,
                    state=state,
                    pid=int(pid) if pid is not None else None,
                )
                
                # 转换为二进制数据
                feature.binary_data = self._network_to_binary(feature)
                network_features.append(feature)
            except Exception as e:
                logger.error(f"提取网络特征失败: {e}")
        
        return network_features

    def extract_registry_features(
        self,
        registry: Dict[str, Any],
    ) -> List[RegistryFeature]:
        """
        提取注册表特征.
        
        Args:
            registry: Volatility提取的注册表信息
            
        Returns:
            registry_features: 注册表特征列表
        """
        registry_features = []
        
        # 提取配置单元信息
        hives = registry.get("hives", [])
        for hive in hives:
            try:
                feature = RegistryFeature(
                    hive_name=hive.get("Name", ""),
                    key_path=hive.get("FullName", ""),
                )
                
                # 转换为二进制数据
                feature.binary_data = self._registry_to_binary(feature)
                registry_features.append(feature)
            except Exception as e:
                logger.error(f"提取注册表特征失败: {e}")
        
        return registry_features

    def _process_to_binary(self, process: ProcessFeature) -> bytes:
        """将进程特征转换为二进制数据."""
        # 组合进程信息为二进制数据
        data_parts = [
            struct.pack("I", process.pid),
            struct.pack("I", process.ppid),
            process.name.encode("utf-8", errors="ignore")[:256].ljust(256, b"\x00"),
            process.path.encode("utf-8", errors="ignore")[:512].ljust(512, b"\x00"),
        ]
        return b"".join(data_parts)

    def _dll_to_binary(self, dll: DLLFeature) -> bytes:
        """将DLL特征转换为二进制数据."""
        data_parts = [
            struct.pack("I", dll.pid),
            struct.pack("Q", dll.base_address),  # 64位地址
            struct.pack("Q", dll.size),
            dll.name.encode("utf-8", errors="ignore")[:256].ljust(256, b"\x00"),
            dll.path.encode("utf-8", errors="ignore")[:512].ljust(512, b"\x00"),
        ]
        return b"".join(data_parts)

    def _service_to_binary(self, service: ServiceFeature) -> bytes:
        """将服务特征转换为二进制数据."""
        data_parts = [
            service.name.encode("utf-8", errors="ignore")[:128].ljust(128, b"\x00"),
            service.display_name.encode("utf-8", errors="ignore")[:256].ljust(256, b"\x00"),
            service.state.encode("utf-8", errors="ignore")[:64].ljust(64, b"\x00"),
        ]
        if service.binary_path:
            data_parts.append(
                service.binary_path.encode("utf-8", errors="ignore")[:512].ljust(512, b"\x00")
            )
        return b"".join(data_parts)

    def _network_to_binary(self, network: NetworkFeature) -> bytes:
        """将网络连接特征转换为二进制数据."""
        # 解析IP地址
        def ip_to_bytes(ip_str: str) -> bytes:
            try:
                parts = ip_str.split(".")
                if len(parts) == 4:
                    return struct.pack("BBBB", *[int(p) for p in parts])
            except:
                pass
            return b"\x00\x00\x00\x00"
        
        data_parts = [
            ip_to_bytes(network.local_address),
            struct.pack("H", network.local_port),
            ip_to_bytes(network.remote_address),
            struct.pack("H", network.remote_port),
            network.protocol.encode("utf-8", errors="ignore")[:16].ljust(16, b"\x00"),
            network.state.encode("utf-8", errors="ignore")[:32].ljust(32, b"\x00"),
        ]
        if network.pid is not None:
            data_parts.append(struct.pack("I", network.pid))
        return b"".join(data_parts)

    def _registry_to_binary(self, registry: RegistryFeature) -> bytes:
        """将注册表特征转换为二进制数据."""
        data_parts = [
            registry.hive_name.encode("utf-8", errors="ignore")[:128].ljust(128, b"\x00"),
            registry.key_path.encode("utf-8", errors="ignore")[:512].ljust(512, b"\x00"),
        ]
        if registry.value_name:
            data_parts.append(
                registry.value_name.encode("utf-8", errors="ignore")[:256].ljust(256, b"\x00")
            )
        return b"".join(data_parts)

    def combine_features_to_binary(
        self,
        process_features: List[ProcessFeature],
        dll_features: List[DLLFeature],
        service_features: List[ServiceFeature],
        network_features: List[NetworkFeature],
        registry_features: List[RegistryFeature],
    ) -> bytes:
        """
        将所有特征组合为单个二进制数据块.
        
        Args:
            process_features: 进程特征列表
            dll_features: DLL特征列表
            service_features: 服务特征列表
            network_features: 网络特征列表
            registry_features: 注册表特征列表
            
        Returns:
            binary_data: 组合后的二进制数据
        """
        binary_blocks = []
        
        # 添加特征计数
        binary_blocks.append(struct.pack("I", len(process_features)))
        binary_blocks.append(struct.pack("I", len(dll_features)))
        binary_blocks.append(struct.pack("I", len(service_features)))
        binary_blocks.append(struct.pack("I", len(network_features)))
        binary_blocks.append(struct.pack("I", len(registry_features)))
        
        # 添加各个特征数据
        for proc in process_features:
            if proc.binary_data:
                binary_blocks.append(proc.binary_data)
        
        for dll in dll_features:
            if dll.binary_data:
                binary_blocks.append(dll.binary_data)
        
        for svc in service_features:
            if svc.binary_data:
                binary_blocks.append(svc.binary_data)
        
        for net in network_features:
            if net.binary_data:
                binary_blocks.append(net.binary_data)
        
        for reg in registry_features:
            if reg.binary_data:
                binary_blocks.append(reg.binary_data)
        
        return b"".join(binary_blocks)

    def extract_all_features(
        self,
        volatility_features: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        从Volatility特征中提取所有结构化特征.
        
        Args:
            volatility_features: Volatility提取的原始特征
            
        Returns:
            extracted_features: 提取的结构化特征
        """
        extracted = {
            "processes": self.extract_process_features(
                volatility_features.get("processes", [])
            ),
            "dlls": self.extract_dll_features(
                volatility_features.get("dlls", [])
            ),
            "services": self.extract_service_features(
                volatility_features.get("services", [])
            ),
            "network_connections": self.extract_network_features(
                volatility_features.get("network_connections", [])
            ),
            "registry": self.extract_registry_features(
                volatility_features.get("registry", {})
            ),
        }
        
        # 组合为二进制数据
        extracted["binary_data"] = self.combine_features_to_binary(
            extracted["processes"],
            extracted["dlls"],
            extracted["services"],
            extracted["network_connections"],
            extracted["registry"],
        )
        
        return extracted


