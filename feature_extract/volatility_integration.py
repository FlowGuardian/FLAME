"""Volatility集成模块.

使用Volatility框架从内存转储中提取特征信息。
Volatility有70多个插件可以分析主存的不同特征。
"""

import os
import subprocess
import json
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class VolatilityExtractor:
    """Volatility提取器.
    
    使用Volatility工具从内存转储中提取各种特征信息。
    """

    def __init__(
        self,
        volatility_path: Optional[str] = None,
        profile: str = "Win7SP1x64",
        output_dir: str = "./volatility_output",
    ):
        """
        Args:
            volatility_path: Volatility可执行文件路径（如果为None，自动检测）
            profile: Volatility配置文件（操作系统类型）
            output_dir: 输出目录
        """
        self.volatility_path = volatility_path or self._find_volatility_path()
        self.profile = profile
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _find_volatility_path(self) -> Optional[str]:
        """自动查找Volatility路径."""
        # 尝试作为Python模块导入
        try:
            import volatility3
            return "volatility3"
        except ImportError:
            pass
        
        # 尝试volatility2
        try:
            import volatility
            return "volatility"
        except ImportError:
            pass
        
        # 查找命令行工具
        possible_paths = [
            "volatility",
            "volatility3",
            "vol.py",
            r"C:\Python27\Scripts\volatility.exe",
        ]
        
        for path in possible_paths:
            try:
                result = subprocess.run(
                    [path, "--version"],
                    capture_output=True,
                    timeout=5,
                )
                if result.returncode == 0:
                    return path
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue
        
        logger.warning("未找到Volatility工具，某些功能可能不可用")
        return None

    def _run_volatility_command(
        self,
        plugin: str,
        dump_file: str,
        output_format: str = "json",
        extra_args: Optional[List[str]] = None,
    ) -> Tuple[bool, str, Optional[Dict]]:
        """
        执行Volatility命令.
        
        Args:
            plugin: Volatility插件名称
            dump_file: 内存转储文件路径
            output_format: 输出格式（'json', 'text'）
            extra_args: 额外参数
            
        Returns:
            (success, output, parsed_data): 是否成功，输出文本，解析后的数据
        """
        if self.volatility_path is None:
            return False, "Volatility未安装", None
        
        if not os.path.exists(dump_file):
            return False, f"内存转储文件不存在: {dump_file}", None
        
        # 构建命令
        if self.volatility_path in ["volatility3", "volatility"]:
            # Python模块方式
            if output_format == "json":
                cmd = [
                    "python",
                    "-m",
                    self.volatility_path.replace("3", ""),
                    "-f",
                    dump_file,
                    "--profile",
                    self.profile,
                    plugin,
                    "--output",
                    "json",
                ]
            else:
                cmd = [
                    "python",
                    "-m",
                    self.volatility_path.replace("3", ""),
                    "-f",
                    dump_file,
                    "--profile",
                    self.profile,
                    plugin,
                ]
        else:
            # 命令行工具方式
            cmd = [
                self.volatility_path,
                "-f",
                dump_file,
                "--profile",
                self.profile,
                plugin,
            ]
            
            if output_format == "json":
                cmd.extend(["--output", "json"])
        
        if extra_args:
            cmd.extend(extra_args)
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,
            )
            
            success = result.returncode == 0
            output = result.stdout + result.stderr
            
            # 解析JSON输出
            parsed_data = None
            if output_format == "json" and success:
                try:
                    parsed_data = json.loads(output)
                except json.JSONDecodeError:
                    # 如果JSON解析失败，尝试提取JSON部分
                    import re
                    json_match = re.search(r'\{.*\}', output, re.DOTALL)
                    if json_match:
                        try:
                            parsed_data = json.loads(json_match.group())
                        except json.JSONDecodeError:
                            pass
            
            return success, output, parsed_data
        
        except subprocess.TimeoutExpired:
            return False, "命令执行超时", None
        except Exception as e:
            return False, f"命令执行失败: {e}", None

    def extract_processes(self, dump_file: str) -> List[Dict]:
        """
        提取进程列表.
        
        使用插件: pslist, pstree, psscan等
        
        Args:
            dump_file: 内存转储文件路径
            
        Returns:
            processes: 进程列表
        """
        processes = []
        
        # 使用pslist插件
        success, output, data = self._run_volatility_command(
            "windows.pslist.PsList",
            dump_file,
            output_format="json",
        )
        
        if success and data:
            if isinstance(data, list):
                processes.extend(data)
            elif isinstance(data, dict) and "rows" in data:
                processes.extend(data["rows"])
        
        # 如果pslist失败，尝试其他插件
        if not processes:
            # 尝试psscan（扫描隐藏进程）
            success, output, data = self._run_volatility_command(
                "windows.psscan.Psscan",
                dump_file,
                output_format="json",
            )
            
            if success and data:
                if isinstance(data, list):
                    processes.extend(data)
        
        return processes

    def extract_dlls(self, dump_file: str, pid: Optional[int] = None) -> List[Dict]:
        """
        提取DLL列表.
        
        使用插件: dlllist
        
        Args:
            dump_file: 内存转储文件路径
            pid: 进程ID（如果为None，提取所有进程的DLL）
            
        Returns:
            dlls: DLL列表
        """
        dlls = []
        
        extra_args = []
        if pid is not None:
            extra_args = ["--pid", str(pid)]
        
        success, output, data = self._run_volatility_command(
            "windows.dlllist.DllList",
            dump_file,
            output_format="json",
            extra_args=extra_args,
        )
        
        if success and data:
            if isinstance(data, list):
                dlls.extend(data)
            elif isinstance(data, dict):
                # 处理不同格式的输出
                if "rows" in data:
                    dlls.extend(data["rows"])
                else:
                    dlls.append(data)
        
        return dlls

    def extract_services(self, dump_file: str) -> List[Dict]:
        """
        提取服务列表.
        
        使用插件: svcscan
        
        Args:
            dump_file: 内存转储文件路径
            
        Returns:
            services: 服务列表
        """
        services = []
        
        success, output, data = self._run_volatility_command(
            "windows.svcscan.SvcScan",
            dump_file,
            output_format="json",
        )
        
        if success and data:
            if isinstance(data, list):
                services.extend(data)
            elif isinstance(data, dict) and "rows" in data:
                services.extend(data["rows"])
        
        return services

    def extract_network_connections(self, dump_file: str) -> List[Dict]:
        """
        提取网络连接.
        
        使用插件: netscan, netstat等
        
        Args:
            dump_file: 内存转储文件路径
            
        Returns:
            connections: 网络连接列表
        """
        connections = []
        
        # 使用netscan插件
        success, output, data = self._run_volatility_command(
            "windows.netscan.NetScan",
            dump_file,
            output_format="json",
        )
        
        if success and data:
            if isinstance(data, list):
                connections.extend(data)
            elif isinstance(data, dict) and "rows" in data:
                connections.extend(data["rows"])
        
        # 如果netscan失败，尝试netstat
        if not connections:
            success, output, data = self._run_volatility_command(
                "windows.netstat.NetStat",
                dump_file,
                output_format="json",
            )
            
            if success and data:
                if isinstance(data, list):
                    connections.extend(data)
        
        return connections

    def extract_registry(self, dump_file: str) -> Dict[str, Any]:
        """
        提取注册表配置单元列表.
        
        使用插件: hivelist, printkey等
        
        Args:
            dump_file: 内存转储文件路径
            
        Returns:
            registry: 注册表信息字典
        """
        registry = {
            "hives": [],
            "keys": {},
        }
        
        # 提取注册表配置单元列表
        success, output, data = self._run_volatility_command(
            "windows.registry.hivelist.HiveList",
            dump_file,
            output_format="json",
        )
        
        if success and data:
            if isinstance(data, list):
                registry["hives"] = data
            elif isinstance(data, dict) and "rows" in data:
                registry["hives"] = data["rows"]
        
        return registry

    def extract_all_features(
        self,
        dump_file: str,
        save_output: bool = True,
    ) -> Dict[str, Any]:
        """
        提取所有可用特征.
        
        Args:
            dump_file: 内存转储文件路径
            save_output: 是否保存输出到文件
            
        Returns:
            features: 所有特征的字典
        """
        features = {
            "processes": [],
            "dlls": [],
            "services": [],
            "network_connections": [],
            "registry": {},
        }
        
        logger.info(f"开始提取特征: {dump_file}")
        
        # 提取进程
        logger.info("提取进程列表...")
        features["processes"] = self.extract_processes(dump_file)
        logger.info(f"提取了 {len(features['processes'])} 个进程")
        
        # 提取DLL
        logger.info("提取DLL列表...")
        features["dlls"] = self.extract_dlls(dump_file)
        logger.info(f"提取了 {len(features['dlls'])} 个DLL")
        
        # 提取服务
        logger.info("提取服务列表...")
        features["services"] = self.extract_services(dump_file)
        logger.info(f"提取了 {len(features['services'])} 个服务")
        
        # 提取网络连接
        logger.info("提取网络连接...")
        features["network_connections"] = self.extract_network_connections(dump_file)
        logger.info(f"提取了 {len(features['network_connections'])} 个网络连接")
        
        # 提取注册表
        logger.info("提取注册表...")
        features["registry"] = self.extract_registry(dump_file)
        logger.info(f"提取了 {len(features['registry']['hives'])} 个注册表配置单元")
        
        # 保存输出
        if save_output:
            output_file = self.output_dir / f"{Path(dump_file).stem}_features.json"
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(features, f, indent=2, ensure_ascii=False, default=str)
            logger.info(f"特征已保存到: {output_file}")
        
        return features

    def list_available_plugins(self) -> List[str]:
        """列出可用的Volatility插件."""
        if self.volatility_path is None:
            return []
        
        try:
            if self.volatility_path in ["volatility3", "volatility"]:
                cmd = ["python", "-m", self.volatility_path.replace("3", ""), "--help"]
            else:
                cmd = [self.volatility_path, "--help"]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=10,
            )
            
            # 解析输出，提取插件列表
            plugins = []
            # 这里需要根据实际输出格式解析
            # 占位实现
            
            return plugins
        except Exception as e:
            logger.error(f"列出插件失败: {e}")
            return []

