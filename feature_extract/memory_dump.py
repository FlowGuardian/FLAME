"""内存转储提取模块.

从虚拟机快照中提取内存转储文件。
"""

import os
import subprocess
import shutil
from typing import Optional, Tuple
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class MemoryDumpExtractor:
    """内存转储提取器.
    
    从VMWare虚拟机快照中提取内存转储文件，用于后续的Volatility分析。
    """

    def __init__(
        self,
        dump_dir: str = "./memory_dumps",
        vmware_path: Optional[str] = None,
    ):
        """
        Args:
            dump_dir: 内存转储文件存储目录
            vmware_path: VMWare路径（如果为None，自动检测）
        """
        self.dump_dir = Path(dump_dir)
        self.dump_dir.mkdir(parents=True, exist_ok=True)
        self.vmware_path = vmware_path

    def _find_vmware_path(self) -> Optional[str]:
        """查找VMWare路径."""
        # Windows路径
        possible_paths = [
            r"C:\Program Files (x86)\VMware\VMware Workstation",
            r"C:\Program Files\VMware\VMware Workstation",
        ]
        
        for base_path in possible_paths:
            vmware_path = Path(base_path)
            if vmware_path.exists():
                return str(vmware_path)
        
        return None

    def extract_from_snapshot(
        self,
        vmx_path: str,
        snapshot_name: str,
        output_filename: Optional[str] = None,
    ) -> Optional[str]:
        """
        从虚拟机快照中提取内存转储.
        
        Args:
            vmx_path: .vmx文件路径
            snapshot_name: 快照名称
            output_filename: 输出文件名（如果为None，自动生成）
            
        Returns:
            dump_path: 内存转储文件路径，如果失败返回None
        """
        vmx_path = Path(vmx_path)
        if not vmx_path.exists():
            logger.error(f"VMX文件不存在: {vmx_path}")
            return None
        
        # 查找快照文件
        vm_dir = vmx_path.parent
        snapshot_file = vm_dir / f"{snapshot_name}.vmsn"
        
        if not snapshot_file.exists():
            logger.error(f"快照文件不存在: {snapshot_file}")
            return None
        
        # 生成输出文件名
        if output_filename is None:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"memory_dump_{snapshot_name}_{timestamp}.raw"
        
        output_path = self.dump_dir / output_filename
        
        # 方法1: 直接从快照文件提取（如果支持）
        # VMWare快照文件通常包含内存转储
        try:
            # 尝试复制快照文件作为内存转储
            # 注意：实际实现可能需要使用VMWare工具提取
            shutil.copy2(snapshot_file, output_path)
            logger.info(f"从快照提取内存转储: {output_path}")
            return str(output_path)
        except Exception as e:
            logger.error(f"提取内存转储失败: {e}")
        
        # 方法2: 使用VMWare工具提取
        # 这需要VMWare Workstation Pro版本支持
        try:
            success = self._extract_with_vmware_tool(
                vmx_path,
                snapshot_name,
                output_path,
            )
            if success:
                return str(output_path)
        except Exception as e:
            logger.error(f"使用VMWare工具提取失败: {e}")
        
        return None

    def _extract_with_vmware_tool(
        self,
        vmx_path: Path,
        snapshot_name: str,
        output_path: Path,
    ) -> bool:
        """
        使用VMWare工具提取内存转储.
        
        注意：这需要VMWare Workstation Pro版本，并且可能需要特定的命令行工具。
        """
        # 查找VMWare工具
        vmware_base = self._find_vmware_path()
        if vmware_base is None:
            logger.warning("未找到VMWare工具，使用备用方法")
            return False
        
        # 尝试使用vmware-vdiskmanager或其他工具
        # 实际实现取决于VMWare版本和可用工具
        
        # 占位实现：直接复制快照文件
        snapshot_file = vmx_path.parent / f"{snapshot_name}.vmsn"
        if snapshot_file.exists():
            try:
                shutil.copy2(snapshot_file, output_path)
                return True
            except Exception as e:
                logger.error(f"复制快照文件失败: {e}")
        
        return False

    def extract_from_running_vm(
        self,
        vmx_path: str,
        output_filename: Optional[str] = None,
    ) -> Optional[str]:
        """
        从正在运行的虚拟机中提取内存转储.
        
        Args:
            vmx_path: .vmx文件路径
            output_filename: 输出文件名
            
        Returns:
            dump_path: 内存转储文件路径
        """
        vmx_path = Path(vmx_path)
        if not vmx_path.exists():
            logger.error(f"VMX文件不存在: {vmx_path}")
            return None
        
        # 生成输出文件名
        if output_filename is None:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"memory_dump_running_{timestamp}.raw"
        
        output_path = self.dump_dir / output_filename
        
        # 使用VMWare工具提取运行中虚拟机的内存
        # 这通常需要VMWare Workstation Pro
        try:
            # 查找vmrun工具
            vmware_base = self._find_vmware_path()
            if vmware_base:
                vmrun_path = Path(vmware_base) / "vmrun.exe"
                if not vmrun_path.exists():
                    vmrun_path = Path(vmware_base) / "vmrun"
                
                if vmrun_path.exists():
                    # 使用vmrun提取内存（如果支持）
                    # 注意：实际命令可能因VMWare版本而异
                    command = [
                        str(vmrun_path),
                        "-T",
                        "ws",
                        "saveMemory",
                        str(vmx_path),
                        str(output_path),
                    ]
                    
                    result = subprocess.run(
                        command,
                        capture_output=True,
                        text=True,
                        timeout=300,
                    )
                    
                    if result.returncode == 0:
                        logger.info(f"提取内存转储: {output_path}")
                        return str(output_path)
                    else:
                        logger.error(f"提取内存转储失败: {result.stderr}")
        
        except Exception as e:
            logger.error(f"提取内存转储异常: {e}")
        
        return None

    def list_dumps(self) -> list:
        """列出所有内存转储文件."""
        dumps = []
        for file_path in self.dump_dir.glob("*.raw"):
            dumps.append(str(file_path))
        for file_path in self.dump_dir.glob("*.vmem"):
            dumps.append(str(file_path))
        for file_path in self.dump_dir.glob("*.dmp"):
            dumps.append(str(file_path))
        return dumps

    def cleanup_old_dumps(self, keep_days: int = 7):
        """
        清理旧的内存转储文件.
        
        Args:
            keep_days: 保留天数
        """
        import time
        
        current_time = time.time()
        cutoff_time = current_time - (keep_days * 24 * 60 * 60)
        
        removed_count = 0
        for file_path in self.dump_dir.glob("*"):
            if file_path.is_file():
                file_time = file_path.stat().st_mtime
                if file_time < cutoff_time:
                    try:
                        file_path.unlink()
                        removed_count += 1
                    except Exception as e:
                        logger.error(f"删除文件失败 {file_path}: {e}")
        
        logger.info(f"清理了 {removed_count} 个旧的内存转储文件")


