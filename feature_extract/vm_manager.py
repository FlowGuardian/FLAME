"""虚拟机管理模块.

使用VMWare Workstation管理虚拟机，创建快照并提取内存转储。
"""

import os
import subprocess
import json
import time
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class VMInfo:
    """虚拟机信息."""
    vm_name: str
    vm_path: str
    vmx_path: str
    os_type: str
    snapshot_name: Optional[str] = None
    snapshot_path: Optional[str] = None
    is_running: bool = False
    metadata: Dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class VMManager:
    """VMWare虚拟机管理器.
    
    管理VMWare Workstation虚拟机，包括创建快照、提取内存转储等操作。
    """

    def __init__(
        self,
        vmware_path: Optional[str] = None,
        vm_dir: str = "./vms",
        default_os: str = "windows7",
    ):
        """
        Args:
            vmware_path: VMWare Workstation可执行文件路径
            vm_dir: 虚拟机存储目录
            default_os: 默认操作系统类型
        """
        # 自动检测VMWare路径
        if vmware_path is None:
            vmware_path = self._find_vmware_path()
        
        self.vmware_path = vmware_path
        self.vm_dir = Path(vm_dir)
        self.vm_dir.mkdir(parents=True, exist_ok=True)
        self.default_os = default_os
        
        # 虚拟机信息数据库
        self.vms: Dict[str, VMInfo] = {}

    def _find_vmware_path(self) -> Optional[str]:
        """自动查找VMWare Workstation路径."""
        # Windows常见路径
        possible_paths = [
            r"C:\Program Files (x86)\VMware\VMware Workstation\vmware.exe",
            r"C:\Program Files\VMware\VMware Workstation\vmware.exe",
            r"C:\Program Files (x86)\VMware\VMware Workstation\vmrun.exe",
            r"C:\Program Files\VMware\VMware Workstation\vmrun.exe",
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                return path
        
        # Linux/Mac路径
        possible_paths = [
            "/usr/bin/vmrun",
            "/usr/local/bin/vmrun",
            "/Applications/VMware Fusion.app/Contents/Library/vmrun",
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                return path
        
        logger.warning("未找到VMWare Workstation，某些功能可能不可用")
        return None

    def _run_vmware_command(
        self,
        command: List[str],
        timeout: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """
        执行VMWare命令.
        
        Args:
            command: 命令列表
            timeout: 超时时间（秒）
            
        Returns:
            (success, output): 是否成功，输出信息
        """
        if self.vmware_path is None:
            return False, "VMWare未安装或路径未找到"
        
        try:
            # 使用vmrun命令
            if "vmrun" in self.vmware_path.lower() or "vmrun.exe" in self.vmware_path.lower():
                full_command = [self.vmware_path] + command
            else:
                # 尝试使用vmrun
                vmrun_path = str(Path(self.vmware_path).parent / "vmrun")
                if not os.path.exists(vmrun_path):
                    vmrun_path = str(Path(self.vmware_path).parent / "vmrun.exe")
                if os.path.exists(vmrun_path):
                    full_command = [vmrun_path] + command
                else:
                    return False, "无法找到vmrun命令"
            
            result = subprocess.run(
                full_command,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            
            success = result.returncode == 0
            output = result.stdout + result.stderr
            
            return success, output
        except subprocess.TimeoutExpired:
            return False, f"命令执行超时（{timeout}秒）"
        except Exception as e:
            return False, f"命令执行失败: {e}"

    def register_vm(
        self,
        vm_name: str,
        vmx_path: str,
        os_type: Optional[str] = None,
    ) -> VMInfo:
        """
        注册虚拟机.
        
        Args:
            vm_name: 虚拟机名称
            vmx_path: .vmx文件路径
            os_type: 操作系统类型
            
        Returns:
            vm_info: 虚拟机信息
        """
        if not os.path.exists(vmx_path):
            raise FileNotFoundError(f"VMX文件不存在: {vmx_path}")
        
        vm_info = VMInfo(
            vm_name=vm_name,
            vm_path=str(Path(vmx_path).parent),
            vmx_path=vmx_path,
            os_type=os_type or self.default_os,
        )
        
        self.vms[vm_name] = vm_info
        logger.info(f"注册虚拟机: {vm_name}")
        
        return vm_info

    def list_vms(self) -> List[str]:
        """列出所有已注册的虚拟机."""
        return list(self.vms.keys())

    def get_vm_info(self, vm_name: str) -> Optional[VMInfo]:
        """获取虚拟机信息."""
        return self.vms.get(vm_name)

    def start_vm(self, vm_name: str, gui: bool = False) -> bool:
        """
        启动虚拟机.
        
        Args:
            vm_name: 虚拟机名称
            gui: 是否显示GUI界面
            
        Returns:
            success: 是否成功
        """
        vm_info = self.get_vm_info(vm_name)
        if vm_info is None:
            logger.error(f"虚拟机未注册: {vm_name}")
            return False
        
        command = ["start", vm_info.vmx_path]
        if not gui:
            command.append("nogui")
        
        success, output = self._run_vmware_command(command, timeout=60)
        
        if success:
            vm_info.is_running = True
            logger.info(f"启动虚拟机: {vm_name}")
        else:
            logger.error(f"启动虚拟机失败 {vm_name}: {output}")
        
        return success

    def stop_vm(self, vm_name: str, mode: str = "soft") -> bool:
        """
        停止虚拟机.
        
        Args:
            vm_name: 虚拟机名称
            mode: 停止模式（'soft'软停止, 'hard'硬停止）
            
        Returns:
            success: 是否成功
        """
        vm_info = self.get_vm_info(vm_name)
        if vm_info is None:
            logger.error(f"虚拟机未注册: {vm_name}")
            return False
        
        command = ["stop", vm_info.vmx_path, mode]
        success, output = self._run_vmware_command(command, timeout=60)
        
        if success:
            vm_info.is_running = False
            logger.info(f"停止虚拟机: {vm_name}")
        else:
            logger.error(f"停止虚拟机失败 {vm_name}: {output}")
        
        return success

    def create_snapshot(
        self,
        vm_name: str,
        snapshot_name: str,
        description: str = "",
    ) -> bool:
        """
        创建虚拟机快照.
        
        Args:
            vm_name: 虚拟机名称
            snapshot_name: 快照名称
            description: 快照描述
            
        Returns:
            success: 是否成功
        """
        vm_info = self.get_vm_info(vm_name)
        if vm_info is None:
            logger.error(f"虚拟机未注册: {vm_name}")
            return False
        
        command = [
            "snapshot",
            vm_info.vmx_path,
            snapshot_name,
        ]
        
        if description:
            command.append(description)
        
        success, output = self._run_vmware_command(command, timeout=300)
        
        if success:
            vm_info.snapshot_name = snapshot_name
            vm_info.snapshot_path = str(Path(vm_info.vm_path) / f"{snapshot_name}.vmsn")
            logger.info(f"创建快照: {vm_name} -> {snapshot_name}")
        else:
            logger.error(f"创建快照失败 {vm_name}: {output}")
        
        return success

    def revert_to_snapshot(
        self,
        vm_name: str,
        snapshot_name: str,
    ) -> bool:
        """
        恢复到指定快照.
        
        Args:
            vm_name: 虚拟机名称
            snapshot_name: 快照名称
            
        Returns:
            success: 是否成功
        """
        vm_info = self.get_vm_info(vm_name)
        if vm_info is None:
            logger.error(f"虚拟机未注册: {vm_name}")
            return False
        
        # 先停止虚拟机
        if vm_info.is_running:
            self.stop_vm(vm_name, mode="hard")
            time.sleep(2)
        
        command = [
            "revertToSnapshot",
            vm_info.vmx_path,
            snapshot_name,
        ]
        
        success, output = self._run_vmware_command(command, timeout=300)
        
        if success:
            logger.info(f"恢复到快照: {vm_name} -> {snapshot_name}")
        else:
            logger.error(f"恢复快照失败 {vm_name}: {output}")
        
        return success

    def list_snapshots(self, vm_name: str) -> List[str]:
        """
        列出虚拟机的所有快照.
        
        Args:
            vm_name: 虚拟机名称
            
        Returns:
            snapshot_names: 快照名称列表
        """
        vm_info = self.get_vm_info(vm_name)
        if vm_info is None:
            logger.error(f"虚拟机未注册: {vm_name}")
            return []
        
        command = ["listSnapshots", vm_info.vmx_path]
        success, output = self._run_vmware_command(command)
        
        if success:
            # 解析输出（格式可能因VMWare版本而异）
            snapshots = []
            for line in output.split("\n"):
                line = line.strip()
                if line and not line.startswith("Total snapshots"):
                    snapshots.append(line)
            return snapshots
        else:
            logger.error(f"列出快照失败 {vm_name}: {output}")
            return []

    def execute_in_vm(
        self,
        vm_name: str,
        command: str,
        wait: bool = True,
    ) -> Tuple[bool, str]:
        """
        在虚拟机中执行命令.
        
        Args:
            vm_name: 虚拟机名称
            command: 要执行的命令
            wait: 是否等待命令完成
            
        Returns:
            (success, output): 是否成功，输出信息
        """
        vm_info = self.get_vm_info(vm_name)
        if vm_info is None:
            return False, "虚拟机未注册"
        
        if not vm_info.is_running:
            return False, "虚拟机未运行"
        
        cmd = [
            "runProgramInGuest",
            vm_info.vmx_path,
            "-interactive",
            command,
        ]
        
        if wait:
            cmd.append("-wait")
        
        return self._run_vmware_command(cmd, timeout=300)


