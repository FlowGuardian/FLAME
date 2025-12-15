# 无文件恶意攻击特征提取模块

本模块实现了FLAME-RL系统中的无文件恶意攻击特征提取功能，通过虚拟机快照和内存分析技术提取恶意软件行为特征。

## 功能模块

### 1. 样本收集 (`sample_collector.py`)

收集和管理恶意软件和非恶意软件样本。

**主要功能：**
- 添加样本到数据库
- 计算文件哈希值（MD5, SHA1, SHA256）
- 扫描目录批量添加样本
- 样本信息管理和查询

**使用示例：**
```python
from feature_extract import SampleCollector

# 创建样本收集器
collector = SampleCollector(sample_dir="./samples")

# 添加单个样本
sample_info = collector.add_sample(
    file_path="./malware.exe",
    sample_type="malicious",
    source="test_collection",
)

# 扫描目录批量添加
malicious_samples = collector.scan_directory(
    directory="./malicious_samples",
    sample_type="malicious",
    recursive=True,
)

# 获取统计信息
stats = collector.get_statistics()
print(f"总样本数: {stats['total_samples']}")
```

### 2. CnC服务器检测 (`cnc_detector.py`)

检测命令和控制（Command and Control）服务器是否处于活动状态。

**主要功能：**
- DNS解析检查
- TCP连接检查
- HTTP/HTTPS连接检查
- 批量服务器检测

**使用示例：**
```python
from feature_extract import CNCDetector

# 创建检测器
detector = CNCDetector(timeout=5)

# 检测单个服务器
cnc_info = detector.detect_cnc_server(
    server_address="example.com",
    port=443,
    protocol="https",
)

print(f"服务器活动状态: {cnc_info.is_active}")
print(f"响应时间: {cnc_info.response_time}秒")

# 批量检测
server_list = [
    {"address": "malicious-cnc.com", "port": 80, "protocol": "http"},
    {"address": "192.168.1.100", "port": 4444, "protocol": "tcp"},
]
results = detector.detect_multiple_servers(server_list)
```

### 3. 虚拟机管理 (`vm_manager.py`)

使用VMWare Workstation管理虚拟机，创建快照等操作。

**主要功能：**
- 注册虚拟机
- 启动/停止虚拟机
- 创建/恢复快照
- 在虚拟机中执行命令

**使用示例：**
```python
from feature_extract import VMManager

# 创建虚拟机管理器
vm_manager = VMManager(vm_dir="./vms")

# 注册虚拟机
vm_info = vm_manager.register_vm(
    vm_name="Windows7_VM",
    vmx_path="./vms/Windows7_VM/Windows7_VM.vmx",
    os_type="windows7",
)

# 启动虚拟机
vm_manager.start_vm("Windows7_VM", gui=False)

# 创建快照
vm_manager.create_snapshot(
    vm_name="Windows7_VM",
    snapshot_name="before_execution",
    description="执行样本前的干净状态",
)

# 在虚拟机中执行命令
success, output = vm_manager.execute_in_vm(
    vm_name="Windows7_VM",
    command="notepad.exe",
    wait=False,
)
```

### 4. 内存转储提取 (`memory_dump.py`)

从虚拟机快照中提取内存转储文件。

**主要功能：**
- 从快照提取内存转储
- 从运行中的虚拟机提取内存转储
- 内存转储文件管理

**使用示例：**
```python
from feature_extract import MemoryDumpExtractor

# 创建提取器
extractor = MemoryDumpExtractor(dump_dir="./memory_dumps")

# 从快照提取内存转储
dump_file = extractor.extract_from_snapshot(
    vmx_path="./vms/Windows7_VM/Windows7_VM.vmx",
    snapshot_name="before_execution",
    output_filename="sample_memory.raw",
)

print(f"内存转储文件: {dump_file}")
```

### 5. Volatility集成 (`volatility_integration.py`)

使用Volatility框架从内存转储中提取特征信息。

**支持的插件：**
- `windows.pslist.PsList` - 进程列表
- `windows.dlllist.DllList` - DLL列表
- `windows.svcscan.SvcScan` - 服务列表
- `windows.netscan.NetScan` - 网络连接
- `windows.registry.hivelist.HiveList` - 注册表配置单元

**使用示例：**
```python
from feature_extract import VolatilityExtractor

# 创建Volatility提取器
extractor = VolatilityExtractor(
    profile="Win7SP1x64",
    output_dir="./volatility_output",
)

# 提取所有特征
features = extractor.extract_all_features(
    dump_file="./memory_dumps/sample_memory.raw",
    save_output=True,
)

print(f"进程数: {len(features['processes'])}")
print(f"DLL数: {len(features['dlls'])}")
print(f"服务数: {len(features['services'])}")
print(f"网络连接数: {len(features['network_connections'])}")

# 单独提取特定特征
processes = extractor.extract_processes(dump_file)
dlls = extractor.extract_dlls(dump_file, pid=1234)
```

### 6. 特征提取 (`feature_extractor.py`)

从Volatility提取的原始数据中提取结构化特征，并转换为二进制格式。

**主要功能：**
- 提取进程特征
- 提取DLL特征
- 提取服务特征
- 提取网络连接特征
- 提取注册表特征
- 转换为二进制数据块

**使用示例：**
```python
from feature_extract import FeatureExtractor

# 创建特征提取器
extractor = FeatureExtractor()

# 从Volatility特征中提取结构化特征
extracted_features = extractor.extract_all_features(volatility_features)

# 访问各个特征
processes = extracted_features["processes"]
dlls = extracted_features["dlls"]
services = extracted_features["services"]
network = extracted_features["network_connections"]
registry = extracted_features["registry"]

# 获取二进制数据
binary_data = extracted_features["binary_data"]
```

### 7. 主流程整合 (`main_pipeline.py`)

整合所有模块，提供完整的特征提取流程。

**完整流程：**
1. 收集恶意软件和非恶意软件样本
2. 检测CnC服务器活动状态
3. 在虚拟机中执行样本并创建快照
4. 提取内存转储
5. 使用Volatility提取特征
6. 格式化为二进制数据

**使用示例：**
```python
from feature_extract import FilelessMalwareFeatureExtractor

# 创建特征提取器
extractor = FilelessMalwareFeatureExtractor(
    sample_dir="./samples",
    vm_dir="./vms",
    dump_dir="./memory_dumps",
    output_dir="./extracted_features",
    volatility_profile="Win7SP1x64",
)

# 1. 收集样本
malicious_samples, benign_samples = extractor.collect_samples(
    malicious_dir="./malicious_samples",
    benign_dir="./benign_samples",
)

# 2. 检测CnC服务器（可选）
server_list = [
    {"address": "suspicious-server.com", "port": 443, "protocol": "https"},
]
cnc_servers = extractor.detect_cnc_servers(server_list)

# 3. 处理单个样本
features = extractor.process_sample(
    sample=malicious_samples[0],
    vm_name="Windows7_VM",
    execution_time=30,  # 执行30秒后创建快照
)

# 4. 批量处理样本
all_features = extractor.process_batch_samples(
    samples=malicious_samples[:10],  # 处理前10个样本
    vm_name="Windows7_VM",
    execution_time=30,
)

# 5. 获取统计信息
stats = extractor.get_statistics()
print(f"提取的特征数: {stats['extracted_features']}")
```

## 完整工作流程示例

```python
from feature_extract import FilelessMalwareFeatureExtractor

# 初始化
extractor = FilelessMalwareFeatureExtractor(
    sample_dir="./samples",
    vm_dir="./vms",
    dump_dir="./memory_dumps",
    output_dir="./extracted_features",
)

# 步骤1: 收集样本
malicious_samples, benign_samples = extractor.collect_samples(
    malicious_dir="./malware_samples",
    benign_dir="./benign_samples",
)

# 步骤2: 注册虚拟机（如果尚未注册）
from feature_extract import VMManager
vm_manager = extractor.vm_manager
vm_info = vm_manager.register_vm(
    vm_name="Windows7_VM",
    vmx_path="./vms/Windows7_VM/Windows7_VM.vmx",
    os_type="windows7",
)

# 步骤3: 创建初始干净快照
vm_manager.create_snapshot(
    vm_name="Windows7_VM",
    snapshot_name="clean_snapshot",
    description="干净的系统状态",
)

# 步骤4: 处理每个样本
for sample in malicious_samples[:5]:  # 处理前5个样本
    # 恢复到干净状态
    vm_manager.revert_to_snapshot("Windows7_VM", "clean_snapshot")
    
    # 处理样本
    features = extractor.process_sample(
        sample=sample,
        vm_name="Windows7_VM",
        execution_time=30,
    )
    
    if features:
        print(f"成功提取特征: {sample.sample_id}")

# 步骤5: 查看统计信息
stats = extractor.get_statistics()
print(f"处理统计: {stats}")
```

## 配置要求

### 1. VMWare Workstation

- **Windows**: 安装VMWare Workstation Pro
- **Linux**: 安装VMWare Workstation或使用VMWare Player
- **路径**: 代码会自动检测VMWare路径，或手动指定

### 2. Volatility

安装Volatility框架：

```bash
# Volatility 3 (推荐)
pip install volatility3

# 或 Volatility 2
pip install volatility
```

### 3. Python依赖

```bash
pip install numpy requests dnspython
```

### 4. 虚拟机配置

- **操作系统**: Windows 7 Service Pack 1 (推荐)
- **网络**: 配置独立的网络适配器（如TP-Link TL-WN722N）
- **快照**: 创建干净的系统快照作为基准

## 注意事项

1. **安全性**: 
   - 在隔离环境中运行恶意软件样本
   - 使用虚拟机快照保护主机系统
   - 配置独立的网络环境

2. **性能**:
   - 内存转储文件可能很大（几GB）
   - Volatility分析可能需要较长时间
   - 建议使用SSD存储以提高性能

3. **Volatility配置**:
   - 确保使用正确的profile（操作系统类型）
   - 常见profile: `Win7SP1x64`, `Win10x64`, `WinXPSP2x86`
   - 使用`volatility --info`查看支持的profile

4. **虚拟机管理**:
   - 确保虚拟机有足够的资源（内存、CPU）
   - 定期清理旧的内存转储文件
   - 使用快照管理不同状态

## 输出格式

提取的特征以两种格式保存：

1. **JSON格式** (`features_*.json`): 结构化特征数据
   - 进程信息
   - DLL信息
   - 服务信息
   - 网络连接信息
   - 注册表信息

2. **二进制格式** (`binary_*.bin`): 二进制数据块
   - 可用于后续的多模态行为数据构建
   - 可直接输入到B2M映射算法

## 与多模态行为数据构建的集成

提取的二进制特征数据可以用于 `multi-modal_behavior_construction` 模块：

```python
from feature_extract import FilelessMalwareFeatureExtractor
from multi_modal_behavior_construction import MultimodalBehaviorBuilder

# 提取特征
extractor = FilelessMalwareFeatureExtractor(...)
features = extractor.process_sample(...)

# 读取二进制数据
with open(f"extracted_features/binary_{sample.sample_id}.bin", "rb") as f:
    binary_data = f.read()

# 转换为numpy数组
import numpy as np
binary_array = np.frombuffer(binary_data, dtype=np.uint8)

# 构建多模态特征
builder = MultimodalBehaviorBuilder()
multimodal_features = builder.build_multimodal_features(binary_array)
```

## 故障排除

1. **VMWare未找到**: 
   - 检查VMWare是否已安装
   - 手动指定`vmware_path`参数

2. **Volatility执行失败**:
   - 检查profile是否正确
   - 确认内存转储文件格式正确
   - 查看Volatility错误输出

3. **内存转储提取失败**:
   - 确认快照文件存在
   - 检查VMWare权限
   - 尝试手动提取内存转储

4. **虚拟机操作失败**:
   - 确认虚拟机已正确注册
   - 检查VMWare服务是否运行
   - 查看VMWare日志文件


