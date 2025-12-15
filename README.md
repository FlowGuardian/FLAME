# FLAME-RL: 基于多模态小语言模型与可验证奖励强化学习的无文件恶意攻击检测

FLAME-RL是一个用于无文件恶意攻击检测的完整系统，通过虚拟机内存分析、多模态特征构建和强化学习训练，实现对无文件恶意攻击的准确检测。

## 目录结构

```
FlAME/
├── feature_extract/              # 无文件恶意攻击特征提取
│   ├── sample_collector.py      # 样本收集模块
│   ├── cnc_detector.py          # CnC服务器检测模块
│   ├── vm_manager.py            # 虚拟机管理模块
│   ├── memory_dump.py           # 内存转储提取模块
│   ├── volatility_integration.py # Volatility集成模块
│   ├── feature_extractor.py     # 特征提取模块
│   └── main_pipeline.py         # 特征提取主流程
├── multi-modal_behavior_construction/  # 多模态行为数据构建
│   ├── b2m_mapping.py           # B2M映射算法
│   ├── lle_reduction.py         # LLE降维算法
│   ├── morphology.py            # 形态学处理
│   ├── entropy_calc.py          # 熵值计算
│   └── multimodal_builder.py    # 多模态构建器
├── model/                        # 轻量化多模态模型
│   ├── siglip2_encoder.py       # SigLIP-2视觉编码器
│   ├── vit_slim.py              # ViT-Slim小语言模型
│   ├── multimodal_vit_slim.py   # 多模态融合模型
│   └── pruning.py               # 模型剪枝工具
├── openrlhf/                     # 强化学习框架（OpenRLHF）
├── run_pipeline.py              # 完整流程运行脚本
├── train_rl.py                  # RL训练脚本
├── run_pipeline.sh              # 流程运行Shell脚本
├── train_rl.sh                  # 训练Shell脚本
└── requirements.txt             # 依赖包列表
```

## 系统架构

FLAME-RL系统采用三阶段流水线架构：

```
特征提取 (feature_extract)
    ↓
多模态行为数据构建 (multi-modal_behavior_construction)
    ↓
模型训练与推理 (model + openrlhf)
```

### 1. 特征提取阶段

从虚拟机内存转储中提取无文件恶意攻击特征：

- **样本收集**: 收集恶意软件和非恶意软件样本
- **CnC检测**: 检测命令和控制服务器活动状态
- **虚拟机管理**: 使用VMWare创建快照并执行样本
- **内存转储**: 从快照中提取内存转储
- **Volatility分析**: 使用Volatility提取进程、DLL、服务、网络连接、注册表等特征
- **特征格式化**: 将特征转换为二进制数据格式

### 2. 多模态行为数据构建阶段

将二进制特征转换为多模态表示：

- **B2M映射**: 将二进制数据映射为灰度图像
- **LLE降维**: 非线性降维保持局部结构
- **形态学处理**: 增强图像可读性
- **熵值计算**: 提取二进制熵值特征

### 3. 模型训练与推理阶段

使用轻量化多模态模型进行检测：

- **SigLIP-2视觉编码器**: 轻量化视觉特征提取
- **ViT-Slim小语言模型**: 精简Transformer结构
- **多模态融合**: 单流跨模态注意力机制
- **强化学习训练**: 使用OpenRLHF进行RL训练

## 安装

### 环境要求

- **Python** ≥ 3.10
- **CUDA** ≥ 11.8 (可选，用于GPU加速)
- **VMWare Workstation** (用于虚拟机管理，可选)
- **Volatility3** (用于内存分析)

### 安装步骤

```bash
# 1. 克隆仓库
git clone <this-repo-url>
cd FlAME

# 2. 创建虚拟环境
conda create -n flame python=3.10 -y
conda activate flame

# 3. 安装依赖
pip install -r requirements.txt

# 4. 安装Volatility3（如果未安装）
pip install volatility3

# 5. 安装OpenRLHF（如果需要）
# OpenRLHF已包含在项目中，无需额外安装
```

### 可选依赖

```bash
# VMWare集成（如果需要）
pip install pyvmomi

# GPU支持（如果需要）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## 快速开始

### 1. 准备数据

首先准备恶意软件和良性软件样本：

```bash
# 创建样本目录
mkdir -p malicious_samples benign_samples

# 将样本文件放入对应目录
# malicious_samples/  - 恶意软件样本
# benign_samples/     - 良性软件样本
```

### 2. 运行完整流程

使用提供的脚本运行完整流程：

```bash
# 方式1: 使用Shell脚本（推荐）
bash run_pipeline.sh

# 方式2: 使用Python脚本
python run_pipeline.py \
    --malicious_dir ./malicious_samples \
    --benign_dir ./benign_samples \
    --vm_name Windows7_VM \
    --execution_time 30 \
    --max_samples 10 \
    --device cpu
```

### 3. 训练模型

使用提取的多模态特征训练模型：

```bash
# 方式1: 使用Shell脚本（推荐）
bash train_rl.sh

# 方式2: 使用Python脚本
python train_rl.py \
    --multimodal_dir ./multimodal_features \
    --output_dir ./ckpt/flame_rl \
    --train_batch_size 8 \
    --max_epochs 10 \
    --actor_learning_rate 1e-5 \
    --bf16
```

## 详细使用说明

### 特征提取

#### 单独使用特征提取模块

```python
from feature_extract import FilelessMalwareFeatureExtractor

# 创建特征提取器
extractor = FilelessMalwareFeatureExtractor(
    sample_dir="./samples",
    vm_dir="./vms",
    dump_dir="./memory_dumps",
    output_dir="./extracted_features",
)

# 收集样本
malicious_samples, benign_samples = extractor.collect_samples(
    malicious_dir="./malicious_samples",
    benign_dir="./benign_samples",
)

# 处理样本
features = extractor.process_sample(
    sample=malicious_samples[0],
    vm_name="Windows7_VM",
    execution_time=30,
)
```

#### 虚拟机配置

在使用虚拟机管理功能前，需要：

1. **安装VMWare Workstation**
2. **创建Windows 7虚拟机**
3. **注册虚拟机**:

```python
from feature_extract import VMManager

vm_manager = VMManager(vm_dir="./vms")
vm_info = vm_manager.register_vm(
    vm_name="Windows7_VM",
    vmx_path="./vms/Windows7_VM/Windows7_VM.vmx",
    os_type="windows7",
)

# 创建干净快照
vm_manager.create_snapshot(
    vm_name="Windows7_VM",
    snapshot_name="clean_snapshot",
    description="干净的系统状态",
)
```

### 多模态特征构建

#### 单独使用多模态构建模块

```python
from multi_modal_behavior_construction import MultimodalBehaviorBuilder
import numpy as np

# 创建多模态构建器
builder = MultimodalBehaviorBuilder(
    auto_image_size=True,
    lle_n_components=2,
    morphology_operation="opening",
)

# 二进制数据（来自特征提取）
binary_data = np.random.randint(0, 256, size=100000, dtype=np.uint8)

# 构建多模态特征
features = builder.build_multimodal_features(
    binary_data,
    apply_lle=True,
    apply_morphology=True,
    calculate_entropy=True,
)

# 访问特征
gray_image = features['gray_image_processed']
entropy_value = features['entropy']
```

### 模型使用

#### 单独使用模型

```python
from model import MultimodalViTSlim, MultimodalConfig
import torch

# 创建模型
config = MultimodalConfig()
model = MultimodalViTSlim(config)
model.eval()

# 准备输入
images = torch.randn(1, 1, 224, 224)  # (B, C, H, W)
input_ids = torch.zeros(1, 1, dtype=torch.long)  # (B, L)

# 推理
with torch.no_grad():
    hidden_states, logs = model(
        input_ids=input_ids,
        images=images,
    )
```

## 完整流程示例

### 端到端流程

```python
from run_pipeline import FLAMEPipeline

# 创建管道
pipeline = FLAMEPipeline(
    sample_dir="./samples",
    vm_dir="./vms",
    dump_dir="./memory_dumps",
    feature_extract_dir="./extracted_features",
    multimodal_dir="./multimodal_features",
    output_dir="./pipeline_output",
)

# 运行完整流程
pipeline.run_full_pipeline(
    malicious_dir="./malicious_samples",
    benign_dir="./benign_samples",
    vm_name="Windows7_VM",
    execution_time=30,
    max_samples=10,
    device="cpu",
)
```

### 分步骤执行

```python
# 步骤1: 特征提取
features_list = pipeline.extract_features(
    malicious_dir="./malicious_samples",
    benign_dir="./benign_samples",
    vm_name="Windows7_VM",
    execution_time=30,
)

# 步骤2: 构建多模态特征
multimodal_features_list = pipeline.build_multimodal_features(features_list)

# 步骤3: 准备模型输入
model_inputs = pipeline.prepare_model_inputs(multimodal_features_list)

# 步骤4: 运行推理
predictions = pipeline.run_inference(model_inputs, device="cpu")

# 步骤5: 保存结果
pipeline.save_results(predictions, multimodal_features_list)
```

## 训练配置

### 基础训练

```bash
python train_rl.py \
    --multimodal_dir ./multimodal_features \
    --output_dir ./ckpt/flame_rl \
    --train_batch_size 8 \
    --max_epochs 10 \
    --actor_learning_rate 1e-5
```

### 使用预训练模型

```bash
python train_rl.py \
    --multimodal_dir ./multimodal_features \
    --output_dir ./ckpt/flame_rl \
    --pretrain ./pretrained_model \
    --lora_rank 16 \
    --lora_alpha 32
```

### 多GPU训练

```bash
# 使用DeepSpeed ZeRO
deepspeed train_rl.py \
    --multimodal_dir ./multimodal_features \
    --output_dir ./ckpt/flame_rl \
    --zero_stage 2 \
    --bf16
```

## 数据集

本项目主要使用以下数据集：

- **VirusShare**: [https://virusshare.com/about](https://virusshare.com/about)
- **VisUnpack**: [https://arxiv.org/pdf/2501.06071v1](https://arxiv.org/pdf/2501.06071v1)
- **PowerEdge-ATTACK**: 由于工业电力基础设施的敏感性和严格的企业数据保护政策，该数据集包含专有和隐私敏感信息，因此无法公开发布。

预处理后的数据存储在 `datasets/` 目录下。

## 配置说明

### 特征提取配置

在 `run_pipeline.py` 中可以配置：

- `--execution_time`: 样本执行时间（秒）
- `--max_samples`: 最大处理样本数
- `--vm_name`: 虚拟机名称
- `--skip_extraction`: 跳过特征提取，使用已有特征

### 多模态构建配置

- `--image_height`: 图像高度
- `--image_width`: 图像宽度
- `--auto_image_size`: 自动计算图像尺寸

### 模型配置

模型配置在 `model/config.py` 中定义，可以调整：

- 视觉编码器参数（`VisualEncoderConfig`）
- 文本模型参数（`ViTSlimConfig`）
- 多模态融合参数（`MultimodalConfig`）

## 故障排除

### 常见问题

1. **VMWare未找到**
   - 确保已安装VMWare Workstation
   - 检查VMWare路径配置
   - 手动指定 `vmware_path` 参数

2. **Volatility执行失败**
   - 检查Volatility是否正确安装
   - 确认profile配置正确（如 `Win7SP1x64`）
   - 查看Volatility错误日志

3. **内存不足**
   - 减少批次大小（`--train_batch_size`）
   - 使用梯度累积
   - 启用梯度检查点（`--gradient_checkpointing`）

4. **CUDA错误**
   - 检查CUDA版本兼容性
   - 使用CPU模式（`--device cpu`）
   - 检查GPU内存使用情况

## 性能优化

### 加速训练

1. **使用混合精度训练**:
   ```bash
   --bf16
   ```

2. **使用DeepSpeed ZeRO**:
   ```bash
   --zero_stage 2
   ```

3. **使用LoRA微调**:
   ```bash
   --lora_rank 16 --lora_alpha 32
   ```

### 内存优化

1. **启用梯度检查点**:
   ```bash
   --gradient_checkpointing
   ```

2. **减少批次大小**:
   ```bash
   --train_batch_size 4
   ```

3. **使用4位量化**:
   ```bash
   --load_in_4bit
   ```

## 贡献

欢迎贡献代码、报告问题或提出建议。请遵循以下步骤：

1. Fork本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启Pull Request

## 许可证

本项目采用MIT许可证。详见 `LICENSE` 文件。

## 引用

如果您使用本项目，请引用：

```bibtex
@article{flame2024,
  title={FLAME-RL: Fileless Malware Detection via Multimodal Small Language Models and Verifiable Reward Reinforcement Learning},
  author={Your Name},
  journal={Journal Name},
  year={2024}
}
```

## 联系方式

如有问题或建议，请通过以下方式联系：

- 提交Issue: [GitHub Issues](https://github.com/your-repo/issues)
- 邮箱: your-email@example.com

## 致谢

感谢以下项目和工具：

- [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) - 强化学习框架
- [Volatility](https://github.com/volatilityfoundation/volatility3) - 内存分析框架
- [Transformers](https://github.com/huggingface/transformers) - 预训练模型库
