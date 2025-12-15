# 多模态行为数据构建模块

本模块实现了FLAME-RL系统中的多模态行为数据构建功能，将二进制数据转换为可用于多模态模型训练的视觉和统计特征。

## 功能模块

### 1. B2M映射 (`b2m_mapping.py`)

将二进制数据映射为灰度图像矩阵。

**公式：**
```
M_{i,j} = B'_{i · w + j}
其中 i = 0, 1, ..., h-1, j = 0, 1, ..., w-1
```

**使用示例：**
```python
from feature_extraction import B2MMapper
import numpy as np

# 创建映射器
mapper = B2MMapper(auto_size=True)

# 二进制数据（示例）
binary_data = np.random.randint(0, 256, size=10000, dtype=np.uint8)

# 映射为灰度图像
gray_image, (h, w) = mapper.map_to_matrix(binary_data)
print(f"图像尺寸: {h} x {w}")
print(f"图像形状: {gray_image.shape}")
```

### 2. LLE降维 (`lle_reduction.py`)

局部线性嵌入（Locally Linear Embedding）算法，用于非线性降维。

**算法步骤：**
1. 将灰度矩阵展平为N个像素点的向量：`X = [x_1, x_2, ..., x_N]^T`
2. 对每个数据点，找到其k个最近邻：`N_i = {x_{i1}, x_{i2}, ..., x_{ik}}`
3. 计算局部线性重构权重，最小化重构误差：
   ```
   min_W sum_{i=1}^{N} || x_i - sum_{j ∈ N_i} w_{ij} x_i ||^2
   ```
4. 在低维空间中保持相同的局部权重关系：
   ```
   min_Y sum_{i=1}^{N} || y_i - sum_{j ∈ N_i} w_{ij} y_i ||^2
   ```
5. 基于权重矩阵W构造稀疏对称矩阵：`M = (I - W)^T (I - W)`
6. 求解M的最小d+1个特征值对应的特征向量

**使用示例：**
```python
from feature_extraction import LLEReducer
import numpy as np

# 创建LLE降维器
reducer = LLEReducer(n_neighbors=12, n_components=2)

# 高维数据（例如展平的图像）
high_dim_data = np.random.rand(100, 784)  # 100个样本，每个784维

# 降维
low_dim_data = reducer.fit_transform(high_dim_data)
print(f"降维后形状: {low_dim_data.shape}")  # (100, 2)
```

### 3. 形态学处理 (`morphology.py`)

提供膨胀（Dilation）、腐蚀（Erosion）等形态学操作。

**使用示例：**
```python
from feature_extraction import MorphologyProcessor
import numpy as np

# 创建形态学处理器
processor = MorphologyProcessor(
    structure_size=3,
    iterations=1,
)

# 灰度图像
gray_image = np.random.randint(0, 256, size=(224, 224), dtype=np.uint8)

# 开运算（先腐蚀后膨胀，去除噪声）
opened = processor.opening(gray_image)

# 闭运算（先膨胀后腐蚀，填充空洞）
closed = processor.closing(gray_image)

# 单独操作
eroded = processor.erode(gray_image)
dilated = processor.dilate(gray_image)
```

### 4. 熵值计算 (`entropy_calc.py`)

基于预测熵计算二进制数据的熵值。

**公式：**
```
H_{pred}(x) = -1/N * sum_{i=1}^{N} sum_{b ∈ {0,1}} p(x_i = b | x_{<i}) * log p(x_i = b | x_{<i})
```

**使用示例：**
```python
from feature_extraction import BinaryEntropyCalculator
import numpy as np

# 创建熵值计算器
calculator = BinaryEntropyCalculator(context_length=8)

# 二进制数据
binary_data = np.random.randint(0, 2, size=1000, dtype=np.uint8)

# 计算熵值
entropy = calculator.calculate_entropy(binary_data)
print(f"预测熵: {entropy}")

# 计算局部熵值图
binary_matrix = np.random.randint(0, 2, size=(100, 100), dtype=np.uint8)
entropy_map = calculator.calculate_entropy_map(binary_matrix, window_size=8, stride=4)
print(f"熵值图形状: {entropy_map.shape}")
```

### 5. 多模态构建器 (`multimodal_builder.py`)

整合所有模块，提供完整的多模态特征构建流程。

**使用示例：**
```python
from feature_extraction import MultimodalBehaviorBuilder
import numpy as np

# 创建构建器
builder = MultimodalBehaviorBuilder(
    image_height=224,
    image_width=224,
    lle_n_neighbors=12,
    lle_n_components=2,
    morphology_operation="opening",
)

# 二进制数据
binary_data = np.random.randint(0, 256, size=50000, dtype=np.uint8)

# 构建多模态特征
features = builder.build_multimodal_features(
    binary_data,
    apply_lle=True,
    apply_morphology=True,
    calculate_entropy=True,
)

# 访问特征
print(f"灰度图像形状: {features['gray_image'].shape}")
print(f"处理后的图像形状: {features['gray_image_processed'].shape}")
print(f"LLE嵌入: {features['lle_embedding']}")
print(f"熵值: {features['entropy']}")
print(f"熵值图形状: {features['entropy_map'].shape if features['entropy_map'] is not None else None}")

# 批量处理
binary_data_list = [
    np.random.randint(0, 256, size=50000, dtype=np.uint8)
    for _ in range(10)
]
features_list = builder.build_batch_features(binary_data_list)
print(f"处理了 {len(features_list)} 个样本")
```

## 完整流程示例

```python
import numpy as np
from feature_extraction import MultimodalBehaviorBuilder

# 1. 初始化构建器
builder = MultimodalBehaviorBuilder(
    auto_image_size=True,
    lle_n_components=2,
    morphology_operation="opening",
)

# 2. 准备二进制数据（实际应用中来自文件或网络）
# 这里使用随机数据作为示例
binary_data = np.random.randint(0, 256, size=100000, dtype=np.uint8)

# 3. 构建多模态特征
features = builder.build_multimodal_features(binary_data)

# 4. 使用特征
gray_image = features['gray_image_processed']  # 用于视觉编码器
entropy_value = features['entropy']  # 用于多模态融合
lle_embedding = features['lle_embedding']  # 用于降维表示

# 5. 保存或传递给模型
# 例如，将灰度图像保存为文件
from PIL import Image
img = Image.fromarray(gray_image, mode='L')
img.save('output_gray_image.png')
```

## 依赖要求

- numpy >= 1.24
- scipy >= 1.11
- scikit-learn >= 1.3
- Pillow >= 10.0

## 注意事项

1. **数据预处理**：`preprocess_binary_data` 方法目前只做基本处理，实际的解压缩和反编译需要根据具体数据格式实现。

2. **LLE降维**：对于样本数较少的数据（< n_neighbors + 1），LLE降维会自动跳过。

3. **内存使用**：大规模数据的批量处理可能占用较多内存，建议分批处理。

4. **参数调优**：
   - `lle_n_neighbors`：通常设置为10-20，取决于数据规模
   - `lle_n_components`：通常为2（可视化）或更高维度
   - `morphology_operation`：根据噪声类型选择（'opening'去噪，'closing'填充）

## 与模型模块的集成

本模块生成的灰度图像和熵值可以直接用于 `model/` 目录下的多模态模型：

```python
from feature_extraction import MultimodalBehaviorBuilder
from model import MultimodalViTSlim

# 构建特征
builder = MultimodalBehaviorBuilder()
features = builder.build_multimodal_features(binary_data)

# 使用多模态模型
model = MultimodalViTSlim(...)
gray_image = features['gray_image_processed']
entropy_value = features['entropy']

# 模型推理
output = model(images=gray_image, entropy_values=entropy_value, ...)
```

