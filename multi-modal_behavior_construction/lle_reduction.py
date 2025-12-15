"""局部线性嵌入（Locally Linear Embedding, LLE）降维算法.

实现非线性降维，保持高维空间中的局部邻域线性关系。
"""

import numpy as np
from typing import Optional, Tuple
from scipy.sparse import csr_matrix, linalg as sparse_linalg
from sklearn.neighbors import NearestNeighbors


class LLEReducer:
    """局部线性嵌入降维器.
    
    将高维数据（如展平的灰度图像）降维到低维空间（如2维），
    同时保持局部邻域的线性关系。
    """

    def __init__(
        self,
        n_neighbors: int = 12,
        n_components: int = 2,
        reg: float = 1e-3,
        eigen_solver: str = "auto",
        random_state: Optional[int] = None,
    ):
        """
        Args:
            n_neighbors: 每个数据点的最近邻数量k
            n_components: 降维后的维度d（通常为2）
            reg: 正则化系数，用于数值稳定性
            eigen_solver: 特征值求解器（'auto', 'dense', 'arpack'）
            random_state: 随机种子
        """
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.reg = reg
        self.eigen_solver = eigen_solver
        self.random_state = random_state
        
        self.embedding_ = None
        self.reconstruction_weights_ = None
        self.n_samples_fit_ = None

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        拟合LLE模型并返回降维后的数据.
        
        Args:
            X: 输入数据，形状为 (n_samples, n_features)
               对于灰度图像，通常是展平后的像素向量
            
        Returns:
            Y: 降维后的数据，形状为 (n_samples, n_components)
        """
        X = np.asarray(X)
        n_samples, n_features = X.shape
        
        if n_samples < self.n_neighbors:
            raise ValueError(
                f"样本数 ({n_samples}) 必须 >= n_neighbors ({self.n_neighbors})"
            )
        
        # 步骤1: 找到每个数据点的k个最近邻
        # N_i = {x_{i1}, x_{i2}, ..., x_{ik}}
        nn = NearestNeighbors(
            n_neighbors=self.n_neighbors + 1,  # +1 因为包含自身
            algorithm="auto",
        )
        nn.fit(X)
        distances, indices = nn.kneighbors(X)
        
        # 移除自身（第一个最近邻是自己）
        indices = indices[:, 1:]  # (n_samples, k)
        distances = distances[:, 1:]
        
        # 步骤2: 计算局部线性重构权重W
        # min_W sum_i || x_i - sum_{j in N_i} w_{ij} x_j ||^2
        # s.t. sum_j w_{ij} = 1
        reconstruction_weights = np.zeros((n_samples, self.n_neighbors))
        
        for i in range(n_samples):
            # 获取第i个点的邻域
            neighbors = X[indices[i]]  # (k, n_features)
            neighbor_indices = indices[i]
            
            # 计算 x_i - x_j 的差值矩阵
            diff = neighbors - X[i]  # (k, n_features)
            
            # 计算局部协方差矩阵 C = (X_i - x_i)^T (X_i - x_i)
            C = diff @ diff.T  # (k, k)
            
            # 添加正则化项以提高数值稳定性
            C.flat[::self.n_neighbors + 1] += self.reg
            
            # 求解权重：C w = 1，其中 w 满足 sum(w) = 1
            # 使用拉格朗日乘数法
            try:
                w = np.linalg.solve(C, np.ones(self.n_neighbors))
            except np.linalg.LinAlgError:
                # 如果求解失败，使用伪逆
                w = np.linalg.pinv(C) @ np.ones(self.n_neighbors)
            
            # 归一化权重，使得 sum(w) = 1
            w = w / w.sum()
            reconstruction_weights[i] = w
        
        self.reconstruction_weights_ = reconstruction_weights
        
        # 步骤3: 在低维空间中保持相同的局部权重关系
        # min_Y sum_i || y_i - sum_{j in N_i} w_{ij} y_j ||^2
        # 等价于求解广义特征值问题
        
        # 构造权重矩阵W（稀疏矩阵）
        W = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j_idx, j in enumerate(indices[i]):
                W[i, j] = reconstruction_weights[i, j_idx]
        
        # 构造稀疏对称矩阵 M = (I - W)^T (I - W)
        I = np.eye(n_samples)
        M = (I - W).T @ (I - W)
        
        # 步骤4: 求解M的最小d+1个特征值对应的特征向量
        # 丢弃最小特征值0对应的全1向量，取第2到第d+1小的特征值对应的特征向量
        
        if self.eigen_solver == "auto":
            if n_samples > 200:
                eigen_solver = "arpack"
            else:
                eigen_solver = "dense"
        else:
            eigen_solver = self.eigen_solver
        
        if eigen_solver == "arpack":
            # 使用稀疏矩阵求解
            M_sparse = csr_matrix(M)
            eigenvalues, eigenvectors = sparse_linalg.eigsh(
                M_sparse,
                k=self.n_components + 1,
                which="SM",  # Smallest Magnitude
                return_eigenvectors=True,
            )
            # 排序（从小到大）
            idx = np.argsort(eigenvalues)
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx]
        else:
            # 使用密集矩阵求解
            eigenvalues, eigenvectors = np.linalg.eigh(M)
        
        # 丢弃最小特征值0对应的全1向量（第0个特征向量）
        # 取第1到第d个特征向量（对应第2到第d+1小的特征值）
        embedding = eigenvectors[:, 1 : self.n_components + 1].real
        
        # 确保嵌入向量是列向量形式
        if embedding.shape[1] != self.n_components:
            embedding = embedding[:, : self.n_components]
        
        self.embedding_ = embedding
        self.n_samples_fit_ = n_samples
        
        return embedding

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        对新数据应用已学习的LLE变换.
        
        注意：LLE通常不支持out-of-sample扩展，此方法会重新拟合。
        对于新数据，建议使用其他方法（如使用训练好的映射函数）。
        
        Args:
            X: 新数据，形状为 (n_samples, n_features)
            
        Returns:
            Y: 降维后的数据
        """
        # LLE不支持直接变换新数据，需要重新拟合
        # 这里实现一个简单的近似：使用最近邻插值
        if self.embedding_ is None:
            raise ValueError("模型尚未拟合，请先调用fit_transform")
        
        # 对于新数据，重新拟合（实际应用中可能需要更复杂的处理）
        return self.fit_transform(X)

    def fit(self, X: np.ndarray) -> "LLEReducer":
        """拟合模型（不返回结果）."""
        self.fit_transform(X)
        return self

