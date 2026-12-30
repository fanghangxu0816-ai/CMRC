import logging
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F


class TestTimePromptAdapter(nn.Module):
    """
    测试时提示自适应模块
    动态适配不同维度的text_features
    """

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.text_dim = args.text_width
        self.prompt_num = args.prompt_num

        # 可学习的适配向量
        self.max_tokens = args.prompt_num * args.sample_num * 2
        self.adapt_vectors = nn.Parameter(torch.zeros(1, self.max_tokens, self.text_dim))

        # 动量更新参数
        self.momentum = 0.9
        self.temp = 0.1

        # 历史特征缓存
        self.feature_bank = deque(maxlen=100)

        # 适配权重生成器
        self.weight_generator = nn.Sequential(
            nn.Linear(self.text_dim * 2, self.text_dim),
            nn.ReLU(),
            nn.Linear(self.text_dim, self.max_tokens),
            nn.Softmax(dim=-1),
        )

        # Phase 3 新增
        self.use_multi_view = getattr(args, "use_multi_view_tta", False)
        self.use_mc_dropout = getattr(args, "use_mc_dropout", False)
        self.dropout_rate = getattr(args, "mc_dropout_rate", 0.1)
        self.n_mc_samples = getattr(args, "n_mc_samples", 5)

        if self.use_mc_dropout:
            self.mc_dropout = nn.Dropout(self.dropout_rate)

        self.uncertainty_history = deque(maxlen=50)

    def update_feature_bank(self, features):
        """更新特征缓存"""
        self.feature_bank.append(features.detach())

    def compute_adaptation_weights(self, image_features, text_features):
        """根据图像特征计算自适应权重"""
        # 计算图像特征的统计信息
        img_mean = image_features.mean(dim=0, keepdim=True)

        # 与文本特征拼接
        combined = torch.cat([img_mean.expand(text_features.shape[0], -1), text_features], dim=-1)

        # 生成权重
        weights = self.weight_generator(combined)
        return weights

    def apply_multi_view(self, text_features, image_features):
        """Multi-View TTA实现"""
        views = []

        # View 1: 原始
        views.append(self.forward_single(text_features, image_features, update=False))

        # View 2: 特征扰动
        noise = torch.randn_like(image_features) * 0.01
        views.append(self.forward_single(text_features, image_features + noise, update=False))

        # View 3: 特征缩放
        scaled = image_features * 0.95
        views.append(self.forward_single(text_features, scaled, update=False))

        # 平均聚合
        return torch.stack(views).mean(dim=0)

    def apply_mc_dropout(self, text_features, n_samples=None):
        """MC-Dropout实现"""
        if n_samples is None:
            n_samples = self.n_mc_samples

        if not self.use_mc_dropout:
            return text_features, torch.zeros(text_features.shape[0])

        predictions = []
        for _ in range(n_samples):
            dropped = self.mc_dropout(text_features)
            predictions.append(dropped)

        predictions = torch.stack(predictions)
        mean = predictions.mean(dim=0)
        uncertainty = predictions.std(dim=0).mean(dim=(1, 2))

        return mean, uncertainty

    def forward(self, text_features, image_features, update=True):
        """Phase 3增强版forward"""
        # Multi-View TTA
        if self.use_multi_view and not self.training:
            return self.apply_multi_view(text_features, image_features)

        # MC-Dropout
        if self.use_mc_dropout and not self.training:
            text_features, uncertainty = self.apply_mc_dropout(text_features)
            self.uncertainty_history.append(uncertainty.mean().item())

        return self.forward_single(text_features, image_features, update)

    def forward_single(self, text_features, image_features, update=True):
        """
        _single - 动态适配维度不匹配

        Args:
            text_features: [B, N, D]
            image_features: [B, D]
        Returns:
            adapted_features: [B, N, D]
        """
        B, N, D = text_features.shape

        # 计算自适应权重 [B, max_tokens]
        raw_w = self.compute_adaptation_weights(image_features, text_features.mean(dim=1))

        if raw_w.shape[1] < N:
            # max_tokens < N 时，padding到N
            padding_size = N - raw_w.shape[1]
            padding = torch.zeros(B, padding_size, device=raw_w.device, dtype=raw_w.dtype)
            raw_w = torch.cat([raw_w, padding], dim=1)

            if not hasattr(self, "_padding_warned"):
                logging.getLogger(__name__).debug(
                    f"[TTA Warning] max_tokens({self.max_tokens}) < N({N})，已自动padding"
                )
                self._padding_warned = True

        # 取前N个权重
        weights = raw_w[:, :N].unsqueeze(-1)  # [B, N, 1]

        # adapt_vectors也需要同样处理
        if self.adapt_vectors.shape[1] < N:
            padding_size = N - self.adapt_vectors.shape[1]
            padding = torch.zeros(
                1, padding_size, D, device=self.adapt_vectors.device, dtype=self.adapt_vectors.dtype
            )
            av = torch.cat([self.adapt_vectors, padding], dim=1)[:, :N, :]
        else:
            av = self.adapt_vectors[:, :N, :]  # [1, N, D]

        # 计算适配后的特征
        adapted_features = text_features + av * weights

        # 测试时更新
        if update and not self.training:
            self.update_adaptation(text_features, image_features, adapted_features)

        return adapted_features

    @torch.no_grad()
    def update_adaptation(self, original_features, image_features, adapted_features):
        """测试时更新适配向量（EMA）"""
        # 计算伪标签
        similarity = F.cosine_similarity(image_features.unsqueeze(1), adapted_features, dim=-1)

        pseudo_labels = similarity.argmax(dim=1)

        # 计算梯度
        N = adapted_features.shape[1]
        grad = torch.zeros(
            1, N, self.text_dim, device=self.adapt_vectors.device, dtype=self.adapt_vectors.dtype
        )

        for i in range(len(pseudo_labels)):
            idx = pseudo_labels[i]
            if idx < N:  # 安全检查
                grad[0, idx] += adapted_features[i, idx] - original_features[i, idx]

        # EMA更新（只更新前N个）
        if N <= self.adapt_vectors.shape[1]:
            self.adapt_vectors.data[:, :N, :] = (
                self.momentum * self.adapt_vectors.data[:, :N, :] + (1 - self.momentum) * grad
            )


class MemoryBankAdapter(nn.Module):
    """基于记忆库的测试时适配"""

    def __init__(self, args, bank_size=1000):
        super().__init__()
        self.args = args
        self.bank_size = bank_size
        self.embed_dim = args.embed_dim

        self.register_buffer("feature_bank", torch.zeros(bank_size, self.embed_dim))
        self.register_buffer("ptr", torch.zeros(1, dtype=torch.long))

        self.threshold = nn.Parameter(torch.ones(1) * 0.5)

        # Phase 3: 不确定性感知
        self.use_uncertainty = getattr(args, "use_uncertainty_selection", False)
        if self.use_uncertainty:
            self.register_buffer("uncertainty_scores", torch.ones(bank_size) * float("inf"))
            self.register_buffer("confidence_threshold", torch.tensor(0.5))

    @torch.no_grad()
    def update_bank(self, features):
        """更新记忆库"""
        batch_size = features.shape[0]
        ptr = int(self.ptr)

        if ptr + batch_size > self.bank_size:
            self.feature_bank[ptr:] = features[: self.bank_size - ptr]
            self.feature_bank[: ptr + batch_size - self.bank_size] = features[
                self.bank_size - ptr :
            ]
        else:
            self.feature_bank[ptr : ptr + batch_size] = features

        self.ptr[0] = (ptr + batch_size) % self.bank_size

    @torch.no_grad()
    def update_bank_with_uncertainty(self, features, uncertainties):
        """基于不确定性的选择性更新"""
        if self.use_uncertainty:
            confidence = 1.0 / (1.0 + uncertainties)
            high_confidence_mask = confidence > self.confidence_threshold

            if high_confidence_mask.any():
                selected_features = features[high_confidence_mask]
                selected_uncertainties = uncertainties[high_confidence_mask]

                n_selected = selected_features.shape[0]
                ptr = int(self.ptr)

                if ptr + n_selected <= self.bank_size:
                    self.feature_bank[ptr : ptr + n_selected] = selected_features
                    self.uncertainty_scores[ptr : ptr + n_selected] = selected_uncertainties
                    self.ptr[0] = (ptr + n_selected) % self.bank_size
            return

        self.update_bank(features)

    def compute_anomaly_score(self, features):
        """计算异常分数（不确定性加权）"""
        valid_size = int(self.ptr)
        if valid_size == 0:
            return torch.zeros(features.shape[0], device=features.device)

        distances = torch.cdist(features, self.feature_bank[:valid_size])

        if self.use_uncertainty and hasattr(self, "uncertainty_scores"):
            weights = 1.0 / (1.0 + self.uncertainty_scores[:valid_size])
            weights = weights / weights.sum()
            weighted_distances = distances * weights.unsqueeze(0)
            min_distances, _ = weighted_distances.min(dim=1)
        else:
            min_distances, _ = distances.min(dim=1)

        anomaly_scores = (min_distances - self.threshold).sigmoid()

        return anomaly_scores
