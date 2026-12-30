import logging
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AnomalyPrototypeMemory(nn.Module):
    ACTIVATION_THRESHOLD = 1e-5

    def __init__(
        self,
        dim=768,
        num_prototypes=5,
        momentum=0.95,
        temperature=0.1,
        diversity_weight=0.1,
        use_sparse=False,
        lambda_sparse=0.3,
        tau_simplex=2.5,
        max_iter=30,
        domain_prototypes=3,
        enable_cross_domain=True,
    ):
        super().__init__()
        self.dim = dim
        self.num_prototypes = num_prototypes
        self.domain_prototypes = domain_prototypes
        self.momentum = momentum
        self.temperature = temperature
        self.lambda_sparse = min(lambda_sparse, 0.05)
        self.tau_simplex = max(tau_simplex, 0.5)
        self.diversity_weight = max(diversity_weight, 0.3)
        self.max_iter = max_iter
        self.enable_cross_domain = enable_cross_domain

        self.last_active_counts = []
        self.current_epoch = 0
        self.current_topk = min(num_prototypes, 4)

        # DPRM score calibration for Stage II
        # delta_dprm: source-normal energy center, updated by EMA during training
        # tau_dprm: learnable temperature optimized in Stage II
        self.register_buffer("delta_dprm", torch.zeros(1))
        self.delta_decay = 0.99
        self.tau_dprm = nn.Parameter(torch.tensor(1.0))

        # 原型投影器
        self.projector = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.BatchNorm1d(dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 2, dim // 4),
            nn.BatchNorm1d(dim // 4),
        )

        if enable_cross_domain:
            # 全局原型库
            self.global_prototypes = nn.Parameter(torch.randn(num_prototypes, dim // 4))
            nn.init.orthogonal_(self.global_prototypes)

            # 域残差原型库
            self.domain_banks = nn.ParameterDict()
            self.domain_initialized = {}

            # 统计信息
            self.register_buffer("global_usage", torch.zeros(num_prototypes))
            self.domain_stats = defaultdict(list)

            logging.info(f"跨域原型记忆初始化: 全局={num_prototypes}, 域残差={domain_prototypes}")
        else:
            # 原有的单一原型字典
            self.prototypes = nn.ParameterDict()
            self.prototype_initialized = {}

        # 稀疏编码相关
        self.use_sparse = use_sparse
        self.sparse_coefficients_cache = {}
        self.last_active_prototypes = 0
        self.reconstruction_errors = []

        # 运行统计
        self.register_buffer("prototype_counts", torch.zeros(1))
        self.register_buffer("running_mean", torch.zeros(dim // 4))
        self.register_buffer("running_var", torch.ones(dim // 4))

        if self.diversity_weight == 0:
            self.diversity_weight = 0.1

        # 添加死核检查计数器
        self._check_counter = 0
        self._last_reset_epoch = 0

    def _get_combined_prototypes(self, domain_name: str):
        """获取组合原型库：全局 + 域残差"""
        if not self.enable_cross_domain:
            if domain_name not in self.prototypes:
                return None
            return self.prototypes[domain_name]

        # 全局原型
        global_protos = F.normalize(self.global_prototypes, p=2, dim=1)

        # 域残差原型
        if domain_name not in self.domain_banks:
            return global_protos

        domain_protos = F.normalize(self.domain_banks[domain_name], p=2, dim=1)

        # 组合
        combined = torch.cat([global_protos, domain_protos], dim=0)
        return combined

    def _init_domain_bank(self, domain_name: str, initial_feat: torch.Tensor):
        """初始化域残差原型库"""
        if not self.enable_cross_domain:
            return self._init_prototypes(domain_name, initial_feat)

        proto_dim = initial_feat.shape[1]
        device = initial_feat.device

        # 创建域残差原型
        prototypes = torch.zeros(self.domain_prototypes, proto_dim, device=device)
        prototypes[0] = initial_feat.squeeze()

        # 正交化
        for i in range(1, self.domain_prototypes):
            random_vec = torch.randn_like(initial_feat.squeeze())

            # 对全局原型正交化
            for global_proto in self.global_prototypes:
                proj = torch.dot(random_vec, global_proto) / (
                    torch.dot(global_proto, global_proto) + 1e-8
                )
                random_vec = random_vec - proj * global_proto

            # 对已有域原型正交化
            for j in range(i):
                proj = torch.dot(random_vec, prototypes[j]) / (
                    torch.dot(prototypes[j], prototypes[j]) + 1e-8
                )
                random_vec = random_vec - proj * prototypes[j]

            if torch.norm(random_vec) > 1e-6:
                prototypes[i] = random_vec / torch.norm(random_vec)
            else:
                prototypes[i] = torch.randn_like(initial_feat.squeeze())

        prototypes = F.normalize(prototypes, p=2, dim=1)
        self.domain_banks[domain_name] = nn.Parameter(prototypes)
        self.domain_initialized[domain_name] = True

        logging.info(f"域 '{domain_name}' 残差原型库已初始化")

    def constrained_sparse_encode(
        self, features, prototypes, lambda_sparse=0.3, tau=2.5, max_iter=30
    ):

        B, D = features.shape
        K = prototypes.shape[0]
        device = features.device
        # 检测是否经过频域增强（通过特征统计判断）
        feature_std = features.std(dim=-1).mean()
        feature_kurtosis = ((features - features.mean(dim=-1, keepdim=True)) ** 4).mean() / (
            feature_std**4 + 1e-8
        )
        # 频域增强后的特征通常有更高的峰度
        is_freq_enhanced = feature_kurtosis > 3.5

        if is_freq_enhanced:
            # 频域增强特征使用更宽松的约束
            lambda_adaptive = min(lambda_sparse, 0.1)
            tau_adaptive = max(tau, 0.5)  # 允许更多原型激活
            max_iter_reduced = min(max_iter, 20)  # 迭代次数

            if hasattr(self, "_freq_enhanced_count"):
                self._freq_enhanced_count += 1
            else:
                self._freq_enhanced_count = 1

            if self._freq_enhanced_count % 100 == 1:
                logging.getLogger(__name__).debug(
                    f"[原型记忆] 检测到频域增强特征，使用宽松约束: λ={lambda_adaptive}, τ={tau_adaptive}"
                )
        else:
            # 原始特征使用标准约束
            lambda_adaptive = min(lambda_sparse, 0.03)
            tau_adaptive = max(tau, 1.0)
            max_iter_reduced = min(max_iter, 15)
        lambda_adaptive = min(lambda_sparse, 0.03)  # 低稀疏性
        tau_adaptive = max(tau, 1.0)  # 放宽约束

        # L2归一化
        features_norm = F.normalize(features, p=2, dim=1)
        prototypes_norm = F.normalize(prototypes, p=2, dim=1)

        with torch.no_grad():
            # 使用非负最小二乘的闭式解作为初始化
            AtA = prototypes_norm @ prototypes_norm.T + 1e-6 * torch.eye(K, device=device)
            Atb = features_norm @ prototypes_norm.T

            try:
                coefficients = torch.linalg.solve(AtA, Atb.T).T
                coefficients = torch.clamp(coefficients, min=0)
            except RuntimeError:
                # 如果求解失败，使用简单的相似度
                coefficients = torch.clamp(Atb, min=0)

            coefficients = self._simplex_projection(coefficients, tau_adaptive)

        # 减少迭代次数，避免过度优化
        max_iter_reduced = min(max_iter, 15)

        # 简化的迭代过程
        for iteration in range(max_iter_reduced):
            coefficients_old = coefficients.clone()

            with torch.no_grad():
                # 梯度计算
                residual = features_norm - coefficients @ prototypes_norm
                grad = -residual @ prototypes_norm.T

                # 简单的梯度下降
                step_size = 0.01  # 固定步长
                coefficients_new = coefficients - step_size * grad
                coefficients_new = torch.clamp(coefficients_new, min=0)

                # 轻度稀疏化
                threshold = lambda_adaptive * step_size
                coefficients_new = torch.sign(coefficients_new) * torch.clamp(
                    torch.abs(coefficients_new) - threshold, min=0
                )

                # 单纯形投影
                coefficients = self._simplex_projection(coefficients_new, tau_adaptive)

                # 早停检查
                if iteration > 3:
                    change = torch.norm(coefficients - coefficients_old)
                    if change < 1e-4:
                        break

        # 宽松的Top-K应用
        coefficients = self._apply_topk_sparsity(coefficients, tau_adaptive)

        # 统计激活数量
        active_counts = (torch.abs(coefficients) > self.ACTIVATION_THRESHOLD).float().sum(dim=1)
        self.last_active_counts.extend(active_counts.cpu().tolist())
        self.last_active_prototypes = active_counts.mean().item()

        return coefficients

    def _simplex_projection(self, x, tau):

        x = torch.clamp(x, min=0)

        row_sums = x.sum(dim=1, keepdim=True)
        mask = row_sums <= tau

        # 对于已经满足约束的行，直接返回
        if mask.all():
            return x

        # 对于违反约束的行，进行投影
        needs_projection = ~mask.squeeze(1)
        if needs_projection.any():
            x_to_project = x[needs_projection]
            x_sorted, _ = torch.sort(x_to_project, dim=1, descending=True)
            cumsum = torch.cumsum(x_sorted, dim=1)

            k_vals = torch.arange(1, x.shape[1] + 1, device=x.device).float()
            thresholds = (cumsum - tau) / k_vals.unsqueeze(0)

            valid_mask = x_sorted > thresholds
            k_star = valid_mask.sum(dim=1, keepdim=True).float()

            # 处理k_star=0的边界情况
            k_star = torch.clamp(k_star, min=1)
            final_threshold = (cumsum.gather(1, k_star.long() - 1) - tau) / k_star
            x_projected = torch.clamp(x_to_project - final_threshold, min=0)

            # 更新需要投影的行
            x[needs_projection] = x_projected

        return x

    def _apply_topk_sparsity(self, coefficients, tau=None):

        B, K = coefficients.shape

        # 检查激活分布
        activation_mean = (coefficients > self.ACTIVATION_THRESHOLD).float().mean()

        if activation_mean < 0.1:
            # 激活太少，减少Top-K约束
            topk = min(K, max(3, K // 3))
        elif activation_mean > 0.5:
            # 激活太多，增加Top-K约束
            topk = min(K, max(2, K // 5))
        else:
            # 正常情况
            topk = min(K, max(2, K // 4))

        self.current_topk = topk

        if topk < K:
            _, topk_indices = torch.topk(coefficients, topk, dim=1)
            mask = torch.zeros_like(coefficients)
            mask.scatter_(1, topk_indices, 1.0)

            # 软Top-K而非硬截断
            soft_factor = 0.1  # 非Top-K系数保留10%
            coefficients = coefficients * (mask + soft_factor * (1 - mask))

            # 重新归一化
            coefficients = self._simplex_projection(coefficients, tau if tau else self.tau_simplex)

        return coefficients

    def compute_sparse_loss(self, features, class_names, lambda_sparse=0.3):

        B = features.shape[0]

        # 投影特征
        projected = self.projector(features)
        projected = F.normalize(projected, p=2, dim=1)

        total_recon_loss = 0
        total_sparse_loss = 0
        all_coefficients = []
        all_active_counts = []

        for i, class_name in enumerate(class_names):
            feat = projected[i : i + 1]

            # 获取组合原型库
            prototypes = self._get_combined_prototypes(class_name)
            if prototypes is None:
                if self.enable_cross_domain:
                    self._init_domain_bank(class_name, feat.detach())
                else:
                    self._init_prototypes(class_name, feat.detach())
                prototypes = self._get_combined_prototypes(class_name)

            # 稀疏编码
            coeffs = self.constrained_sparse_encode(
                feat, prototypes, lambda_sparse, self.tau_simplex, self.max_iter
            )

            # 保存系数
            all_coefficients.append(coeffs)

            # 重构损失
            prototypes_norm = F.normalize(prototypes, p=2, dim=1)
            reconstructed = coeffs @ prototypes_norm
            recon_loss = F.mse_loss(reconstructed, feat)
            total_recon_loss += recon_loss

            # L1稀疏损失
            sparse_loss = torch.abs(coeffs).sum()
            total_sparse_loss += sparse_loss

            # 统计激活数
            active_count = (torch.abs(coeffs) > self.ACTIVATION_THRESHOLD).float().sum()
            all_active_counts.append(active_count)

            # 更新重构误差统计
            if len(self.reconstruction_errors) >= 50:
                self.reconstruction_errors.pop(0)
            self.reconstruction_errors.append(recon_loss.item())

        # 平均损失
        avg_recon_loss = total_recon_loss / B
        avg_sparse_loss = total_sparse_loss / B * lambda_sparse

        sparse_info = {
            "coefficients": all_coefficients,
            "avg_active_prototypes": torch.stack(all_active_counts).mean().item(),
            "recon_loss": avg_recon_loss.item(),
            "sparse_loss": avg_sparse_loss.item(),
            "current_topk": self.current_topk,
        }

        return avg_recon_loss + avg_sparse_loss, sparse_info

    def forward(
        self,
        features,
        class_names,
        is_training=True,
        use_sparse=None,
        lambda_sparse=None,
        labels=None,
    ):
        B = features.shape[0]
        device = features.device

        if use_sparse is None:
            use_sparse = self.use_sparse
        if lambda_sparse is None:
            lambda_sparse = self.lambda_sparse

        anomaly_scores = torch.zeros(B, device=device)

        # 特征投影
        with torch.set_grad_enabled(is_training):
            projected = self.projector(features)
            projected = F.normalize(projected, p=2, dim=1)

        all_aux_losses = {}

        # 处理类别名称
        if class_names is None:
            class_names = ["unknown"] * B
        elif isinstance(class_names, str):
            class_names = [class_names] * B
        elif len(class_names) != B:
            if len(class_names) == 1:
                class_names = class_names * B
            else:
                class_names = (class_names * ((B // len(class_names)) + 1))[:B]

        if use_sparse:
            # 稀疏模式
            sparse_loss, sparse_info = self.compute_sparse_loss(
                features, class_names, lambda_sparse
            )

            self.last_active_prototypes = sparse_info.get("avg_active_prototypes", 0)
            if is_training:
                all_aux_losses["sparse_recon"] = sparse_loss
                all_aux_losses["sparse_l1"] = sparse_info["sparse_loss"]
                all_aux_losses["avg_active_prototypes"] = sparse_info["avg_active_prototypes"]
                all_aux_losses["current_topk"] = sparse_info["current_topk"]

            # 计算异常分数
            coefficients_list = sparse_info["coefficients"]

            for i in range(B):
                class_name = class_names[i]
                prototypes = self._get_combined_prototypes(class_name)

                if prototypes is None:
                    anomaly_scores[i] = 0.5
                    continue

                prototypes_norm = F.normalize(prototypes, p=2, dim=1)
                coeffs = coefficients_list[i]

                # 确保维度匹配
                if coeffs.shape[1] != prototypes.shape[0]:
                    min_dim = min(coeffs.shape[1], prototypes.shape[0])
                    coeffs = coeffs[:, :min_dim]
                    prototypes_norm = prototypes_norm[:min_dim]

                reconstructed = coeffs @ prototypes_norm

                # 重构误差
                recon_error = F.mse_loss(
                    reconstructed, projected[i : i + 1], reduction="none"
                ).mean(dim=1)

                # 稀疏度惩罚
                sparsity = (
                    torch.abs(coeffs) > self.ACTIVATION_THRESHOLD
                ).float().sum() / coeffs.shape[1]

                # 组合分数
                # DPRM anomaly energy
                energy = recon_error * 0.7 + sparsity * 0.3

                # Update source-normal energy center during training
                if is_training and labels is not None and labels[i].item() == 0:
                    with torch.no_grad():
                        self.delta_dprm.mul_(self.delta_decay).add_(
                            (1.0 - self.delta_decay) * energy.detach().mean()
                        )

                tau = F.softplus(self.tau_dprm) + 1e-6
                score_scaled = torch.clamp(
                    (energy - self.delta_dprm.to(energy.device)) / tau, min=-10, max=10
                )
                anomaly_scores[i] = torch.sigmoid(score_scaled)

            # 更新原型
            if is_training:
                self.update_prototypes(features, class_names, coefficients_list)

        else:
            # 非稀疏模式
            all_scores = []
            for i, class_name in enumerate(class_names):
                feat = projected[i : i + 1]

                prototypes = self._get_combined_prototypes(class_name)
                if prototypes is None:
                    if self.enable_cross_domain:
                        self._init_domain_bank(class_name, feat.detach())
                    else:
                        self._init_prototypes(class_name, feat.detach())
                    prototypes = self._get_combined_prototypes(class_name)

                prototypes_norm = F.normalize(prototypes, p=2, dim=1)
                similarities = torch.matmul(feat, prototypes_norm.T) / self.temperature

                max_sim = similarities.max()
                energy = -torch.log(torch.exp(similarities - max_sim).sum() + 1e-8) - max_sim

                # Update source-normal energy center during training
                if is_training and labels is not None and labels[i].item() == 0:
                    with torch.no_grad():
                        self.delta_dprm.mul_(self.delta_decay).add_(
                            (1.0 - self.delta_decay) * energy.detach().mean()
                        )

                tau = F.softplus(self.tau_dprm) + 1e-6
                anomaly_score = torch.sigmoid(
                    torch.clamp((energy - self.delta_dprm.to(energy.device)) / tau, min=-10, max=10)
                )

                if anomaly_score.dim() == 0:
                    anomaly_score = anomaly_score.view(1)

                all_scores.append(anomaly_score)

            if all_scores:
                anomaly_scores = torch.cat(all_scores, dim=0)

        # 计算多样性损失
        if is_training and self.diversity_weight > 0:
            diversity_loss = self.compute_diversity_loss()
            all_aux_losses["diversity"] = diversity_loss

        # 死核检查
        if is_training:
            self._check_counter += 1
            if self._check_counter % 100 == 0:
                self.check_dead_prototypes()

        # 确保输出格式一致
        if anomaly_scores.dim() == 2 and anomaly_scores.size(1) == 1:
            anomaly_scores = anomaly_scores.squeeze(1)
        elif anomaly_scores.numel() == 0:
            anomaly_scores = torch.zeros(B, device=device)

        return anomaly_scores, all_aux_losses

    def compute_diversity_loss(self):
        """
        使用正交损失替代原有的多样性损失
        基于论文公式(23): L_div = 1/|S| * Σ[max(s_ij - m_div, 0)]^2
        """
        if not self.enable_cross_domain:
            return self._compute_legacy_diversity_loss()

        total_ort_loss = 0
        valid_banks = 0

        # 正交损失的边界阈值 (对应论文中的 m_div)
        m_div = 0.1  # 可以调整此值,建议范围 0.05-0.2

        # 全局原型的正交损失
        if self.global_prototypes.shape[0] > 1:
            global_norm = F.normalize(self.global_prototypes, p=2, dim=1)
            # 计算相似度矩阵 s_ij = p_i^T p_j
            similarity_matrix = torch.matmul(global_norm, global_norm.T)

            # 只计算不同原型对的损失 (i ≠ j)
            mask = 1 - torch.eye(
                self.global_prototypes.shape[0], device=self.global_prototypes.device
            )

            # L_div = 1/|S| * Σ[max(s_ij - m_div, 0)]^2
            off_diagonal = similarity_matrix * mask
            ort_loss = torch.clamp(off_diagonal - m_div, min=0).pow(2).mean()

            total_ort_loss += ort_loss
            valid_banks += 1

        # 域原型的正交损失
        for domain_name, domain_protos in self.domain_banks.items():
            if domain_protos.shape[0] > 1:
                domain_norm = F.normalize(domain_protos, p=2, dim=1)
                similarity_matrix = torch.matmul(domain_norm, domain_norm.T)
                mask = 1 - torch.eye(domain_protos.shape[0], device=domain_protos.device)

                off_diagonal = similarity_matrix * mask
                ort_loss = torch.clamp(off_diagonal - m_div, min=0).pow(2).mean()

                total_ort_loss += ort_loss
                valid_banks += 1

        if valid_banks > 0:
            return total_ort_loss / valid_banks * self.diversity_weight
        else:
            return torch.tensor(0.01, device=self.global_prototypes.device) * self.diversity_weight

    def _compute_legacy_diversity_loss(self):
        """向后兼容的多样性损失计算"""
        if not hasattr(self, "prototypes") or not self.prototypes:
            # 如果没有原型，返回一个小的常数损失
            return torch.tensor(0.01, requires_grad=True)

        diversity_loss = 0
        num_valid_classes = 0
        margin = 0.2

        for class_name, protos in self.prototypes.items():
            if protos.shape[0] > 1:
                protos_norm = F.normalize(protos, p=2, dim=1)
                similarity_matrix = torch.matmul(protos_norm, protos_norm.T)
                mask = 1 - torch.eye(protos.shape[0], device=protos.device)
                off_diagonal = similarity_matrix * mask

                if off_diagonal.abs().max() > 1e-8:
                    class_diversity_loss = torch.clamp(off_diagonal - margin, min=0).pow(2).mean()
                    diversity_loss += class_diversity_loss
                    num_valid_classes += 1

        if num_valid_classes > 0:
            return diversity_loss / num_valid_classes * self.diversity_weight
        else:
            return (
                torch.tensor(0.01, device=list(self.prototypes.values())[0].device)
                * self.diversity_weight
            )

    def update_prototypes(self, features, class_names, coefficients_list):
        """更激进的原型更新"""
        if not self.enable_cross_domain:
            return

        adaptive_momentum = 0.7  # 从0.85降低到0.7
        projected = F.normalize(self.projector(features), p=2, dim=1)

        for i, class_name in enumerate(class_names):
            feat = projected[i : i + 1]
            coeffs = coefficients_list[i]

            if class_name not in self.domain_banks:
                self._init_domain_bank(class_name, feat.detach())

            with torch.no_grad():
                # 更宽松的激活检查
                active_indices = torch.where(coeffs > self.ACTIVATION_THRESHOLD * 0.1)[
                    1
                ]  # 降低10倍

                if len(active_indices) > 0:
                    for idx in active_indices:
                        idx = idx.item()
                        coeffs[0, idx].item()

                        if idx < self.num_prototypes:
                            # 更新全局原型
                            old_proto = self.global_prototypes[idx]
                            new_proto = (
                                adaptive_momentum * old_proto
                                + (1 - adaptive_momentum) * feat.squeeze()
                            )
                            self.global_prototypes.data[idx] = F.normalize(new_proto, p=2, dim=0)
                            self.global_usage[idx] += 1
                        elif idx - self.num_prototypes < self.domain_prototypes:
                            # 更新域原型
                            domain_idx = idx - self.num_prototypes
                            if class_name in self.domain_banks:
                                old_proto = self.domain_banks[class_name][domain_idx]
                                new_proto = (
                                    adaptive_momentum * old_proto
                                    + (1 - adaptive_momentum) * feat.squeeze()
                                )
                                self.domain_banks[class_name].data[domain_idx] = F.normalize(
                                    new_proto, p=2, dim=0
                                )
                else:
                    prototypes = self._get_combined_prototypes(class_name)
                    if prototypes is not None:
                        similarities = torch.matmul(feat, F.normalize(prototypes, p=2, dim=1).T)
                        _, best_idx = similarities.max(dim=1)
                        best_idx = best_idx.item()

                        if best_idx < self.num_prototypes:
                            old_proto = self.global_prototypes[best_idx]
                            new_proto = 0.9 * old_proto + 0.1 * feat.squeeze()
                            self.global_prototypes.data[best_idx] = F.normalize(
                                new_proto, p=2, dim=0
                            )

    def check_dead_prototypes(self):
        """死核检查与重新初始化"""
        if not self.enable_cross_domain:
            return

        usage_threshold = max(1, self.global_usage.mean().item() * 0.01)
        dead_global = self.global_usage < usage_threshold

        if dead_global.any():
            num_dead = dead_global.sum().item()
            logging.info(f"发现 {num_dead} 个死全局原型，正在重新初始化...")

            with torch.no_grad():
                for idx in torch.where(dead_global)[0]:
                    new_proto = torch.randn_like(self.global_prototypes[idx])

                    # 对其他全局原型正交化
                    for j in range(self.num_prototypes):
                        if j != idx:
                            proj = torch.dot(new_proto, self.global_prototypes[j]) / (
                                torch.dot(self.global_prototypes[j], self.global_prototypes[j])
                                + 1e-8
                            )
                            new_proto = new_proto - proj * self.global_prototypes[j]

                    self.global_prototypes.data[idx] = F.normalize(new_proto, p=2, dim=0)
                    self.global_usage[idx] = 1

        # 周期性衰减使用统计
        if self.current_epoch - self._last_reset_epoch >= 10:
            self.global_usage *= 0.9
            self._last_reset_epoch = self.current_epoch

    def _init_prototypes(self, class_name, initial_feat):
        """向后兼容的原型初始化"""
        if self.enable_cross_domain:
            return

        proto_dim = initial_feat.shape[1]
        prototypes = torch.zeros(self.num_prototypes, proto_dim, device=initial_feat.device)

        prototypes[0] = initial_feat.squeeze()

        for i in range(1, self.num_prototypes):
            random_vec = torch.randn_like(initial_feat.squeeze())

            for j in range(i):
                proj = torch.dot(random_vec, prototypes[j]) / (
                    torch.dot(prototypes[j], prototypes[j]) + 1e-8
                )
                random_vec = random_vec - proj * prototypes[j]

            if torch.norm(random_vec) > 1e-6:
                prototypes[i] = random_vec / torch.norm(random_vec)
            else:
                prototypes[i] = torch.randn_like(initial_feat.squeeze())

        prototypes = F.normalize(prototypes, p=2, dim=1)
        self.prototypes[class_name] = nn.Parameter(prototypes)
        self.prototype_initialized[class_name] = True

    def get_prototype_stats(self):
        """获取详细的原型统计信息"""
        stats = {}

        if self.enable_cross_domain:
            # 跨域模式统计
            global_norm = F.normalize(self.global_prototypes, p=2, dim=1)
            global_sim_matrix = torch.matmul(global_norm, global_norm.T)
            global_mask = 1 - torch.eye(
                self.global_prototypes.shape[0], device=self.global_prototypes.device
            )
            global_avg_sim = (global_sim_matrix * global_mask).sum() / global_mask.sum()

            stats["global_prototypes"] = {
                "num_prototypes": self.global_prototypes.shape[0],
                "avg_inter_similarity": global_avg_sim.item(),
                "usage_stats": self.global_usage.cpu().numpy().tolist(),
                "prototype_norms": torch.norm(self.global_prototypes, dim=1).mean().item(),
            }

            stats["domain_prototypes"] = {}
            for domain_name, domain_protos in self.domain_banks.items():
                domain_norm = F.normalize(domain_protos, p=2, dim=1)
                domain_sim_matrix = torch.matmul(domain_norm, domain_norm.T)
                domain_mask = 1 - torch.eye(domain_protos.shape[0], device=domain_protos.device)
                domain_avg_sim = (domain_sim_matrix * domain_mask).sum() / domain_mask.sum()

                stats["domain_prototypes"][domain_name] = {
                    "num_prototypes": domain_protos.shape[0],
                    "avg_inter_similarity": domain_avg_sim.item(),
                    "prototype_norms": torch.norm(domain_protos, dim=1).mean().item(),
                }
        else:
            # 向后兼容模式统计
            for class_name, protos in self.prototypes.items():
                protos_norm = F.normalize(protos, p=2, dim=1)
                similarity_matrix = torch.matmul(protos_norm, protos_norm.T)
                mask = 1 - torch.eye(protos.shape[0], device=protos.device)
                avg_similarity = (similarity_matrix * mask).sum() / mask.sum()

                stats[class_name] = {
                    "num_prototypes": protos.shape[0],
                    "avg_inter_similarity": avg_similarity.item(),
                    "prototype_norms": torch.norm(protos, dim=1).mean().item(),
                }

        # 稀疏编码统计
        if self.last_active_counts:
            stats["sparsity"] = {
                "avg_active_prototypes": np.mean(self.last_active_counts[-100:]),
                "current_topk": self.current_topk,
                "activation_threshold": self.ACTIVATION_THRESHOLD,
                "total_samples_processed": len(self.last_active_counts),
            }

        # 重构误差统计
        if self.reconstruction_errors:
            stats["reconstruction"] = {
                "avg_error": np.mean(self.reconstruction_errors),
                "std_error": np.std(self.reconstruction_errors),
                "recent_trend": np.mean(self.reconstruction_errors[-10:])
                if len(self.reconstruction_errors) >= 10
                else np.mean(self.reconstruction_errors),
            }

        return stats

    def set_epoch(self, epoch):
        """设置当前epoch"""
        self.current_epoch = epoch

        if self.last_active_counts:
            recent_activations = (
                np.mean(self.last_active_counts[-50:])
                if len(self.last_active_counts) >= 50
                else np.mean(self.last_active_counts)
            )
            logging.info(
                f"Epoch {epoch}: 平均激活原型数 = {recent_activations:.2f}, 当前Top-K = {self.current_topk}"
            )

    def save_cross_domain_state(self):
        """保存跨域状态"""
        state = {
            "enable_cross_domain": self.enable_cross_domain,
            "current_epoch": self.current_epoch,
            "current_topk": self.current_topk,
            "lambda_sparse": self.lambda_sparse,
            "tau_simplex": self.tau_simplex,
            "diversity_weight": self.diversity_weight,
        }

        if self.enable_cross_domain:
            domain_banks_data = {}
            for name, param in self.domain_banks.items():
                domain_banks_data[name] = param.data

            state.update(
                {
                    "global_prototypes": self.global_prototypes.data,
                    "global_usage": self.global_usage,
                    "domain_banks": domain_banks_data,
                    "domain_initialized": self.domain_initialized,
                }
            )

        if self.last_active_counts:
            state["last_active_counts"] = self.last_active_counts[-100:]

        if self.reconstruction_errors:
            state["reconstruction_errors"] = self.reconstruction_errors[-50:]

        return state

    def load_cross_domain_state(self, state):
        """加载跨域状态"""
        self.enable_cross_domain = state.get("enable_cross_domain", True)
        self.current_epoch = state.get("current_epoch", 0)
        self.current_topk = state.get("current_topk", 3)
        self.lambda_sparse = state.get("lambda_sparse", 0.3)
        self.tau_simplex = state.get("tau_simplex", 2.5)
        self.diversity_weight = state.get("diversity_weight", 0.1)

        if self.enable_cross_domain and "global_prototypes" in state:
            self.global_prototypes.data = state["global_prototypes"]
            self.global_usage = state["global_usage"]

            for name, bank_data in state["domain_banks"].items():
                self.domain_banks[name] = nn.Parameter(bank_data)

            self.domain_initialized = state["domain_initialized"]

        if "last_active_counts" in state:
            self.last_active_counts = state["last_active_counts"]

        if "reconstruction_errors" in state:
            self.reconstruction_errors = state["reconstruction_errors"]

        logging.info(f"跨域状态已恢复: epoch={self.current_epoch}, topk={self.current_topk}")
        return True
