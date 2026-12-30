import logging
from collections import defaultdict, deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassAdaptivePrompting(nn.Module):
    """
    CAP - 支持未见类的语义检索
    - 训练类：直接查表（保持训练稳定）
    - 未见类：基于CLIP文本特征的语义检索top-k加权
    """

    def __init__(self, num_classes=30, prompt_length=5, text_width=512):
        super().__init__()

        self.class_delta = nn.Embedding(num_classes, prompt_length * text_width)
        nn.init.normal_(self.class_delta.weight, mean=0.0, std=0.001)

        self.hard_class_enhancer = nn.Sequential(
            nn.Linear(text_width, text_width // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(text_width // 2, text_width),
            nn.LayerNorm(text_width),
        )

        self.difficulty_modulator = nn.Sequential(
            nn.Linear(1, text_width // 4),
            nn.ReLU(),
            nn.Linear(text_width // 4, text_width),
            nn.Sigmoid(),
        )

        # 训练类映射（保持原有27个类）
        self.class_to_idx = {
            "bottle": 0,
            "cable": 1,
            "capsule": 2,
            "carpet": 3,
            "grid": 4,
            "hazelnut": 5,
            "leather": 6,
            "metal_nut": 7,
            "pill": 8,
            "screw": 9,
            "tile": 10,
            "toothbrush": 11,
            "transistor": 12,
            "wood": 13,
            "zipper": 14,
            "candle": 15,
            "cashew": 16,
            "chewinggum": 17,
            "fryum": 18,
            "macaroni1": 19,
            "macaroni2": 20,
            "pcb1": 21,
            "pcb2": 22,
            "pcb3": 23,
            "pcb4": 24,
            "pipe_fryum": 25,
            "capsules": 26,
        }

        # 类名别名映射
        self.class_alias = {
            "macaroni1": "macaroni",
            "macaroni2": "macaroni",
            "pcb1": "printed circuit board",
            "pcb2": "printed circuit board",
            "pcb3": "printed circuit board",
            "pcb4": "printed circuit board",
            "pipe_fryum": "pipe fryum",
            "chewinggum": "chewing gum",
            "metal_nut": "metal nut",
        }

        # 损失跟踪器
        self.loss_history = defaultdict(lambda: deque(maxlen=100))
        self.global_losses = deque(maxlen=500)
        self.difficulty_scores = {}
        self.update_counter = 0

        self.prompt_length = prompt_length
        self.text_width = text_width

        self.clip_model = None
        self.tokenize_fn = None
        self.prompt_template = "X {}"

        self.base_class_names = None
        # 预先注册buffer为None，避免后续重复注册错误
        self.register_buffer("base_text_feats", None)

        self.top_k = 5
        self.tau = 10.0

        self._text_cache_built = False

    def bind_clip(self, clip_model, tokenize_fn, class_alias=None, prompt_template=None):
        """
        绑定CLIP模型用于语义检索

        Args:
            clip_model: CLIP模型（冻结，只用于文本编码）
            tokenize_fn: tokenize函数（来自model_CLIP.tokenize）
            class_alias: 类名别名字典（可选）
            prompt_template: prompt模板（可选，默认"X {}"）
        """
        self.clip_model = clip_model
        self.tokenize_fn = tokenize_fn

        if class_alias is not None:
            self.class_alias.update(class_alias)

        if prompt_template is not None:
            self.prompt_template = prompt_template

        self.base_class_names = sorted(self.class_to_idx.keys(), key=lambda k: self.class_to_idx[k])

        logging.getLogger(__name__).debug(
            f"[CAP] CLIP绑定成功，准备缓存{len(self.base_class_names)}个训练类的文本特征"
        )

    def _build_text_cache(self, device):
        """构建训练类的文本特征缓存（首次forward时调用,no_grad）"""
        if self._text_cache_built or self.clip_model is None:
            return

        logging.getLogger(__name__).debug("[CAP] 正在构建训练类文本特征缓存...")

        with torch.no_grad():
            display_names = [self.class_alias.get(name, name) for name in self.base_class_names]

            prompts = [self.prompt_template.format(name.lower()) for name in display_names]

            text_tokens = self.tokenize_fn(prompts).to(device)
            text_feats = self.clip_model.encode_text(text_tokens)
            text_feats = F.normalize(text_feats, dim=-1)

            # 安全更新buffer（已在__init__中预先注册）
            self.base_text_feats = text_feats

        self._text_cache_built = True
        logging.getLogger(__name__).debug(
            f"[CAP] 缓存构建完成：{text_feats.shape}, device={text_feats.device}"
        )

    def get_semantic_delta(self, new_name, actual_length, device):
        """
        对未见类使用语义检索获取delta

        Args:
            new_name: 未见类名
            actual_length: 当前prompt长度
            device: 设备

        Returns:
            delta_new: [actual_length, text_width]
        """
        if not self._text_cache_built:
            self._build_text_cache(device)

        with torch.no_grad():
            # 1. 编码新类名
            display_name = self.class_alias.get(new_name, new_name)
            prompt = self.prompt_template.format(display_name.lower())
            text_token = self.tokenize_fn([prompt]).to(device)
            t_new = self.clip_model.encode_text(text_token)
            t_new = F.normalize(t_new, dim=-1)

            # 2. 计算余弦相似度
            sims = (self.base_text_feats @ t_new.T).squeeze(-1)

            # 3. Top-K检索
            topk_sims, topk_idx = sims.topk(min(self.top_k, len(sims)))

            # 4. Softmax加权
            weights = F.softmax(self.tau * topk_sims, dim=0)

            # 5. 加权平均delta
            rows = [self.class_to_idx[self.base_class_names[j]] for j in topk_idx.tolist()]
            topk_deltas_flat = self.class_delta.weight[rows]
            delta_new_flat = (weights.unsqueeze(-1) * topk_deltas_flat).sum(dim=0)
            delta_new = delta_new_flat.view(actual_length, self.text_width)

            if not hasattr(self, "_semantic_debug_count"):
                self._semantic_debug_count = 0
            if self._semantic_debug_count < 3:
                top_names = [self.base_class_names[i] for i in topk_idx.cpu().numpy()]
                logging.getLogger(__name__).debug(
                    f"[CAP语义检索] '{new_name}' → top-{self.top_k}: {top_names}"
                )
                logging.getLogger(__name__).debug(f"  相似度: {topk_sims.cpu().numpy()}")
                logging.getLogger(__name__).debug(f"  权重: {weights.cpu().numpy()}")
                self._semantic_debug_count += 1

        return delta_new

    def update_difficulty(self, class_names, losses):
        """更新难度统计"""
        if not self.training:
            return
        self.update_counter += 1
        for name, loss in zip(class_names, losses):
            loss_val = loss.item() if torch.is_tensor(loss) else loss
            self.loss_history[name].append(loss_val)
            self.global_losses.append(loss_val)

    def compute_difficulty_scores(self, class_names):
        """
        计算难度分数（支持未见类）
        - 已见类：用历史loss统计
        - 未见类：用top-k训练类的难度加权平均
        """
        scores = []

        if len(self.global_losses) > 50:
            global_mean = np.mean(list(self.global_losses)[-200:])
            global_std = np.std(list(self.global_losses)[-200:]) + 1e-6
        else:
            global_mean, global_std = 0.5, 0.15

        for name in class_names:
            if name in self.loss_history and len(self.loss_history[name]) > 10:
                # 已见类：用原有统计
                recent_losses = list(self.loss_history[name])[-30:]
                class_mean = np.mean(recent_losses)
                class_std = np.std(recent_losses) + 1e-6

                z_score = (class_mean - global_mean) / global_std
                difficulty = torch.sigmoid(torch.tensor(z_score * 2)).item()
                instability = min(class_std / global_std, 1.0)
                difficulty = 0.7 * difficulty + 0.3 * instability

            elif name in self.class_to_idx:
                difficulty = 0.5

            else:
                # 未见类：用语义相似的top-k类的难度加权平均
                if self._text_cache_built and self.clip_model is not None:
                    device = next(self.parameters()).device
                    with torch.no_grad():
                        display_name = self.class_alias.get(name, name)
                        prompt = self.prompt_template.format(display_name.lower())
                        text_token = self.tokenize_fn([prompt]).to(device)
                        t_new = self.clip_model.encode_text(text_token)
                        t_new = F.normalize(t_new, dim=-1)

                        sims = (self.base_text_feats @ t_new.T).squeeze(-1)
                        topk_sims, topk_idx = sims.topk(min(self.top_k, len(sims)))
                        weights = F.softmax(self.tau * topk_sims, dim=0)

                        neighbor_difficulties = []
                        for idx in topk_idx.cpu().numpy():
                            neighbor_name = self.base_class_names[idx]
                            neighbor_difficulties.append(
                                self.difficulty_scores.get(neighbor_name, 0.5)
                            )

                        if neighbor_difficulties:
                            difficulty = np.average(
                                neighbor_difficulties,
                                weights=weights.cpu().numpy()[: len(neighbor_difficulties)],
                            )
                        else:
                            difficulty = 0.5
                else:
                    difficulty = 0.5

            scores.append(difficulty)
            self.difficulty_scores[name] = difficulty

        return scores

    def get_difficulty_report(self):
        """获取难度统计报告（保持原有接口）"""
        if not self.difficulty_scores:
            return None
        sorted_classes = sorted(self.difficulty_scores.items(), key=lambda x: x[1], reverse=True)
        hard_classes = [(name, score) for name, score in sorted_classes if score > 0.7]
        easy_classes = [(name, score) for name, score in sorted_classes if score < 0.3]
        return {
            "hard_classes": sorted_classes[:5],
            "easy_classes": sorted_classes[-5:],
            "very_hard": hard_classes,
            "very_easy": easy_classes,
            "mean_difficulty": np.mean(list(self.difficulty_scores.values())),
            "total_updates": self.update_counter,
        }

    def forward(self, base_prompt, class_names):
        """
        ：支持未见类的语义检索

        Args:
            base_prompt: [prompt_num, prompt_length, text_width]
            class_names: List[str], 长度为batch_size

        Returns:
            enhanced_prompts: [batch_size, prompt_num, prompt_length, text_width]
        """
        batch_size = len(class_names)
        prompt_num = base_prompt.shape[0]
        actual_length = base_prompt.shape[1]
        device = base_prompt.device

        # Never replace the registered parameter after optimizer or checkpoint setup.
        if actual_length != self.prompt_length:
            raise ValueError("Prompt length disagrees with the checkpoint architecture")
        # 确保文本缓存已构建
        if self.clip_model is not None and not self._text_cache_built:
            self._build_text_cache(device)

        deltas_list = []
        for name in class_names:
            if name in self.class_to_idx:
                # 训练类：直接查表
                idx = self.class_to_idx[name]
                delta_flat = self.class_delta.weight[idx]
                delta = delta_flat.view(actual_length, self.text_width)
            else:
                # 未见类：语义检索
                delta = self.get_semantic_delta(name, actual_length, device)
            deltas_list.append(delta)

        deltas = torch.stack(deltas_list, dim=0)

        difficulty_scores = self.compute_difficulty_scores(class_names)
        enhanced_deltas = []

        for i, (name, difficulty) in enumerate(zip(class_names, difficulty_scores)):
            delta = deltas[i]
            threshold = 0.5 if self.training else 0.45

            if difficulty > threshold:
                enhancement_strength = (difficulty - threshold) / (1.0 - threshold)
                diff_tensor = torch.tensor([difficulty], dtype=torch.float32, device=device)
                modulation = self.difficulty_modulator(diff_tensor.unsqueeze(0)).squeeze(0)
                enhancement_strength = (difficulty - 0.6) / 0.4
                delta = delta + enhancement_strength * 0.2 * self.hard_class_enhancer(delta)

                if modulation.dim() == 1:
                    modulation = modulation.unsqueeze(0).expand(actual_length, -1)
                delta = delta * (1 + 0.3 * enhancement_strength * modulation)

            enhanced_deltas.append(delta)

        enhanced_deltas = torch.stack(enhanced_deltas, dim=0)
        base_prompt_expanded = base_prompt.unsqueeze(0).expand(batch_size, -1, -1, -1)
        enhanced_deltas_expanded = enhanced_deltas.unsqueeze(1).expand(-1, prompt_num, -1, -1)
        enhanced_prompts = base_prompt_expanded + enhanced_deltas_expanded

        return enhanced_prompts
