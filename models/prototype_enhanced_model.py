import logging

# models/prototype_enhanced_model.py
import torch
import torch.nn as nn


class PrototypeEnhancedModel(nn.Module):
    """
    包装原始模型，添加原型记忆增强
    - 训练时：原型参与损失计算和梯度更新
    - 测试时：原型参与推理但不更新参数
    """

    def __init__(self, base_model, prototype_memory, fusion_weight=0.3):
        super().__init__()
        self.base_model = base_model
        self.prototype_memory = prototype_memory
        self.fusion_weight = fusion_weight

        # 用于调试的标志
        self._test_logged = False

    def forward(self, text_emb, img_feats, patch_tokens_list, stage, mode, args, class_names=None):
        """
        前向传播，包含原型增强

        Args:
            text_emb: 文本嵌入 [B, D]
            img_feats: 图像特征 [B, D]
            patch_tokens_list: 多尺度patch tokens列表
            stage: 训练阶段 (1或2)
            mode: "train" 或 "test"
            args: 参数对象
            class_names: 类别名称列表
        """
        # 1. 调用原始模型获取基础预测
        pro_img, anomaly_maps = self.base_model(
            text_emb, img_feats, patch_tokens_list, stage, mode, args
        )

        # 2. 如果启用原型记忆且在像素级预测阶段
        if self.prototype_memory is not None and stage == 1 and class_names is not None:
            # 确定是否使用稀疏编码
            if mode == "train":
                use_sparse = getattr(args, "use_sparse_prototype", False)
                lambda_sparse = getattr(args, "lambda_sparse", 0.01)
            else:
                use_sparse = getattr(args, "use_sparse_test", False)
                lambda_sparse = getattr(args, "lambda_sparse", 0.01)

            # 3. 调用原型记忆
            if mode == "train":
                # 训练模式：参与梯度计算
                proto_scores, aux_losses = self.prototype_memory(
                    img_feats,
                    class_names,
                    is_training=True,
                    use_sparse=use_sparse,
                    lambda_sparse=lambda_sparse,
                )
            else:
                # 测试模式：不更新参数
                with torch.no_grad():
                    proto_scores, aux_losses = self.prototype_memory(
                        img_feats,
                        class_names,
                        is_training=False,
                        use_sparse=use_sparse,
                        lambda_sparse=lambda_sparse,
                    )

                    # 只在第一次调用时打印调试信息
                    if not self._test_logged:
                        if hasattr(self.prototype_memory, "last_active_prototypes"):
                            avg_active = self.prototype_memory.last_active_prototypes
                            logging.getLogger(__name__).debug(
                                f"[原型增强模型-测试] 平均激活原型数: {avg_active:.2f}"
                            )
                        self._test_logged = True

            # 4. 将图像级原型分数融合到像素级异常图中
            B = anomaly_maps[0].shape[0]
            H, W = anomaly_maps[0].shape[2], anomaly_maps[0].shape[3]

            # 处理proto_scores的维度
            if proto_scores.dim() == 1:
                proto_scores = proto_scores.unsqueeze(1)  # [B] -> [B, 1]
            elif proto_scores.dim() == 2 and proto_scores.size(1) > 1:
                proto_scores = proto_scores.mean(dim=1, keepdim=True)  # 多输出取平均

            # 扩展到像素级 [B, 1] -> [B, 1, H, W]
            proto_scores_pixel = proto_scores.view(B, 1, 1, 1).expand(B, 1, H, W)

            # 5. 增强每个尺度的异常图
            enhanced_maps = []
            for amap in anomaly_maps:
                C = amap.shape[1]  # 通道数（通常是prompt数量）

                # 将原型分数扩展到所有通道 [B, 1, H, W] -> [B, C, H, W]
                proto_boost = proto_scores_pixel.expand(-1, C, -1, -1)

                # 加权融合
                enhanced = amap + self.fusion_weight * proto_boost
                enhanced_maps.append(enhanced)

            anomaly_maps = enhanced_maps

        return pro_img, anomaly_maps

    def forward_ensemble(self, *args, **kwargs):
        """
        包装base_model的forward_ensemble方法
        关键：让原型记忆在测试阶段也参与推理

        Args:
            args: 位置参数，通常包括：
                - PFL_TextEncoder
                - img_feats [B, D]
                - patch_tokens_list
                - class_names
                - device
                - tokenizer
            kwargs: 关键字参数，包括：
                - mode: "train" 或 "test"
                - args: 参数对象
        """
        # 1. 调用base_model的forward_ensemble获取文本嵌入
        text_emb, loss_reg = self.base_model.forward_ensemble(*args, **kwargs)

        # 2. 在测试模式下让原型记忆参与推理
        mode = kwargs.get("mode", "train")

        if mode == "test" and self.prototype_memory is not None:
            # 从参数中提取必要信息
            # forward_ensemble的典型签名：
            # (text_encoder, img_feats, patch_tokens, class_names, device, tokenizer, mode)
            img_feats = args[1] if len(args) > 1 else None
            class_names = args[3] if len(args) > 3 else None
            test_args = kwargs.get("args", None)

            if img_feats is not None and class_names is not None:
                # 调用原型记忆进行推理（非训练模式）
                with torch.no_grad():
                    use_sparse = (
                        getattr(test_args, "use_sparse_test", False) if test_args else False
                    )
                    lambda_sparse = getattr(test_args, "lambda_sparse", 0.01) if test_args else 0.01

                    proto_scores, proto_aux = self.prototype_memory(
                        img_feats,
                        class_names,
                        is_training=False,
                        use_sparse=use_sparse,
                        lambda_sparse=lambda_sparse,
                    )

                    # 记录激活统计（用于调试）
                    if hasattr(self.prototype_memory, "last_active_prototypes"):
                        avg_active = self.prototype_memory.last_active_prototypes

                        # 只在第一次调用时打印
                        if not hasattr(self, "_ensemble_logged"):
                            logging.getLogger(__name__).debug(
                                f"[原型增强-forward_ensemble] 平均激活原型数: {avg_active:.2f}"
                            )

                            # 如果使用稀疏编码，输出更多统计
                            if use_sparse and "sparsity" in proto_aux:
                                logging.getLogger(__name__).debug(
                                    f"[稀疏统计] 当前Top-K: {proto_aux.get('current_topk', 'N/A')}"
                                )

                            self._ensemble_logged = True

        return text_emb, loss_reg

    def __getattr__(self, name):
        """
        转发未定义的属性访问到base_model
        这样可以透明地访问base_model的所有属性和方法
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_model, name)
