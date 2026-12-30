import argparse
import json
import logging
import os
import random

import numpy as np
import torch
import torch.nn.functional as F  # 用于排斥性损失中的 F.cosine_similarity
from PIL import Image
from torch import nn
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from loss import DiceLoss, FocalLoss, Orthogonal_Loss
from models.anomaly_prototype_memory import AnomalyPrototypeMemory
from models.EMA import EMA
from models.evaluate import evaluate_pre
from models.model_CLIP import Load_CLIP, tokenize
from models.prototype_enhanced_model import PrototypeEnhancedModel
from models.test_time_adapter import MemoryBankAdapter, TestTimePromptAdapter
from models.text_guided_anomaly_generator import TextGuidedAnomalyGenerator
from models.VPB import Context_Prompting, TextEncoder

try:
    from torchvision.transforms import InterpolationMode

    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC
# 细粒度视觉-文本对齐模块（含视觉→文本维度投影）
from models.fine_grained_alignment import HierarchicalVisionTextAlignment
from models.pseudo_anomaly_generator import SimplePseudoAnomalyGenerator


def _convert_image_to_rgb(image):
    return image.convert("RGB")


def _transform_test(n_px):
    return Compose(
        [
            Resize((n_px, n_px), interpolation=BICUBIC),
            CenterCrop((n_px, n_px)),
            _convert_image_to_rgb,
            ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ]
    )


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train(args):
    # 设备与输出目录

    device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_path, exist_ok=True)
    if any(n.endswith(".pth") for n in os.listdir(args.save_path)):
        raise FileExistsError("Output contains checkpoints. Select a new --save_path.")
    log_path = os.path.join(args.save_path, "result.txt")

    # 日志设置
    root_logger = logging.getLogger()
    for h in root_logger.handlers[:]:
        root_logger.removeHandler(h)
    root_logger.setLevel(logging.WARNING)
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter(
        "%(asctime)s.%(msecs)03d - %(levelname)s: %(message)s", datefmt="%y-%m-%d %H:%M:%S"
    )
    fh = logging.FileHandler(log_path, mode="a+")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)

    # 打印参数
    for k, v in sorted(vars(args).items()):
        logger.info(f"{k}: {v}")

    # 读取模型配置
    with open(args.config_path, "r") as f:
        cfg = json.load(f)
    args.vision_width = cfg["vision_cfg"]["width"]
    args.text_width = cfg["text_cfg"]["width"]
    args.embed_dim = cfg["embed_dim"]

    # 加载 CLIP
    model_clip, _, _ = Load_CLIP(args.image_size, args.pretrained_path, device=device)
    tokenizer = tokenize
    model_clip.to(device)
    model_clip.eval().requires_grad_(False)

    # 初始化对齐模块
    alignment = HierarchicalVisionTextAlignment(
        embed_dim=args.embed_dim, vision_dim=args.vision_width, num_heads=8, dropout=0.1
    ).to(device)

    with torch.no_grad():
        dummy_img = torch.randn(1, 3, args.image_size, args.image_size).to(device)
        _, _, test_patches = model_clip.encode_image(dummy_img, args.features_list)
        actual_dims = [p.shape[-1] for p in test_patches]
        logger.info(f"实际patch维度: {actual_dims}")
    from models.freq_resgate_advanced import MultiScaleFreqResGate

    freq_module = MultiScaleFreqResGate(actual_dims, d_state=8, num_layers=2).to(device)
    # 初始化测试时适配模块
    tta_module = TestTimePromptAdapter(args).to(device)
    for p in tta_module.parameters():
        p.requires_grad = False
    memory_bank = MemoryBankAdapter(args).to(device)
    logger.info("测试时适配模块已初始化")
    # 初始化伪异常生成器
    try:
        anomaly_generator = TextGuidedAnomalyGenerator(args, clip_model=model_clip).to(device)
        logger.info("文本引导伪异常生成器已初始化")
    except Exception as e:
        logger.warning(f"无法初始化文本引导异常生成器: {e}，回退到简单版本。")
        anomaly_generator = SimplePseudoAnomalyGenerator(args).to(device)
        logger.info("伪异常生成器已初始化（简单版本）")

    prototype_memory = None
    if args.use_prototype_memory:
        prototype_memory = AnomalyPrototypeMemory(
            dim=args.embed_dim,
            num_prototypes=args.num_prototypes,
            domain_prototypes=args.domain_prototypes if args.enable_cross_domain else 3,
            momentum=args.prototype_momentum,
            temperature=0.1,
            diversity_weight=0.1,
            use_sparse=args.use_sparse_prototype,
            lambda_sparse=args.lambda_sparse,
            tau_simplex=args.tau_simplex,
            max_iter=args.sparse_max_iter,
            enable_cross_domain=args.enable_cross_domain,
        ).to(device)
        logger.info(f"异常原型记忆网络已初始化 (跨域={args.enable_cross_domain})")

    # 数据集
    preprocess = _transform_test(args.image_size)
    from data import loaders

    train_loader, val_loader, val_obj_list = loaders(args, preprocess)
    if args.source_only_prompts:
        args.source_classes = val_obj_list
    # 构建模型
    PFL_TextEncoder = TextEncoder(model_clip, args).to(device)
    MyModel = Context_Prompting(args=args).to(device)
    MyModel.train()
    if prototype_memory is not None and args.prototype_wrapper:
        MyModel = PrototypeEnhancedModel(
            base_model=MyModel, prototype_memory=prototype_memory, fusion_weight=0.3
        ).to(device)
        logger.info("使用原型增强模型")

    # 参数分组
    prm_prompt, prm_pfl, prm_linear, prm_cls = [], [], [], []
    for n, m in MyModel.named_parameters():
        if "prompt" in n:
            prm_prompt.append(m)
        elif "PFL" in n and "encoder" not in n and "decoder" not in n:
            prm_pfl.append(m)
        elif any(x in n for x in ("class_mapping", "image_mapping", "fuse")):
            prm_cls.append(m)

        elif "temperature" not in n and "prototype_memory" not in n:
            prm_linear.append(m)

    # 构建参数组
    param_groups = [
        {"params": prm_prompt, "lr": args.learning_rate_prompt},
        {
            "params": [
                getattr(MyModel, "base_model", MyModel).temperature_pixel,
                getattr(MyModel, "base_model", MyModel).temperature_image,
            ],
            "lr": 0.01,
        },
        {"params": prm_pfl, "lr": args.learning_rate_PFL},
        {"params": prm_linear, "lr": args.learning_rate_linear},
        {"params": alignment.parameters(), "lr": args.learning_rate},
        {"params": freq_module.parameters(), "lr": args.learning_rate * 0.1, "weight_decay": 1e-4},
    ]

    if args.use_cap and hasattr(PFL_TextEncoder, "cap"):
        param_groups.append(
            {
                "params": (p for p in PFL_TextEncoder.cap.parameters() if p.requires_grad),
                "lr": args.learning_rate * args.cap_lr_scale,
            }
        )
        logger.info("CAP参数已添加到优化器")

    if prototype_memory is not None:
        param_groups.append(
            {"params": prototype_memory.parameters(), "lr": args.learning_rate * 0.5}
        )

    if args.single_stage_final_head:
        param_groups.append({"params": prm_cls, "lr": args.learning_rate_linear})
        logger.info("Single-stage final-head ablation: prm_cls is added to Stage-I optimizer.")
    optim1 = torch.optim.Adam(param_groups, lr=args.learning_rate, betas=(0.5, 0.999))
    # 损失函数
    loss_focal = FocalLoss()
    loss_dice = DiceLoss()
    loss_ort = Orthogonal_Loss()
    loss_cross = nn.CrossEntropyLoss()

    scheduler = get_cosine_schedule_with_warmup(
        optim1,
        num_warmup_steps=int(0.1 * len(train_loader) * args.epochs),
        num_training_steps=len(train_loader) * args.epochs,
    )

    # EMA
    ema = EMA(MyModel, decay=args.alpha)
    ema.register()

    # 训练循环
    best_px, best_img, patience, stage = -1, -1, 0, 1
    optim = optim1

    for epoch in range(args.epochs):
        MyModel.train()
        freq_module.train()
        PFL_TextEncoder.cap.train()
        model_clip.eval()
        tta_module.train()

        seg_losses, cls_losses = [], []
        bar = tqdm(train_loader, desc=f"Stage{stage} Epoch {epoch + 1}/{args.epochs}")

        for batch_idx, batch in enumerate(bar):
            optim1.zero_grad(set_to_none=True)
            optim.zero_grad()
            img = batch["img"].to(device)
            cls = batch["anomaly"].to(device)
            name = batch["cls_name"]
            # 安全的 squeeze：只移除单一通道维度，保留 batch 维度
            gt = batch["img_mask"].to(device)
            if gt.dim() == 4 and gt.size(1) == 1:
                gt = gt.squeeze(1)  # [B, 1, H, W] -> [B, H, W]
            elif gt.dim() == 2:
                gt = gt.unsqueeze(0)  # [H, W] -> [1, H, W] (边界情况)
            gt = (gt > 0.5).float()

            with torch.no_grad():
                normal_mask = cls == 0
                if normal_mask.sum() > 0 and torch.rand(1) < 0.3:
                    normal_images = img[normal_mask]
                    normal_names = [name[i] for i, mask in enumerate(normal_mask) if mask]
                    pseudo_anomaly, anomaly_masks, anomaly_info = anomaly_generator(
                        normal_images, class_names=normal_names
                    )
                    if batch_idx % 50 == 0 and isinstance(anomaly_info, list):
                        logger.info(
                            f"生成的异常类型: {anomaly_info[0] if anomaly_info else 'None'}"
                        )

                    num_replace = min(len(torch.where(normal_mask)[0]), len(pseudo_anomaly))
                    if num_replace > 0:
                        replace_idx = torch.where(normal_mask)[0][:num_replace]
                        img[replace_idx] = pseudo_anomaly[:num_replace]
                        cls[replace_idx] = 1
                        gt[replace_idx] = anomaly_masks[:num_replace].squeeze(1)

                img_feats, _, patch_tokens_list = model_clip.encode_image(img, args.features_list)

            patch_tokens_list, _ = freq_module(patch_tokens_list)
            text_emb, loss_reg = getattr(MyModel, "base_model", MyModel).forward_ensemble(
                PFL_TextEncoder, img_feats, patch_tokens_list, name, device, tokenizer, mode="train"
            )
            # 3) 拼接所有层并对齐
            patch_tokens_tensor = (
                torch.cat(patch_tokens_list, dim=1)
                if isinstance(patch_tokens_list, list)
                else patch_tokens_list
            )
            text_emb = alignment(text_emb, patch_tokens_tensor)

            # 3.5) 应用测试时适配
            text_emb = tta_module(text_emb, img_feats, update=False)

            # 3.6) 更新记忆库
            if stage == 1 and normal_mask.any():
                memory_bank.update_bank(img_feats[normal_mask])

            # 4) 下游模型 forward

            pro_img, anomaly_maps = MyModel(
                text_emb,
                img_feats,
                patch_tokens_list,
                stage=stage,
                mode="train",
                args=args,
                class_names=name,
            )
            pro_img = pro_img.squeeze(2)

            # 5) 随机选 prompt
            idx = torch.randint(0, args.prompt_num, (1,)).item()
            pro_pair = torch.cat(
                [
                    pro_img[:, idx : idx + 1],
                    pro_img[:, idx + args.prompt_num : idx + args.prompt_num + 1],
                ],
                dim=1,
            )
            # 6) 计算损失
            loss_cls = loss_cross(pro_pair, cls)
            loss_dist = sum(loss_reg[1:])
            loss_txt = loss_ort(text_emb, args)
            loss_f, loss_d = 0, 0
            for amap in anomaly_maps:
                amap_sel = torch.cat(
                    [
                        amap[:, idx : idx + 1],
                        amap[:, idx + args.prompt_num : idx + args.prompt_num + 1],
                    ],
                    dim=1,
                )
                amap_sel = torch.softmax(amap_sel, dim=1)
                loss_f += loss_focal(amap_sel, gt)
                loss_d += loss_dice(amap_sel, gt)
            loss_seg = loss_f + loss_d

            total_proto_loss = 0.0
            if prototype_memory is not None and stage == 1:
                # 移除cls.sum() > 0的限制，让所有样本都参与
                prototype_features = img_feats.detach()
                use_sparse = (
                    args.use_sparse_prototype if hasattr(args, "use_sparse_prototype") else False
                )

                if use_sparse:
                    # 稀疏模式
                    proto_anomaly_scores, proto_aux_losses = prototype_memory(
                        prototype_features,
                        name,
                        is_training=True,
                        use_sparse=True,
                        lambda_sparse=args.lambda_sparse,
                    )

                    if "sparse_recon" in proto_aux_losses:
                        sparse_recon_loss = proto_aux_losses["sparse_recon"]
                        total_proto_loss = sparse_recon_loss * args.sparse_weight

                    else:
                        use_sparse = False

                if not use_sparse:
                    # 标准模式
                    proto_anomaly_scores, proto_aux_losses = prototype_memory(
                        prototype_features, name, is_training=True, use_sparse=False
                    )

                has_anomaly = cls.sum() > 0

                if has_anomaly:
                    # Batch中有异常样本：计算监督损失
                    pos_weight = (cls == 0).sum().float() / (cls == 1).sum().float() + 1e-8
                    pos_weight = torch.clamp(pos_weight, min=1.0, max=10.0)

                    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
                    if proto_anomaly_scores.dim() == 2 and proto_anomaly_scores.size(1) == 1:
                        proto_anomaly_scores = proto_anomaly_scores.squeeze(1)
                    proto_loss = criterion(proto_anomaly_scores, cls.float())
                    proto_loss = torch.clamp(proto_loss, max=5.0)

                    total_proto_loss = total_proto_loss + proto_loss * args.prototype_weight

                else:
                    # Batch全是正常样本：使用自监督损失促进原型更新
                    if prototype_features.size(0) > 1:
                        # 计算特征间的紧凑性（正常样本应该聚集）
                        features_norm = F.normalize(prototype_features, dim=1)
                        similarity_matrix = torch.mm(features_norm, features_norm.t())

                        # 除去对角线
                        mask = ~torch.eye(
                            similarity_matrix.size(0), dtype=torch.bool, device=device
                        )
                        inter_similarity = similarity_matrix[mask].mean()

                        # 鼓励正常样本特征紧凑（最大化相似度 = 最小化负相似度）
                        compactness_loss = 1.0 - inter_similarity
                        total_proto_loss = (
                            total_proto_loss + compactness_loss * 0.1 * args.prototype_weight
                        )

                # 多样性损失（保持在原位置）
                if "diversity" in proto_aux_losses:
                    diversity_loss = proto_aux_losses["diversity"]
                    if diversity_loss > 0:
                        total_proto_loss = total_proto_loss + diversity_loss

            if stage == 1:
                loss = loss_cls + loss_seg + loss_dist + loss_txt
                # 添加原型损失
                if prototype_memory is not None:
                    loss = loss + args.prototype_weight * total_proto_loss

                # 添加排斥性损失
                normal_idx = torch.where(cls == 0)[0]
                anomaly_idx = torch.where(cls == 1)[0]
                if epoch > 5 and len(normal_idx) > 0 and len(anomaly_idx) > 0:
                    normal_feats = img_feats[normal_idx]
                    anomaly_feats = img_feats[anomaly_idx]
                    similarity = F.cosine_similarity(
                        normal_feats.unsqueeze(1), anomaly_feats.unsqueeze(0), dim=2
                    )
                    margin = 0.5
                    loss_repulsive = torch.clamp(similarity + margin, min=0).mean()
                    loss = loss + 0.1 * loss_repulsive

            else:
                loss = loss_cls

            if args.use_cap and hasattr(PFL_TextEncoder, "cap"):
                # 为每个样本计算损失
                cap_losses = []
                for i in range(len(name)):
                    if cls[i] == 1:  # 异常样本
                        # 使用分割损失的均值
                        if isinstance(loss_seg, torch.Tensor) and loss_seg.numel() > 1:
                            sample_loss = loss_seg[i] if loss_seg.shape[0] > i else loss_seg.mean()
                        else:
                            sample_loss = loss_seg
                    else:  # 正常样本
                        # 使用分类损失
                        if isinstance(loss_cls, torch.Tensor) and loss_cls.numel() > 1:
                            sample_loss = loss_cls[i] if loss_cls.shape[0] > i else loss_cls.mean()
                        else:
                            sample_loss = loss_cls

                    cap_losses.append(sample_loss.detach())

                PFL_TextEncoder.cap.update_difficulty(name, cap_losses)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}, batch {batch_idx}")
            loss.backward()

            optim.step()
            scheduler.step()

            seg_losses.append(loss_seg.item())
            cls_losses.append(loss_cls.item())
            bar.set_postfix({"L_seg": np.mean(seg_losses), "L_cls": np.mean(cls_losses)})
            torch.cuda.empty_cache()

        # 验证
        base = getattr(MyModel, "base_model", MyModel)
        base.zk_n = base.zk_a = None
        PFL_TextEncoder.eval()
        freq_module.eval()
        ap_px, ap_img = evaluate_pre(
            val_loader,
            model_clip,
            MyModel,
            device,
            args,
            val_obj_list,
            PFL_TextEncoder,
            tokenizer,
            stage,
            freq_module=freq_module,
            tta_module=tta_module,
            memory_bank=memory_bank,
        )

        logger.info(
            f"[Stage{stage}][Epoch {epoch + 1}] seg={np.mean(seg_losses):.4f} "
            f"cls={np.mean(cls_losses):.4f} ap_px={ap_px:.4f} ap_img={ap_img:.4f}"
        )
        if not (np.isfinite(ap_px) and np.isfinite(ap_img)):
            raise FloatingPointError("Validation returned a non-finite AP")
        is_best = ap_px > best_px if stage == 1 else ap_img > best_img
        if (epoch + 1) % args.save_freq == 0 or (epoch + 1) == args.epochs or is_best:
            ckpt = os.path.join(args.save_path, f"epoch_{epoch + 1}_{stage}.pth")

            # 准备保存字典
            save_dict = {
                "alignment": alignment.state_dict(),
                "freq_module": freq_module.state_dict(),
                "tta_module": tta_module.state_dict(),
                "memory_bank": memory_bank.state_dict(),
                # Reuse the external frozen CLIP weights across checkpoints.
                "PFL_TextEncoder": {
                    k: v
                    for k, v in PFL_TextEncoder.state_dict().items()
                    if "clip_model." not in k and k != "cap.base_text_feats"
                },
                "stage": stage,
                "config": {
                    k: v
                    for k, v in vars(args).items()
                    if not k.endswith("_path") and k not in ("config", "split")
                },
            }

            if args.use_cap and hasattr(PFL_TextEncoder, "cap"):
                save_dict["cap_enabled"] = True
                save_dict["cap_config"] = {
                    "num_classes": 30,
                    "prompt_length": args.prompt_context_len + args.prompt_state_len,
                    "text_width": args.text_width,
                    "lr_scale": args.cap_lr_scale,
                }
                # 保存难度统计
                if hasattr(PFL_TextEncoder.cap, "difficulty_scores"):
                    save_dict["cap_difficulty_scores"] = {
                        k: float(v) for k, v in PFL_TextEncoder.cap.difficulty_scores.items()
                    }
                    save_dict["cap_update_counter"] = PFL_TextEncoder.cap.update_counter
                logger.info("CAP状态和难度统计已保存")

            if prototype_memory is not None:
                save_dict["prototype_memory"] = prototype_memory.state_dict()

                save_dict["cross_domain_state"] = {
                    k: v
                    for k, v in prototype_memory.save_cross_domain_state().items()
                    if k not in ("reconstruction_errors", "last_active_counts")
                }
                save_dict["use_sparse_prototype"] = args.use_sparse_prototype
                save_dict["lambda_sparse"] = args.lambda_sparse
                save_dict["enable_cross_domain"] = args.enable_cross_domain

            # 处理包装的模型（保持原有代码）
            if isinstance(MyModel, PrototypeEnhancedModel):
                save_dict["MyModel"] = MyModel.base_model.state_dict()
                save_dict["prototype_memory"] = MyModel.prototype_memory.state_dict()
                save_dict["is_prototype_enhanced"] = True
            else:
                save_dict["MyModel"] = MyModel.state_dict()
                save_dict["is_prototype_enhanced"] = False

            torch.save(save_dict, ckpt)
            if is_best:
                torch.save(save_dict, os.path.join(args.save_path, f"best_stage{stage}.pth"))
            logger.info(f"Checkpoint saved: {ckpt}")
        # Early Stop & EMA
        if args.single_stage_final_head:
            # Keep the whole training in Stage I for the single-stage final-head ablation.
            # We track image-level AP only for model monitoring, but do not switch to Stage II.
            if ap_img > best_img:
                best_img, patience = ap_img, 0
                ema.save_check()
            else:
                patience += 1

            logger.info(
                f"[Single-stage final-head ablation] Keep Stage I for all epochs. "
                f"Best image-level AP: {best_img:.4f}"
            )

        else:
            if stage == 1:
                if ap_px > best_px:
                    best_px, patience = ap_px, 0
                    ema.save_check()
                else:
                    patience += 1
                    if patience >= 3:
                        ema.load_check()
                        stage = 2
                        best_img = -1
                        patience = 0
                        for p in tta_module.parameters():
                            p.requires_grad = True

                        optim = torch.optim.Adam(
                            list(prm_cls) + list(tta_module.parameters()),
                            lr=args.learning_rate_linear,
                            betas=(0.5, 0.999),
                        )
                        scheduler = get_cosine_schedule_with_warmup(
                            optim,
                            num_warmup_steps=0,
                            num_training_steps=len(train_loader) * (args.epochs - epoch - 1),
                        )
            else:
                if ap_img > best_img:
                    best_img, patience = ap_img, 0
                    ema.save_check()
                else:
                    patience += 1
                    if patience >= 3:
                        logger.info("Early stop")
                        break


def options(argv=None):
    p = argparse.ArgumentParser(description="Train the CMRC research snapshot.")
    p.add_argument("--config", default="configs/experiment.json")
    p.add_argument("--config_path", default="configs/ViT-L-14-336.json")
    p.add_argument("--pretrained_path", required=True)
    p.add_argument("--train_data_path", required=True)
    p.add_argument("--save_path", required=True)
    p.add_argument("--device_id", type=int, default=0)
    for key in ["epochs", "batch_size", "seed", "split_seed", "save_freq"]:
        p.add_argument("--" + key, type=int)
    args = p.parse_args(argv)
    with open(args.config, encoding="utf8") as f:
        settings = json.load(f)
    settings.update({k: v for k, v in vars(args).items() if v is not None})
    if min(settings["epochs"], settings["save_freq"], settings["eval_samples"]) < 1:
        p.error("epochs, save_freq and eval_samples must be positive")
    if not all(
        settings[k]
        for k in ["use_prototype_memory", "enable_cross_domain", "use_sparse_prototype", "use_cap"]
    ):
        p.error("This release supports the full model path only.")
    if settings["dataset"] != "visa":
        p.error("Only VisA source training is packaged in this snapshot.")
    if settings["fusion_weights"] != [1.0, 0.0, 0.0]:
        p.error("Use evaluate.py --fusion paper to change scoring after training.")
    return argparse.Namespace(**settings)


if __name__ == "__main__":
    args = options()
    if torch.cuda.is_available():
        torch.cuda.set_device(args.device_id)
    setup_seed(args.seed)
    train(args)
