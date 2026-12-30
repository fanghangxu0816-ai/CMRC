import logging

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from tqdm import tqdm


def compute_s_text_from_pro_img(pro_img):
    """
    Convert pro_img logits to image-level text-matching anomaly score.
    Supports:
        [B, 2P]
        [B, 2P, 1]
        [B, 2, P]
    """
    if pro_img.dim() == 3 and pro_img.size(-1) == 1:
        pro_img = pro_img.squeeze(-1)

    if pro_img.dim() == 3 and pro_img.size(1) == 2:
        # [B, 2, P]
        prob = torch.softmax(pro_img, dim=1)[:, 1, :]
        return prob.mean(dim=1)

    if pro_img.dim() == 2:
        # [B, 2P]
        C = pro_img.size(1)
        half = C // 2
        scores = []
        for j in range(half):
            logits = torch.stack([pro_img[:, j], pro_img[:, j + half]], dim=1)
            prob = torch.softmax(logits, dim=1)[:, 1]
            scores.append(prob)
        return torch.stack(scores, dim=1).mean(dim=1)

    raise ValueError(f"Unsupported pro_img shape: {pro_img.shape}")


def compute_s_pix_from_maps(anomaly_maps):
    """
    Convert anomaly maps to pixel-level image statistic.
    anomaly_maps: list of [B, 2P, H, W]
    return:
        s_pix: [B]
        M: [B, H, W]
    """
    layer_maps = []

    for amap in anomaly_maps:
        C = amap.size(1)
        half = C // 2

        prompt_maps = []
        for j in range(half):
            logits = torch.stack([amap[:, j, :, :], amap[:, j + half, :, :]], dim=1)
            prob_map = torch.softmax(logits, dim=1)[:, 1, :, :]
            prompt_maps.append(prob_map)

        layer_map = torch.stack(prompt_maps, dim=1).mean(dim=1)
        layer_maps.append(layer_map)

    M = torch.stack(layer_maps, dim=1).mean(dim=1)
    s_pix = F.adaptive_max_pool2d(M.unsqueeze(1), output_size=1).flatten()

    return s_pix, M


def evaluate_pre(
    val_dataloader,
    model_clip,
    MyModel,
    device,
    args,
    val_obj_list_post,
    PFL_TextEncoder,
    tokenizer,
    stage,
    freq_module=None,
    tta_module=None,
    memory_bank=None,
    fpn_module=None,
    prototype_memory=None,
):
    # unwrap 可能被 PrototypeEnhancedModel 包装的 model（它本身没 forward_ensemble）
    # 递归获取最底层的Context_Prompting模型
    model_for_forward = MyModel
    while hasattr(model_for_forward, "base_model"):
        model_for_forward = model_for_forward.base_model
    model_for_forward.eval()
    MyModel.eval()  # 保留原封装用于后续 forward（如原型增强影响 downstream）

    results = {"cls_names": [], "imgs_masks": [], "anomaly_maps": [], "pr_sp": [], "gt_sp": []}

    logging.getLogger(__name__).debug("-------------------start evaluating ---------------------")
    bar = tqdm(val_dataloader)
    if tta_module is not None:
        tta_module.eval()  # 但仍然允许参数更新
    for items in bar:
        image = items["img"].to(device)
        cls_name = items["cls_name"][0]
        results["cls_names"].append(cls_name)
        results["gt_sp"].append(items["anomaly"].item())

        gt_mask = items["img_mask"]
        gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0
        results["imgs_masks"].append(gt_mask)

        with torch.no_grad():
            image_features, _, patch_tokens = model_clip.encode_image(image, args.features_list)
            if freq_module is not None:
                patch_tokens, _ = freq_module(patch_tokens)
            text_embeddings, _ = model_for_forward.forward_ensemble(
                PFL_TextEncoder,
                image_features,
                patch_tokens,
                [cls_name],
                device,
                tokenizer,
                mode="test",
            )
            # Validation uses the current adapter without an online update.
            if tta_module is not None:
                text_embeddings = tta_module(text_embeddings, image_features, update=False)

            # 使用记忆库计算额外的异常分数
            if memory_bank is not None:
                memory_bank.compute_anomaly_score(image_features)
                # 可以将这个分数与原始分数融合

            pro_img, anomaly_maps = MyModel(
                text_embeddings, image_features, patch_tokens, stage=stage, mode="val", args=args
            )

            # 直接使用 anomaly_maps，因为没有 refined_maps 了
            maps_for_evaluation = anomaly_maps

            if pro_img is not None and anomaly_maps is not None:
                s_text = compute_s_text_from_pro_img(pro_img)
                s_pix, _ = compute_s_pix_from_maps(anomaly_maps)

                if prototype_memory is not None:
                    was_training = prototype_memory.training
                    prototype_memory.eval()

                    s_dprm, _ = prototype_memory(
                        image_features.detach(),
                        [cls_name],
                        is_training=False,
                        use_sparse=getattr(
                            args, "use_sparse_test", getattr(args, "use_sparse_prototype", False)
                        ),
                        lambda_sparse=getattr(args, "lambda_sparse", 0.01),
                        labels=None,
                    )
                    s_dprm = s_dprm.view_as(s_text)

                    if was_training:
                        prototype_memory.train()
                else:
                    s_dprm = torch.zeros_like(s_text)

                if hasattr(model_for_forward, "fuse_scores"):
                    s_final, fusion_weights = model_for_forward.fuse_scores(s_text, s_dprm, s_pix)
                else:
                    # fallback: old behavior
                    s_final = s_text

                results["pr_sp"].append(s_final.item())
            else:
                results["pr_sp"].append(0.0)

            amap_list = []
            if maps_for_evaluation is not None:
                for am in maps_for_evaluation:
                    C2 = am.size(1)
                    half2 = C2 // 2

                    # 在评估时，prompt数量总是 prompt_num * sample_num
                    num_prompts_per_class_px = half2

                    temp = 0

                    for i in range(num_prompts_per_class_px):
                        two = torch.stack([am[:, i, :, :], am[:, i + half2, :, :]], dim=1)
                        temp += two.softmax(dim=1)

                    # 对所有prompt的结果取平均，然后取“异常”通道
                    temp /= num_prompts_per_class_px
                    anomaly_map = temp[:, 1, :, :]
                    amap_list.append(anomaly_map.cpu().numpy())

            if amap_list:
                anomaly_map = np.mean(amap_list, axis=0)[0]
                results["anomaly_maps"].append(anomaly_map)
            else:
                results["anomaly_maps"].append(np.zeros(gt_mask.shape[-2:]))

    # 恢复了计算指标的完整逻辑
    ap_px_ls = []
    ap_sp_ls = []

    for obj in val_obj_list_post:
        gt_px, pr_px, gt_sp, pr_sp = [], [], [], []
        for idx, name in enumerate(results["cls_names"]):
            if name == obj:
                gt_px.append(results["imgs_masks"][idx].squeeze(1).numpy())
                pr_px.append(results["anomaly_maps"][idx])
                gt_sp.append(results["gt_sp"][idx])
                pr_sp.append(results["pr_sp"][idx])

        if not gt_px:  # 如果没有该类别的样本，则跳过
            continue

        gt_px = np.array(gt_px).ravel()
        pr_px = np.array(pr_px).ravel()
        gt_sp = np.array(gt_sp)
        pr_sp = np.array(pr_sp)

        pr_sp = (pr_sp - pr_sp.min()) / (pr_sp.max() - pr_sp.min() + 1e-8)

        ap_px_ls.append(average_precision_score(gt_px, pr_px))
        ap_sp_ls.append(average_precision_score(gt_sp, pr_sp))

    ap_mean_pixel = np.mean(ap_px_ls) if ap_px_ls else 0.0
    ap_mean_image = np.mean(ap_sp_ls) if ap_sp_ls else 0.0

    logging.getLogger(__name__).debug("------------------- end evaluating ---------------------")
    return ap_mean_pixel, ap_mean_image
