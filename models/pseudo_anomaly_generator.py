import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimplePseudoAnomalyGenerator(nn.Module):
    """
    简化的伪异常生成器
    基于CutPaste和NSA的思想，但更轻量级
    """

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.image_size = args.image_size

        # 异常类型权重（可学习）
        self.anomaly_weights = nn.Parameter(torch.ones(5) / 5)  # 5种异常类型

        # 异常强度控制
        self.intensity_range = (0.1, 0.5)  # 轻度到中度异常

        # Perlin噪声参数
        self.noise_res = 16  # 噪声分辨率
        self.noise_scales = [0.5, 1.0, 2.0]  # 多尺度噪声

    def generate_perlin_noise(self, shape, res, device):
        """生成Perlin噪声用于自然的异常模式"""

        def fade(t):
            return t * t * t * (t * (t * 6 - 15) + 10)

        # 简化的Perlin噪声实现
        B, C, H, W = shape
        grid_size = res

        # 生成随机梯度
        angles = torch.rand(B, grid_size, grid_size, device=device) * 2 * np.pi
        gradients = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)

        # 插值到原始尺寸
        noise = F.interpolate(
            gradients.permute(0, 3, 1, 2), size=(H, W), mode="bicubic", align_corners=True
        )

        # 归一化到[0, 1]
        noise = (noise + 1) / 2
        return noise[:, 0:1]  # 返回单通道

    def cutpaste_anomaly(self, images):
        """CutPaste风格的异常生成"""
        B, C, H, W = images.shape
        anomaly_images = images.clone()
        masks = torch.zeros(B, 1, H, W, device=images.device)

        for i in range(B):
            # 随机选择源区域
            cut_w = torch.randint(W // 8, W // 4, (1,)).item()
            cut_h = torch.randint(H // 8, H // 4, (1,)).item()

            # 源位置
            src_x = torch.randint(0, W - cut_w, (1,)).item()
            src_y = torch.randint(0, H - cut_h, (1,)).item()

            # 目标位置（确保有重叠）
            dst_x = torch.randint(
                max(0, src_x - cut_w // 2), min(W - cut_w, src_x + cut_w // 2), (1,)
            ).item()
            dst_y = torch.randint(
                max(0, src_y - cut_h // 2), min(H - cut_h, src_y + cut_h // 2), (1,)
            ).item()

            # 裁剪和粘贴
            patch = images[i, :, src_y : src_y + cut_h, src_x : src_x + cut_w].clone()

            # 随机变换patch（颜色抖动、旋转等）
            if torch.rand(1) > 0.5:
                # 颜色抖动
                patch = patch * (0.7 + 0.6 * torch.rand(1, device=patch.device))

            # 粘贴
            anomaly_images[i, :, dst_y : dst_y + cut_h, dst_x : dst_x + cut_w] = patch
            masks[i, 0, dst_y : dst_y + cut_h, dst_x : dst_x + cut_w] = 1

        return anomaly_images, masks

    def texture_anomaly(self, images):
        """基于纹理的异常生成"""
        B, C, H, W = images.shape
        device = images.device

        # 生成多尺度Perlin噪声
        noise_maps = []
        for scale in self.noise_scales:
            noise = self.generate_perlin_noise((B, 1, H, W), int(self.noise_res * scale), device)
            noise_maps.append(noise)

        # 组合多尺度噪声
        combined_noise = sum(noise_maps) / len(noise_maps)

        # 生成异常mask（阈值化）
        threshold = torch.rand(B, 1, 1, 1, device=device) * 0.3 + 0.5
        masks = (combined_noise > threshold).float()

        # 应用高斯模糊使边缘平滑
        masks = F.avg_pool2d(masks, 3, 1, 1)

        # 生成纹理异常
        intensity = torch.rand(B, 1, 1, 1, device=device) * 0.3 + 0.1
        texture_noise = torch.randn_like(images) * intensity

        anomaly_images = images + texture_noise * masks
        anomaly_images = torch.clamp(anomaly_images, 0, 1)

        return anomaly_images, masks

    def color_anomaly(self, images):
        """颜色异常生成"""
        B, C, H, W = images.shape
        device = images.device

        # 生成颜色偏移区域
        noise = self.generate_perlin_noise((B, 1, H, W), self.noise_res, device)
        masks = (noise > 0.6).float()

        # 平滑mask
        masks = F.avg_pool2d(masks, 5, 1, 2)

        # 随机颜色偏移
        color_shift = torch.randn(B, C, 1, 1, device=device) * 0.2

        anomaly_images = images.clone()
        anomaly_images = anomaly_images + color_shift * masks
        anomaly_images = torch.clamp(anomaly_images, 0, 1)

        return anomaly_images, masks

    def structural_anomaly(self, images):
        """结构异常（轻微形变）"""
        B, C, H, W = images.shape
        device = images.device

        # 生成形变场
        flow_x = self.generate_perlin_noise((B, 1, H, W), 8, device) - 0.5
        flow_y = self.generate_perlin_noise((B, 1, H, W), 8, device) - 0.5

        # 控制形变强度
        max_displacement = 10  # 像素
        flow_x = flow_x * max_displacement * 2
        flow_y = flow_y * max_displacement * 2

        # 生成网格
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=device), torch.linspace(-1, 1, W, device=device)
        )
        grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0).repeat(B, 1, 1, 1)

        # 应用形变
        grid[:, 0] += flow_x[:, 0] * 2 / W
        grid[:, 1] += flow_y[:, 0] * 2 / H
        grid = grid.permute(0, 2, 3, 1)

        anomaly_images = F.grid_sample(images, grid, align_corners=True)

        # 生成mask（形变较大的区域）
        displacement = torch.sqrt(flow_x**2 + flow_y**2)
        masks = (displacement > displacement.mean()).float()

        return anomaly_images, masks

    def mixed_anomaly(self, images):
        """混合多种异常类型"""
        B = images.shape[0]

        anomaly_images = images.clone()
        masks = torch.zeros_like(images[:, 0:1])

        # 随机选择2-3种异常类型组合
        for i in range(B):
            num_anomalies = torch.randint(2, 4, (1,)).item()
            anomaly_types = torch.randperm(4)[:num_anomalies]

            img = images[i : i + 1]
            mask = masks[i : i + 1]

            for atype in anomaly_types:
                if atype == 0:
                    img, m = self.cutpaste_anomaly(img)
                elif atype == 1:
                    img, m = self.texture_anomaly(img)
                elif atype == 2:
                    img, m = self.color_anomaly(img)
                else:
                    img, m = self.structural_anomaly(img)

                mask = torch.maximum(mask, m)

            anomaly_images[i] = img[0]
            masks[i] = mask[0]

        return anomaly_images, masks

    def forward(self, images, anomaly_type=None):
        """
        生成伪异常
        Args:
            images: [B, C, H, W] 正常图像
            anomaly_type: 指定异常类型，None表示随机
        Returns:
            anomaly_images: 异常图像
            masks: 异常区域mask
            anomaly_info: 异常类型信息
        """
        if anomaly_type is None:
            # 根据学习的权重随机选择
            weights = F.softmax(self.anomaly_weights, dim=0)
            anomaly_type = torch.multinomial(weights, 1).item()

        if anomaly_type == 0:
            anomaly_images, masks = self.cutpaste_anomaly(images)
            info = "cutpaste"
        elif anomaly_type == 1:
            anomaly_images, masks = self.texture_anomaly(images)
            info = "texture"
        elif anomaly_type == 2:
            anomaly_images, masks = self.color_anomaly(images)
            info = "color"
        elif anomaly_type == 3:
            anomaly_images, masks = self.structural_anomaly(images)
            info = "structural"
        else:
            anomaly_images, masks = self.mixed_anomaly(images)
            info = "mixed"

        return anomaly_images, masks, info
