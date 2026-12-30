import numpy as np
import torch
import torch.nn as nn

from .pseudo_anomaly_generator import SimplePseudoAnomalyGenerator


class TextGuidedAnomalyGenerator(SimplePseudoAnomalyGenerator):
    """
    文本引导的伪异常生成器
    结合Flashback的思想，使用CLIP文本特征指导异常生成
    """

    def __init__(self, args, clip_model=None):
        super().__init__(args)
        self.clip_model = clip_model

        # Flashback风格的异常描述模板
        self.anomaly_templates = {
            "scratch": [
                "a {} with visible scratches on the surface",
                "a scratched and damaged {}",
                "a {} with deep scratch marks",
            ],
            "stain": [
                "a {} with dark stains",
                "a contaminated {} with spots",
                "a {} with oil stains",
            ],
            "deformation": [
                "a bent and deformed {}",
                "a {} with structural deformation",
                "a twisted and warped {}",
            ],
            "color": ["a {} with color fading", "a discolored {}", "a {} with uneven coloration"],
            "texture": [
                "a {} with rough texture defects",
                "a {} with surface irregularities",
                "a {} with textural anomalies",
            ],
        }

        # 材质-异常类型映射（来自Flashback的场景理解）
        self.material_anomaly_map = {
            "metal": ["scratch", "deformation", "color"],
            "plastic": ["scratch", "deformation", "stain"],
            "fabric": ["stain", "texture", "color"],
            "wood": ["scratch", "stain", "texture"],
            "ceramic": ["scratch", "stain", "color"],
        }

        # 文本特征到视觉参数的映射网络
        if clip_model is not None:
            self.text_to_params = nn.Sequential(
                nn.Linear(args.text_width, 256),
                nn.ReLU(),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, 64),  # 输出异常生成参数
            )

            # 异常强度预测器
            self.intensity_predictor = nn.Sequential(
                nn.Linear(args.text_width, 128),
                nn.ReLU(),
                nn.Linear(128, 1),
                nn.Sigmoid(),  # 输出0-1的强度值
            )

    def get_text_features(self, class_name, anomaly_type):
        """获取异常描述的文本特征"""
        if self.clip_model is None:
            return None

        # 随机选择一个模板
        templates = self.anomaly_templates.get(anomaly_type, self.anomaly_templates["texture"])
        description = np.random.choice(templates).format(class_name)

        # 编码文本
        from models.model_CLIP import tokenize

        text_tokens = tokenize([description]).to(next(self.clip_model.parameters()).device)
        with torch.no_grad():
            text_features = self.clip_model.encode_text(text_tokens)

        return text_features, description

    def infer_material(self, class_name):
        """推断材质类型"""
        # 简单的规则匹配
        metal_keywords = ["screw", "nut", "washer", "bracket"]
        plastic_keywords = ["bottle", "container", "tube"]
        fabric_keywords = ["carpet", "leather", "cloth"]
        wood_keywords = ["wood", "plank"]

        class_lower = class_name.lower()

        if any(keyword in class_lower for keyword in metal_keywords):
            return "metal"
        elif any(keyword in class_lower for keyword in plastic_keywords):
            return "plastic"
        elif any(keyword in class_lower for keyword in fabric_keywords):
            return "fabric"
        elif any(keyword in class_lower for keyword in wood_keywords):
            return "wood"
        else:
            return "ceramic"  # 默认

    def forward(self, images, class_names=None, anomaly_type=None):
        """
        文本引导的伪异常生成
        Args:
            images: [B, C, H, W] 正常图像
            class_names: 类别名称列表
            anomaly_type: 指定异常类型
        """
        B = images.shape[0]

        # 如果没有CLIP模型，退化到原始方法
        if self.clip_model is None or class_names is None:
            return super().forward(images, anomaly_type)

        anomaly_images_list = []
        masks_list = []
        info_list = []

        for i in range(B):
            img = images[i : i + 1]
            class_name = class_names[i] if isinstance(class_names, list) else class_names

            # 根据材质推断合适的异常类型
            if anomaly_type is None:
                material = self.infer_material(class_name)
                valid_anomalies = self.material_anomaly_map.get(material, ["texture"])
                selected_type = np.random.choice(valid_anomalies)
            else:
                selected_type = anomaly_type

            # 获取文本特征
            text_features, description = self.get_text_features(class_name, selected_type)

            # 使用文本特征调整生成参数
            if text_features is not None:
                # 预测异常强度
                intensity = self.intensity_predictor(text_features).item()

                # 调整强度范围
                self.intensity_range = (intensity * 0.3, intensity * 0.6)

            # 生成对应类型的异常
            if selected_type == "scratch":
                anomaly_img, mask = self.cutpaste_anomaly(img)
            elif selected_type == "texture":
                anomaly_img, mask = self.texture_anomaly(img)
            elif selected_type == "color":
                anomaly_img, mask = self.color_anomaly(img)
            elif selected_type == "deformation":
                anomaly_img, mask = self.structural_anomaly(img)
            else:  # stain or mixed
                anomaly_img, mask = self.mixed_anomaly(img)

            anomaly_images_list.append(anomaly_img)
            masks_list.append(mask)
            info_list.append(
                f"{selected_type}: {description if text_features is not None else 'visual-only'}"
            )

        # 拼接结果
        anomaly_images = torch.cat(anomaly_images_list, dim=0)
        masks = torch.cat(masks_list, dim=0)

        return anomaly_images, masks, info_list
