import torch.nn as nn


class HierarchicalVisionTextAlignment(nn.Module):
    """
    Hierarchical cross-attention module for fine-grained vision-text alignment.
    Query: text embeddings (C_text)
    Key/Value: patch-level image features (C_vis), will be projected to C_text.
    """

    def __init__(self, embed_dim, vision_dim, num_heads=8, dropout=0.1):
        super(HierarchicalVisionTextAlignment, self).__init__()
        # 投影视觉特征维度 -> 文本嵌入维度
        self.image_proj = nn.Linear(vision_dim, embed_dim)
        # Multi-head cross-attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4), nn.GELU(), nn.Linear(embed_dim * 4, embed_dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, text_embed, image_features):
        """
        text_embed: Tensor (B, T, C_text)
        image_features: Tensor (B, N, C_vis)
        """
        # 如果视觉特征维度不等于文本维度，就先投影
        if image_features.shape[-1] != text_embed.shape[-1]:
            image_features = self.image_proj(image_features)  # (B, N, C_text)

        # cross-attention: text as Query, image as Key/Value
        attn_out, _ = self.cross_attn(query=text_embed, key=image_features, value=image_features)
        # 残差 + LayerNorm
        text_res = self.layer_norm(text_embed + self.dropout(attn_out))
        # Feed-forward + 残差
        ffn_out = self.ffn(text_res)
        aligned = self.layer_norm(text_res + self.dropout(ffn_out))
        return aligned
