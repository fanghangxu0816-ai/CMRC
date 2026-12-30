import logging

# models/freq_resgate_advanced.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class FrequencyGate(nn.Module):
    """高效的频域门控模块"""

    def __init__(self, d_model, num_frequencies=None):
        super().__init__()
        self.d_model = d_model

        if num_frequencies is None:
            num_frequencies = d_model // 2 + 1

        self.num_frequencies = num_frequencies

        # 简化的频域门控网络
        self.freq_gate = nn.Sequential(
            nn.Linear(num_frequencies, d_model // 8),  # 减少隐藏层大小
            nn.GELU(),
            nn.Linear(d_model // 8, num_frequencies),
            nn.Sigmoid(),
        )

        # self.freq_weights = nn.Parameter(torch.ones(num_frequencies) * 0.8)
        self.freq_weights = nn.Parameter(torch.ones(num_frequencies))
        # 数值稳定性参数
        self.eps = 1e-6

        # 性能优化：减少检查频率
        self.training_steps = 0

    def forward(self, x):
        """
        高效的频域门控处理
        Args:
            x: [B, L, D] 输入序列
        Returns:
            gated_x: [B, L, D] 门控后的序列
            freq_weights: [B, num_freq] 频域权重
        """
        B, L, D = x.shape
        self.training_steps += 1

        # 数值检查
        if self.training and self.training_steps < 10 and torch.isnan(x).any():
            logging.getLogger(__name__).debug("Warning: Input NaN detected, using clipped input")
            x = torch.clamp(x, -10, 10)

        # 高效的频域变换 - 只处理时间维度
        try:
            x_freq = torch.fft.rfft(x, dim=1, norm="ortho")

            freq_magnitude = torch.abs(x_freq) + self.eps
            freq_phase = torch.angle(x_freq)

        except RuntimeError as error:
            raise RuntimeError("SRC forward FFT failed") from error

        # 快速频谱计算 - 只对幅度操作
        freq_spectrum = freq_magnitude.mean(dim=-1)  # [B, L//2+1]

        # 维度匹配
        if freq_spectrum.size(1) != self.num_frequencies:
            if freq_spectrum.size(1) > self.num_frequencies:
                freq_spectrum = freq_spectrum[:, : self.num_frequencies]
            else:
                pad_size = self.num_frequencies - freq_spectrum.size(1)
                freq_spectrum = F.pad(freq_spectrum, (0, pad_size), mode="replicate")

        # 门控权重生成
        gate_weights = self.freq_gate(freq_spectrum.clamp(self.eps, 10.0))
        adaptive_weights = gate_weights * torch.clamp(self.freq_weights, 0.1, 2.0)
        # 简单的数值检查
        if self.training and torch.rand(1) < 0.01:  # 1%概率打印
            logging.getLogger(__name__).debug(
                f"FreqGate: weights范围[{adaptive_weights.min():.3f}, {adaptive_weights.max():.3f}]"
            )
        # 权重维度调整
        if adaptive_weights.size(1) != freq_magnitude.size(1):
            if adaptive_weights.size(1) > freq_magnitude.size(1):
                adaptive_weights = adaptive_weights[:, : freq_magnitude.size(1)]
            else:
                pad_size = freq_magnitude.size(1) - adaptive_weights.size(1)
                adaptive_weights = F.pad(adaptive_weights, (0, pad_size), value=1.0)

        # 只对幅度加权，保持相位不变
        gated_magnitude = freq_magnitude * adaptive_weights.unsqueeze(-1)

        # 重新组合幅度和相位
        gated_freq = gated_magnitude * torch.exp(1j * freq_phase)

        # 逆变换
        try:
            gated_x = torch.fft.irfft(gated_freq, n=L, dim=1, norm="ortho")
        except RuntimeError as error:
            raise RuntimeError("SRC inverse FFT failed") from error

        # 输出保护
        if self.training and self.training_steps < 10:
            gated_x = torch.clamp(gated_x, -20, 20)

        return gated_x, adaptive_weights[:, : self.num_frequencies]


class FastMambaBlock(nn.Module):
    """高效的简化Mamba块"""

    def __init__(self, d_model, d_state=8, expand_factor=1.5):  # 减少状态维度和扩展因子
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(d_model * expand_factor)

        # 合并的投影层
        self.input_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # 轻量级卷积
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, 3, padding=1, groups=self.d_inner)

        # 简化的SSM参数
        self.ssm_proj = nn.Linear(self.d_inner, d_state * 3, bias=False)  # A, B, dt合并

        # 输出投影
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # 高效的激活和归一化
        self.act = nn.SiLU()
        self.norm = nn.LayerNorm(d_model)

        # 初始化
        self._init_weights()

    def _init_weights(self):
        """轻量级初始化"""
        nn.init.xavier_uniform_(self.input_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.ssm_proj.weight, gain=0.1)
        nn.init.xavier_uniform_(self.conv1d.weight, gain=0.5)

    def forward(self, x):
        """
        高效的前向传播
        Args:
            x: [B, L, D]
        Returns:
            out: [B, L, D]
        """
        B, L, D = x.shape
        residual = x

        # LayerNorm
        x = self.norm(x)

        # 合并的输入投影
        x_proj = self.input_proj(x)  # [B, L, 2*d_inner]
        x, gate = x_proj.chunk(2, dim=-1)

        # 高效的卷积 - batch操作
        x_conv = rearrange(x, "b l d -> b d l")
        x_conv = self.conv1d(x_conv)
        x = rearrange(x_conv, "b d l -> b l d")

        x = self.act(x)

        # 简化的SSM - 避免逐步计算
        ssm_params = self.ssm_proj(x)  # [B, L, 3*d_state]
        A, B, dt = ssm_params.chunk(3, dim=-1)

        # 数值稳定化
        dt = F.softplus(dt).clamp(1e-4, 1.0)
        A = torch.tanh(A)  # 限制在[-1,1]
        B = torch.tanh(B)

        # 高效的状态空间近似 - 使用卷积近似
        # 这避免了expensive的顺序计算
        h_approx = torch.cumsum(
            dt * (A * x.mean(-1, keepdim=True).expand(-1, -1, self.d_state) + B), dim=1
        )

        # 简化的输出映射
        y = h_approx.mean(-1, keepdim=True).expand(-1, -1, self.d_inner)

        # 门控
        y = y * self.act(gate)

        # 输出投影
        out = self.out_proj(y)

        # 残差连接
        out = out + residual

        return out


class FreqResGate(nn.Module):
    """高效的完整Freq-ResGate模块"""

    def __init__(self, d_model, d_state=8, num_layers=2, dropout=0.05):  # 减少层数和dropout
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers

        # 频域门控
        self.freq_gate = FrequencyGate(d_model)

        # 减少Mamba层数
        self.mamba_layers = nn.ModuleList(
            [FastMambaBlock(d_model, d_state) for _ in range(num_layers)]
        )

        # 简化的残差权重
        self.residual_weight = nn.Parameter(torch.tensor(0.5))

        # 轻量级输出门控
        self.output_gate = nn.Sequential(
            nn.Linear(d_model, d_model // 8),
            nn.GELU(),
            nn.Linear(d_model // 8, d_model),
            nn.Sigmoid(),
        )

        # 最终归一化
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        """
        高效的前向传播
        Args:
            x: [B, L, D] 输入特征
        Returns:
            output: [B, L, D] 处理后的特征
            freq_weights: 频域权重
        """
        residual = x

        # 1. 频域门控预处理
        freq_filtered, freq_weights = self.freq_gate(x)

        # 2. 高效的Mamba层处理
        mamba_out = freq_filtered
        for layer in self.mamba_layers:
            mamba_out = layer(mamba_out)

        # 3. 轻量级输出门控
        gate = self.output_gate(mamba_out)
        gated_out = mamba_out * gate

        # 4. 学习的残差连接
        alpha = torch.sigmoid(self.residual_weight)
        output = alpha * gated_out + (1 - alpha) * residual

        # 5. 最终归一化
        output = self.final_norm(output)

        return output, freq_weights


class MultiScaleFreqResGate(nn.Module):
    """高效的多尺度Freq-ResGate适配器"""

    def __init__(self, dims_list, d_state=8, num_layers=2):
        super().__init__()
        self.dims_list = dims_list

        # 为每个尺度创建高效的Freq-ResGate
        self.freq_resgates = nn.ModuleList(
            [FreqResGate(dim, d_state, num_layers) for dim in dims_list]
        )

        # 兼容旧命名
        self.mambas = self.freq_resgates
        self.freq_modules = self.freq_resgates

    def forward(self, features_list):
        """
        高效的多尺度处理
        Args:
            features_list: List of [B, L, D] tensors
        Returns:
            outputs: List of processed features
            freq_weights_list: List of frequency weights
        """
        outputs = []
        freq_weights_list = []

        # 并行处理多个尺度
        for feat, freq_resgate in zip(features_list, self.freq_resgates):
            out, freq_weights = freq_resgate(feat)
            outputs.append(out)
            freq_weights_list.append(freq_weights)

        return outputs, freq_weights_list


# 高效的处理函数
