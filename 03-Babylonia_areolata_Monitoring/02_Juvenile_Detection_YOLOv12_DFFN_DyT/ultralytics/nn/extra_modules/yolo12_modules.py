# Ultralytics YOLO12 custom blocks
# This file contains only the DFFN and DynamicTanh variants required by the
# four retained YOLO12 detection configurations.
# The original A2C2f_DFFN/A2C2f_DYT implementations were adapted from the
# supplied Ultralytics-YOLO12 mixed framework. The project remains under
# the AGPL-3.0 license; see the repository LICENSE file.

import torch
import torch.nn as nn

from ultralytics.nn.modules.block import A2C2f, ABlock, C3k


class DynamicTanh(nn.Module):
    """Dynamic Tanh normalization used by the DyT variants."""

    def __init__(self, normalized_shape, channels_last=False, alpha_init_value=0.5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.alpha_init_value = alpha_init_value
        self.channels_last = channels_last
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init_value)
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        x = torch.tanh(self.alpha * x)
        if self.channels_last:
            return x * self.weight + self.bias
        return x * self.weight[:, None, None] + self.bias[:, None, None]

    def extra_repr(self):
        return (
            f"normalized_shape={self.normalized_shape}, "
            f"alpha_init_value={self.alpha_init_value}, channels_last={self.channels_last}"
        )


class FrequencyGate(nn.Module):
    """Frequency gate used by the Dual Frequency Aggregation FFN."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim),
        )

    def forward(self, x, height, width):
        batch, _, channels = x.shape
        x1, x2 = x.chunk(2, dim=-1)
        x2 = self.norm(x2).transpose(1, 2).contiguous()
        x2 = x2.view(batch, channels // 2, height, width)
        x2 = self.conv(x2).flatten(2).transpose(1, 2).contiguous()
        return x1 * x2


class DFFN(nn.Module):
    """Dual Frequency Aggregation Feed-Forward Network."""

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        if hidden_features % 2:
            raise ValueError(f"DFFN hidden_features must be even, got {hidden_features}.")
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.frequency_gate = FrequencyGate(hidden_features // 2)
        self.fc2 = nn.Linear(hidden_features // 2, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, height, width):
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.frequency_gate(x, height, width))
        return self.drop(self.fc2(x))


class ABlock_DFFN(ABlock):
    def __init__(self, dim, num_heads, mlp_ratio=1.2, area=1):
        super().__init__(dim, num_heads, mlp_ratio, area)
        self.mlp = DFFN(dim, int(dim * mlp_ratio))

    def forward(self, x):
        _, channels, height, width = x.size()
        x = x + self.attn(x)
        y = self.mlp(x.flatten(2).permute(0, 2, 1), height, width)
        y = y.permute(0, 2, 1).reshape(-1, channels, height, width).contiguous()
        return x + y


class A2C2f_DFFN(A2C2f):
    def __init__(
        self, c1, c2, n=1, a2=True, area=1, residual=False, mlp_ratio=2,
        e=0.5, g=1, shortcut=True
    ):
        super().__init__(c1, c2, n, a2, area, residual, mlp_ratio, e, g, shortcut)
        hidden_channels = int(c2 * e)
        if a2:
            assert hidden_channels % 32 == 0, "Dimension of ABlock must be a multiple of 32."
        self.m = nn.ModuleList(
            nn.Sequential(*(ABlock_DFFN(hidden_channels, hidden_channels // 32, mlp_ratio, area) for _ in range(2)))
            if a2 else C3k(hidden_channels, hidden_channels, 2, shortcut, g)
            for _ in range(n)
        )


class ABlock_DYT(ABlock):
    def __init__(self, dim, num_heads, mlp_ratio=1.2, area=1):
        super().__init__(dim, num_heads, mlp_ratio, area)
        self.dyt1 = DynamicTanh(normalized_shape=dim, channels_last=False)
        self.dyt2 = DynamicTanh(normalized_shape=dim, channels_last=False)

    def forward(self, x):
        x = x + self.attn(self.dyt1(x))
        return x + self.mlp(self.dyt2(x))


class A2C2f_DYT(A2C2f):
    def __init__(
        self, c1, c2, n=1, a2=True, area=1, residual=False, mlp_ratio=2,
        e=0.5, g=1, shortcut=True
    ):
        super().__init__(c1, c2, n, a2, area, residual, mlp_ratio, e, g, shortcut)
        hidden_channels = int(c2 * e)
        if a2:
            assert hidden_channels % 32 == 0, "Dimension of ABlock must be a multiple of 32."
        self.m = nn.ModuleList(
            nn.Sequential(*(ABlock_DYT(hidden_channels, hidden_channels // 32, mlp_ratio, area) for _ in range(2)))
            if a2 else C3k(hidden_channels, hidden_channels, 2, shortcut, g)
            for _ in range(n)
        )


class ABlock_DFFN_DYT(ABlock):
    def __init__(self, dim, num_heads, mlp_ratio=1.2, area=1):
        super().__init__(dim, num_heads, mlp_ratio, area)
        self.dyt1 = DynamicTanh(normalized_shape=dim, channels_last=False)
        self.dyt2 = DynamicTanh(normalized_shape=dim, channels_last=False)
        self.mlp = DFFN(dim, int(dim * mlp_ratio))

    def forward(self, x):
        _, channels, height, width = x.size()
        x = x + self.attn(self.dyt1(x))
        y = self.mlp(self.dyt2(x).flatten(2).permute(0, 2, 1), height, width)
        y = y.permute(0, 2, 1).reshape(-1, channels, height, width).contiguous()
        return x + y


class A2C2f_DFFN_DYT(A2C2f):
    def __init__(
        self, c1, c2, n=1, a2=True, area=1, residual=False, mlp_ratio=2,
        e=0.5, g=1, shortcut=True
    ):
        super().__init__(c1, c2, n, a2, area, residual, mlp_ratio, e, g, shortcut)
        hidden_channels = int(c2 * e)
        if a2:
            assert hidden_channels % 32 == 0, "Dimension of ABlock must be a multiple of 32."
        self.m = nn.ModuleList(
            nn.Sequential(*(ABlock_DFFN_DYT(hidden_channels, hidden_channels // 32, mlp_ratio, area) for _ in range(2)))
            if a2 else C3k(hidden_channels, hidden_channels, 2, shortcut, g)
            for _ in range(n)
        )


__all__ = ("A2C2f_DFFN", "A2C2f_DYT", "A2C2f_DFFN_DYT")
