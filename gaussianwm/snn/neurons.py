"""
脉冲神经元实现

包含 LIF (Leaky Integrate-and-Fire) 神经元和代理梯度函数。
从零实现，不依赖 spikingjelly 或 snntorch，保证研究代码的完全可控性。

LIF 动力学:
    τ_m * dv/dt = -(v - v_rest) + I(t)
    当 v >= v_threshold: 发放脉冲，v 重置为 v_reset

离散化形式:
    v[t] = v[t-1] + (1 / τ_m) * (-(v[t-1] - v_rest) + I[t])
    s[t] = Θ(v[t] - v_threshold)
    v[t] = v[t] * (1 - s[t]) + v_reset * s[t]  (hard reset)
"""

import torch
import torch.nn as nn
from typing import Optional


# ==============================================================================
# 代理梯度函数
# ==============================================================================

SURROGATE_ALPHA_DEFAULT = 2.0


class FastSigmoidSurrogate(torch.autograd.Function):
    """
    快速 Sigmoid 代理梯度

    前向: 阶跃函数 (发放 / 不发放)
    反向: fast sigmoid 导数 ∂σ(αx) / ∂x = α * σ(αx) * (1 - σ(αx))
    其中 σ(x) = 1 / (1 + exp(-x))
    """

    @staticmethod
    def forward(ctx, inputTensor: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.save_for_backward(inputTensor)
        ctx.alpha = alpha
        return (inputTensor >= 0).float()

    @staticmethod
    def backward(ctx, gradOutput: torch.Tensor) -> tuple:
        (inputTensor,) = ctx.saved_tensors
        alpha = ctx.alpha
        sigmoidOutput = torch.sigmoid(alpha * inputTensor)
        gradInput = gradOutput * alpha * sigmoidOutput * (1.0 - sigmoidOutput)
        return gradInput, None


def fastSigmoidSurrogate(x: torch.Tensor, alpha: float = SURROGATE_ALPHA_DEFAULT) -> torch.Tensor:
    """快速 Sigmoid 代理梯度的函数接口"""
    return FastSigmoidSurrogate.apply(x, alpha)


# ==============================================================================
# LIF 神经元
# ==============================================================================

class LIFNode(nn.Module):
    """
    Leaky Integrate-and-Fire 神经元层

    每个神经元维护一个膜电位 v，随输入累积，超过阈值时发放脉冲并重置。
    膜电位在时间步之间持续存在，天然形成时序记忆。

    Attributes:
        tau: 膜时间常数 (越大衰减越慢，记忆越长)
        v_threshold: 发放阈值
        v_reset: 重置电位 (hard reset 模式)
        v_rest: 静息电位
        alpha: 代理梯度的陡峭程度
        v: 当前膜电位 (跨时间步持续存在，调用 reset() 清零)
        spike: 最近一次前向的脉冲输出 (用于监控)
    """

    def __init__(
        self,
        tau: float = 2.0,
        v_threshold: float = 1.0,
        v_reset: float = 0.0,
        v_rest: float = 0.0,
        alpha: float = SURROGATE_ALPHA_DEFAULT,
    ) -> None:
        super().__init__()
        self.tau = tau
        self.v_threshold = v_threshold
        self.v_reset = v_reset
        self.v_rest = v_rest
        self.alpha = alpha

        self.register_buffer("v", torch.tensor(0.0))

    def reset(self) -> None:
        """重置膜电位为静息电位 (每次新序列开始时调用)"""
        self.v = torch.tensor(self.v_rest)

    def forward(self, inputCurrent: torch.Tensor) -> torch.Tensor:
        """
        单步前向传播

        Args:
            inputCurrent: [*shape] 输入电流，形状与待处理数据一致

        Returns:
            spike: [*shape] 脉冲输出 (0 或 1)
        """
        if self.v.dim() == 0:
            # 首次运行，初始化膜电位
            self.v = torch.full_like(inputCurrent, self.v_rest)

        # 泄漏积分: v = v + (1/τ) * (-(v - v_rest) + I)
        decayFactor = 1.0 / self.tau
        self.v = self.v + decayFactor * (-(self.v - self.v_rest) + inputCurrent)

        # 脉冲发放: s = Θ(v - v_threshold)，使用代理梯度
        spike = fastSigmoidSurrogate(self.v - self.v_threshold, self.alpha)

        # 硬重置: v = v * (1 - s) + v_reset * s
        self.v = self.v * (1.0 - spike) + self.v_reset * spike

        return spike

    def extra_repr(self) -> str:
        return (
            f"tau={self.tau}, v_threshold={self.v_threshold}, "
            f"v_reset={self.v_reset}, v_rest={self.v_rest}"
        )


class PLIFNode(nn.Module):
    """
    Parametric Leaky Integrate-and-Fire 神经元

    与 LIFNode 的区别: τ (膜时间常数) 是可学习的参数，让网络自动学习
    最优的衰减速率。

    Attributes:
        tau: 可学习的膜时间常数 (参数化确保 > 1.0)
        v_threshold: 发放阈值
        v_reset: 重置电位
        v_rest: 静息电位
    """

    def __init__(
        self,
        initTau: float = 2.0,
        v_threshold: float = 1.0,
        v_reset: float = 0.0,
        v_rest: float = 0.0,
        alpha: float = SURROGATE_ALPHA_DEFAULT,
    ) -> None:
        super().__init__()
        self.v_threshold = v_threshold
        self.v_reset = v_reset
        self.v_rest = v_rest
        self.alpha = alpha

        # τ 参数化: 存储 w，τ = 1 + exp(w)，保证 τ > 1
        initWeight = torch.tensor(initTau).log()
        self.weight = nn.Parameter(initWeight)

        self.register_buffer("v", torch.tensor(0.0))

    @property
    def tau(self) -> torch.Tensor:
        """τ = 1 + exp(w)，保证 τ > 1，即衰减因子 < 1"""
        return 1.0 + torch.exp(self.weight)

    def reset(self) -> None:
        self.v = torch.tensor(self.v_rest)

    def forward(self, inputCurrent: torch.Tensor) -> torch.Tensor:
        if self.v.dim() == 0:
            self.v = torch.full_like(inputCurrent, self.v_rest)

        decayFactor = 1.0 / self.tau
        self.v = self.v + decayFactor * (-(self.v - self.v_rest) + inputCurrent)

        spike = fastSigmoidSurrogate(self.v - self.v_threshold, self.alpha)
        self.v = self.v * (1.0 - spike) + self.v_reset * spike

        return spike

    def extra_repr(self) -> str:
        return (
            f"tau={self.tau.item():.2f}, v_threshold={self.v_threshold}, "
            f"v_reset={self.v_reset}"
        )
