"""
脉冲神经网络 (Spiking Neural Network) 模块

提供 SNN 时序编码器，与 DiT 扩散模型协同完成世界模型预测。

SNN 负责将多帧上下文 latent 编码为富含时序动态的特征图，
DiT 负责基于该特征进行扩散去噪生成未来帧。

核心组件:
- LIFNode: Leaky Integrate-and-Fire 神经元 (从零实现)
- PLIFNode: 可学习时间常数的 Parametric LIF
- SNNTemporalEncoder: 与 DiT 配套的 SNN 时序编码器
- SNNWorldModelConfig: 编码器配置
"""

from gaussianwm.snn.neurons import LIFNode, PLIFNode, fastSigmoidSurrogate
from gaussianwm.snn.snn_world_model import (
    SNNTemporalEncoder,
    SNNWorldModelConfig,
    createSNNContextEncoder,
)

__all__ = [
    "LIFNode",
    "PLIFNode",
    "fastSigmoidSurrogate",
    "SNNTemporalEncoder",
    "SNNWorldModelConfig",
    "createSNNContextEncoder",
]
