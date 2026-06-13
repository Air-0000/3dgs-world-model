"""
脉冲时序编码器 (SNN Temporal Encoder)

与 DiT 深度融合: SNN 不仅替代 channel 拼接提供空间特征图，
还为 DiT 每一层产出专属的时序条件向量，注入 adaLN 调制信号。

架构:
    Context Latents [B, T, C, H, W]  +  Actions [B, T, A]
                        |
        ┌───────────────▼────────────────┐
        │  动作嵌入 (MLP → FiLM)          │
        │  每帧编码后调制脉冲特征          │
        └───────────────┬────────────────┘
                        |
        ┌───────────────▼────────────────┐
        │  脉冲编码器 (逐帧)              │
        │  Conv → BN → LIF               │
        │  膜电位跨帧持续 (时序记忆)      │
        └───────────────┬────────────────┘
                        |
        ┌───────────────▼────────────────┐
        │  时序脉冲残差块 × N             │
        │  SpikingResBlock 深化时序       │
        └───────────────┬───────┬────────┘
                        |       |
              空间特征图       全局池化 + MLP
              [B, T*C, H, W]   → 逐层条件向量
                        |       [B, depth, hidden_dim]
                        ↓               ↓
                  DiT 输入拼接    DiT 每层 adaLN 调制
                  (替换 concat)   (深度注入时序信号)

核心创新:
SNN 产生两路输出同时影响 DiT:
1. 空间特征图 → 替代原始 channel 拼接，作为 DiT patch embed 的输入
2. 逐层条件向量 → 注入每层 adaLN 调制，让 SNN 时序特征影响 attention 和 MLP 的行为

这实现了 SNN 与 DiT 的深度融合：SNN 的时序理解不仅影响"看什么"（输入层），
还影响"怎么处理"（每一层的 shift/scale/gate 调制参数）。
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from gaussianwm.snn.neurons import LIFNode, PLIFNode


# ==============================================================================
# 配置
# ==============================================================================

@dataclass
class SNNWorldModelConfig:
    """SNN 时序编码器配置 (与 DiT 深度融合版)"""
    latent_channels: int = 256
    action_dim: int = 10
    context_length: int = 2
    hidden_channels: int = 256
    encoder_depth: int = 1
    temporal_depth: int = 2
    tau_initial: float = 2.0
    v_threshold: float = 1.0
    v_reset: float = 0.0
    v_rest: float = 0.0
    use_plif: bool = False
    action_embed_dim: int = 64
    use_batch_norm: bool = True
    surrogate_alpha: float = 2.0
    # 深度注入参数
    dit_depth: int = 12                   # DiT 层数 (对齐 DiT config 的 depth)
    dit_hidden_size: int = 384            # DiT hidden_size (对齐 DiT config)
    layer_cond_dim: int = 128             # 每层条件向量的维度


# ==============================================================================
# 基础构建块
# ==============================================================================

class SpikingConvBlock(nn.Module):
    """脉冲卷积块: Conv2d → BatchNorm → LIF"""

    def __init__(
        self,
        inChannels: int,
        outChannels: int,
        kernelSize: int = 3,
        stride: int = 1,
        padding: int = 1,
        tau: float = 2.0,
        vThreshold: float = 1.0,
        vReset: float = 0.0,
        useBN: bool = True,
        usePLIF: bool = False,
        alpha: float = 2.0,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(inChannels, outChannels, kernelSize, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(outChannels) if useBN else nn.Identity()

        if usePLIF:
            self.lif = PLIFNode(initTau=tau, v_threshold=vThreshold, v_reset=vReset, alpha=alpha)
        else:
            self.lif = LIFNode(tau=tau, v_threshold=vThreshold, v_reset=vReset, alpha=alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lif(self.bn(self.conv(x)))

    def reset(self) -> None:
        self.lif.reset()


class SpikingResBlock(nn.Module):
    """脉冲残差块: SpikingConvBlock × 2 + 残差"""

    def __init__(
        self,
        channels: int,
        tau: float = 2.0,
        vThreshold: float = 1.0,
        vReset: float = 0.0,
        useBN: bool = True,
        usePLIF: bool = False,
        alpha: float = 2.0,
    ) -> None:
        super().__init__()
        self.block1 = SpikingConvBlock(
            channels, channels, tau=tau, vThreshold=vThreshold, vReset=vReset,
            useBN=useBN, usePLIF=usePLIF, alpha=alpha
        )
        self.block2 = SpikingConvBlock(
            channels, channels, tau=tau, vThreshold=vThreshold, vReset=vReset,
            useBN=useBN, usePLIF=usePLIF, alpha=alpha
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block2(self.block1(x))

    def reset(self) -> None:
        self.block1.reset()
        self.block2.reset()


class ActionFusion(nn.Module):
    """FiLM 动作条件融合 — 适合 SNN 的调制方式"""

    def __init__(self, actionDim: int, channelDim: int, embedDim: int = 64) -> None:
        super().__init__()
        self.actionEmbed = nn.Sequential(
            nn.Linear(actionDim, embedDim),
            nn.SiLU(),
            nn.Linear(embedDim, embedDim),
            nn.SiLU(),
            nn.Linear(embedDim, channelDim * 2),
        )

    def forward(self, feature: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        modulation = self.actionEmbed(action)
        gamma, beta = modulation.chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return gamma * feature + beta


# ==============================================================================
# 逐层条件生成器
# ==============================================================================

class LayerConditionGenerator(nn.Module):
    """
    从 SNN 最终状态生成 DiT 每一层的专属条件向量。

    原理: 不同深度的 DiT Block 处理不同抽象层次的特征——
    浅层关注局部纹理，深层关注全局语义。SNN 产生的时序信息
    对每层的影响也应该不同。因此为每层学习独立的投影。

    输入: 最后帧编码后的空间特征 [B, hidden, H, W]
    输出: [B, depth, dit_hidden_size] 每层的条件注入向量
    """

    def __init__(
        self,
        featureChannels: int,
        ditDepth: int,
        ditHiddenSize: int,
        internalDim: int = 128,
    ) -> None:
        super().__init__()
        self.ditDepth = ditDepth
        self.ditHiddenSize = ditHiddenSize

        # 空间池化 + 共享编码
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.sharedEncoder = nn.Sequential(
            nn.Linear(featureChannels, internalDim),
            nn.SiLU(),
            nn.Linear(internalDim, internalDim),
            nn.SiLU(),
        )

        # 每层独立投影 (层数通常不多，ModuleList 更清晰)
        self.layerProjections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(internalDim, internalDim),
                nn.SiLU(),
                nn.Linear(internalDim, ditHiddenSize),
            )
            for _ in range(ditDepth)
        ])

    def forward(self, spatialFeatures: torch.Tensor) -> torch.Tensor:
        """
        Args:
            spatialFeatures: [B, hidden, H, W] SNN 最终空间特征
        Returns:
            layerConditions: [B, depth, dit_hidden_size] 逐层条件向量
        """
        B = spatialFeatures.shape[0]

        # 全局空间池化 → 聚合时序状态
        pooled = self.pool(spatialFeatures).flatten(1)        # [B, hidden]

        # 共享编码
        shared = self.sharedEncoder(pooled)                    # [B, internal_dim]

        # 逐层独立投影
        layerConds = []
        for projection in self.layerProjections:
            layerCond = projection(shared)                     # [B, dit_hidden_size]
            layerConds.append(layerCond)

        return torch.stack(layerConds, dim=1)                  # [B, depth, dit_hidden_size]


# ==============================================================================
# SNN 时序编码器 (深度融合版)
# ==============================================================================

class SNNTemporalEncoder(nn.Module):
    """
    SNN 时序编码器 — DiT 深度融合版

    产出两路信号同时影响 DiT:
    1. 空间特征图 [B, T*C, H, W] → 替代原始 channel 拼接，喂给 DiT patch embed
    2. 逐层条件向量 [B, depth, hidden_size] → 注入每层 DiT Block 的 adaLN 调制

    使用方式:
        encoder = SNNTemporalEncoder(config)
        encoder.reset()
        spatialFeatures, layerConditions, monitor = encoder(latents, actions)
        # spatialFeatures 替代 denoiser 中的 prev_obs
        # layerConditions 传给 DiT.forward(snn_cond=...)
    """

    def __init__(self, cfg: SNNWorldModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.contextLength = cfg.context_length

        # 脉冲编码器: latent → hidden
        self.encoder = SpikingConvBlock(
            inChannels=cfg.latent_channels,
            outChannels=cfg.hidden_channels,
            tau=cfg.tau_initial,
            vThreshold=cfg.v_threshold,
            vReset=cfg.v_reset,
            useBN=cfg.use_batch_norm,
            usePLIF=cfg.use_plif,
            alpha=cfg.surrogate_alpha,
        )

        # 动作融合
        self.actionFusion = ActionFusion(cfg.action_dim, cfg.hidden_channels, cfg.action_embed_dim)

        # 时序残差块
        self.temporalBlocks = nn.ModuleList([
            SpikingResBlock(
                cfg.hidden_channels,
                tau=cfg.tau_initial,
                vThreshold=cfg.v_threshold,
                vReset=cfg.v_reset,
                useBN=cfg.use_batch_norm,
                usePLIF=cfg.use_plif,
                alpha=cfg.surrogate_alpha,
            )
            for _ in range(cfg.temporal_depth)
        ])

        # 输出投影: hidden → T * C (空间特征图，对齐 DiT in_channels)
        self.outputChannels = cfg.context_length * cfg.latent_channels
        self.outputProjection = nn.Sequential(
            SpikingConvBlock(
                inChannels=cfg.hidden_channels,
                outChannels=cfg.hidden_channels,
                tau=cfg.tau_initial,
                vThreshold=cfg.v_threshold,
                vReset=cfg.v_reset,
                useBN=cfg.use_batch_norm,
                usePLIF=cfg.use_plif,
                alpha=cfg.surrogate_alpha,
            ),
            nn.Conv2d(cfg.hidden_channels, self.outputChannels, 3, 1, 1),
        )

        # 逐层条件生成器 (深度注入)
        self.layerCondGenerator = LayerConditionGenerator(
            featureChannels=cfg.hidden_channels,
            ditDepth=cfg.dit_depth,
            ditHiddenSize=cfg.dit_hidden_size,
            internalDim=cfg.layer_cond_dim,
        )

    def _resetAllNeurons(self) -> None:
        for module in self.modules():
            if isinstance(module, (LIFNode, PLIFNode)):
                module.reset()

    def reset(self) -> None:
        self._resetAllNeurons()

    def getSpikeRates(self) -> dict:
        rates = {}
        for name, module in self.named_modules():
            if isinstance(module, (LIFNode, PLIFNode)) and module.v.dim() > 0:
                spikeRate = module.v.gt(module.v_threshold).float().mean().item()
                rates[name] = spikeRate
        return rates

    def forward(
        self,
        contextLatents: torch.Tensor,
        contextActions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """
        Args:
            contextLatents: [B, T, C, H, W]
            contextActions: [B, T, A]

        Returns:
            spatialFeatures: [B, T*C, H, W]  空间特征图 (替代原始 channel 拼接)
            layerConditions: [B, depth, hidden_size] 逐层条件向量 (注入 DiT adaLN)
            monitor: dict  监控指标
        """
        B, T, C, H, W = contextLatents.shape
        assert T == self.contextLength, (
            f"Expected {self.contextLength} context frames, got {T}"
        )

        # 逐帧编码
        for frameIndex in range(T):
            frameLatent = contextLatents[:, frameIndex]
            frameAction = contextActions[:, frameIndex]

            encoded = self.encoder(frameLatent)
            fused = self.actionFusion(encoded, frameAction)

            for temporalBlock in self.temporalBlocks:
                fused = temporalBlock(fused)

            lastOutput = fused

        # 空间特征图
        spatialFeatures = self.outputProjection(lastOutput)       # [B, T*C, H, W]

        # 逐层条件向量 — 从 SNN 最终状态提取
        layerConditions = self.layerCondGenerator(lastOutput)     # [B, depth, dit_hidden_size]

        monitor = self.getSpikeRates()

        return spatialFeatures, layerConditions, monitor


# ==============================================================================
# 工厂函数
# ==============================================================================

def createSNNContextEncoder(
    latentChannels: int,
    actionDim: int,
    contextLength: int,
    ditDepth: int,
    ditHiddenSize: int,
    hiddenChannels: int = 256,
    temporalDepth: int = 2,
    tau: float = 2.0,
    vThreshold: float = 1.0,
    usePLIF: bool = False,
) -> SNNTemporalEncoder:
    config = SNNWorldModelConfig(
        latent_channels=latentChannels,
        action_dim=actionDim,
        context_length=contextLength,
        hidden_channels=hiddenChannels,
        temporal_depth=temporalDepth,
        tau_initial=tau,
        v_threshold=vThreshold,
        dit_depth=ditDepth,
        dit_hidden_size=ditHiddenSize,
    )
    return SNNTemporalEncoder(config)
