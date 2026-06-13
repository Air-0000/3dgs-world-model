from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from .models import DiT, InnerModelConfig
from typing import Tuple, Dict, Any


def add_dims(input: Tensor, n: int) -> Tensor:
    return input.reshape(input.shape + (1,) * (n - input.ndim))


@dataclass
class Conditioners:
    c_in: Tensor
    c_out: Tensor
    c_skip: Tensor
    c_noise: Tensor
    c_noise_cond: Tensor


@dataclass
class SigmaDistributionConfig:
    loc: float
    scale: float
    sigma_min: float
    sigma_max: float


@dataclass
class DenoiserConfig:
    inner_model: InnerModelConfig
    sigma_data: float
    sigma_offset_noise: float
    noise_previous_obs: bool
    upsampling_factor: Optional[int] = None
    use_snn: bool = False
    snn_config: Optional[Dict[str, Any]] = None


class Denoiser(nn.Module):
    def __init__(self, cfg: DenoiserConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.is_upsampler = cfg.upsampling_factor is not None
        self.useSnn = cfg.use_snn

        # DiT 的 in_channels 计算:
        # 原始: (context_length + 1) * img_channels → 上下文帧拼接 + 噪声帧
        # SNN: context_length * img_channels + img_channels → SNN 编码 + 噪声帧
        # 两种情况下总通道数相同，DiT 结构不变
        ditInChannels = cfg.inner_model.in_channels * (cfg.inner_model.context_length + 1)

        cfg.inner_model.is_upsampler = self.is_upsampler

        # SNN 条件向量维度: 需要与 DiT hidden_size 一致才能注入 adaLN
        snn_cond_dim = cfg.inner_model.hidden_size if self.useSnn else 0
        self.inner_model = DiT(
            input_size=cfg.inner_model.input_size,
            patch_size=cfg.inner_model.patch_size,
            in_channels=ditInChannels,
            action_dim=cfg.inner_model.action_dim,
            hidden_size=cfg.inner_model.hidden_size,
            depth=cfg.inner_model.depth,
            num_heads=cfg.inner_model.num_heads,
            mlp_ratio=cfg.inner_model.mlp_ratio,
            class_dropout_prob=cfg.inner_model.class_dropout_prob,
            learn_sigma=cfg.inner_model.learn_sigma,
            context_length=cfg.inner_model.context_length,
            snn_cond_dim=snn_cond_dim,
        )
        self.sample_sigma_training = None

        # SNN 时序编码器 (可选)
        self.snnEncoder = None
        if self.useSnn:
            from gaussianwm.snn.snn_world_model import SNNTemporalEncoder, SNNWorldModelConfig

            snnCfg = cfg.snn_config or {}
            self.snnContextLength = cfg.inner_model.context_length

            snnModelCfg = SNNWorldModelConfig(
                latent_channels=snnCfg.get("latent_channels", cfg.inner_model.in_channels),
                action_dim=cfg.inner_model.action_dim,
                context_length=self.snnContextLength,
                hidden_channels=snnCfg.get("hidden_channels", 256),
                encoder_depth=snnCfg.get("encoder_depth", 1),
                temporal_depth=snnCfg.get("temporal_depth", 2),
                tau_initial=snnCfg.get("tau_initial", 2.0),
                v_threshold=snnCfg.get("v_threshold", 1.0),
                v_reset=snnCfg.get("v_reset", 0.0),
                v_rest=snnCfg.get("v_rest", 0.0),
                use_plif=snnCfg.get("use_plif", False),
                action_embed_dim=snnCfg.get("action_embed_dim", 64),
                use_batch_norm=snnCfg.get("use_batch_norm", True),
                surrogate_alpha=snnCfg.get("surrogate_alpha", 2.0),
            )
            self.snnEncoder = SNNTemporalEncoder(snnModelCfg)

    @property
    def device(self) -> torch.device:
        device = next(self.inner_model.parameters()).device
        return device

    def setup_training(self, cfg: SigmaDistributionConfig) -> None:
        assert self.sample_sigma_training is None

        def sample_sigma(n: int, device: torch.device):
            s = torch.randn(n, device=device) * cfg.scale + cfg.loc
            return s.exp().clip(cfg.sigma_min, cfg.sigma_max)

        self.sample_sigma_training = sample_sigma

    def apply_noise(self, x: Tensor, sigma: Tensor, sigma_offset_noise: float) -> Tensor:
        b, c, _, _ = x.shape
        offset_noise = sigma_offset_noise * torch.randn(b, c, 1, 1, device=self.device)
        return x + offset_noise + torch.randn_like(x) * add_dims(sigma, x.ndim)

    def compute_conditioners(self, sigma: Tensor, sigma_cond: Optional[Tensor]) -> Conditioners:
        sigma = (sigma**2 + self.cfg.sigma_offset_noise**2).sqrt()
        c_in = 1 / (sigma**2 + self.cfg.sigma_data**2).sqrt()
        c_skip = self.cfg.sigma_data**2 / (sigma**2 + self.cfg.sigma_data**2)
        c_out = sigma * c_skip.sqrt()
        c_noise = sigma.log() / 4
        c_noise_cond = sigma_cond.log() / 4 if sigma_cond is not None else torch.zeros_like(c_noise)
        return Conditioners(*(add_dims(c, n) for c, n in zip((c_in, c_out, c_skip, c_noise, c_noise_cond), (4, 4, 4, 1, 1))))

    def compute_model_output(self, noisy_next_obs: Tensor, obs: Tensor, act: Optional[Tensor], cs: Conditioners, snn_cond: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        rescaled_obs = obs / self.cfg.sigma_data
        rescaled_noise = noisy_next_obs * cs.c_in
        output, hidden_states = self.inner_model(
            rescaled_noise, cs.c_noise, cs.c_noise_cond, rescaled_obs, act,
            snn_cond=snn_cond
        )
        return output, hidden_states

    def encodeContext(
        self,
        contextFrames: Tensor,
        contextActions: Tensor,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[dict]]:
        """
        编码上下文帧序列

        SNN 模式返回三样: 空间特征图 + 逐层条件向量 + 监控指标
        原始模式仅返回空间拼接 + None + None

        Returns:
            contextEncoded: [B, T*C, H, W]
            layerConditions: [B, depth, hidden_dim] 或 None
            snnMonitor: dict 或 None
        """
        B, T, C, H, W = contextFrames.shape

        if self.useSnn and self.snnEncoder is not None:
            spatialFeatures, layerConditions, snnMonitor = self.snnEncoder(
                contextFrames, contextActions
            )
            return spatialFeatures, layerConditions, snnMonitor
        else:
            contextEncoded = contextFrames.reshape(B, T * C, H, W)
            return contextEncoded, None, None

    def forward(self, batch_obs, batch_action, batch_mask_padding=None) -> Tuple[Tensor, Dict[str, Any], Tensor]:
        """
        Args:
            batch_obs: (B, T, C, H, W)
            batch_action: (B, T, A)
            batch_mask_padding: (B, T)
        """
        b, t, c, h, w = batch_obs.size()
        H, W = (self.cfg.upsampling_factor * h, self.cfg.upsampling_factor * w) if self.is_upsampler else (h, w)
        n = self.cfg.inner_model.context_length
        seq_length = t - n
        all_obs = batch_obs.clone()

        loss = 0
        snnMetricsList = []

        for i in range(seq_length):
            contextFrames = all_obs[:, i: n + i]        # [B, n, C, H, W]
            contextActions = batch_action[:, i: n + i]   # [B, n, A]
            target = all_obs[:, n + i]                    # [B, C, H, W]

            if batch_mask_padding is not None:
                mask = batch_mask_padding[:, n + i]
            else:
                mask = None

            # 编码上下文 (SNN 返回: 空间特征图 + 逐层条件 + 监控)
            prevObs, snnCond, snnMonitor = self.encodeContext(contextFrames, contextActions)
            # prevObs: [B, n*C, H, W], snnCond: [B, depth, hidden_dim] or None

            if snnMonitor is not None:
                snnMetricsList.append(snnMonitor)

            # 仅使用最后一个动作 (与原始实现一致)
            prevAct = batch_action[:, n + i - 1, :].unsqueeze(1)

            # 可选: 对上下文加噪 (原始逻辑保持)
            if self.cfg.noise_previous_obs:
                sigma_cond = self.sample_sigma_training(b, self.device)
                prevObs = self.apply_noise(prevObs, sigma_cond, self.cfg.sigma_offset_noise)
            else:
                sigma_cond = None

            sigma = self.sample_sigma_training(b, self.device)
            noisy_obs = self.apply_noise(target, sigma, self.cfg.sigma_offset_noise)

            cs = self.compute_conditioners(sigma, sigma_cond)

            model_output, hidden_states = self.compute_model_output(
                noisy_obs, prevObs, prevAct, cs, snn_cond=snnCond
            )

            target_scaled = (target - cs.c_skip * noisy_obs) / cs.c_out

            if mask is not None:
                mask_expanded = mask.view(b, 1, 1, 1)
                weighted_diff = ((model_output - target_scaled) ** 2) * mask_expanded
                loss += weighted_diff.sum() / (mask.sum() * c * h * w + 1e-8)
            else:
                loss += F.mse_loss(model_output, target_scaled)

            # Teacher forcing: 用真实观测继续训练
            all_obs[:, n + i] = target

        loss /= seq_length

        # 聚合 SNN 监控指标
        snnMetrics = {}
        if snnMetricsList:
            for key in snnMetricsList[0]:
                values = [m[key] for m in snnMetricsList if key in m]
                if values:
                    snnMetrics[key] = sum(values) / len(values)

        return loss, snnMetrics

    @torch.no_grad()
    def wrap_model_output(self, noisy_next_obs: Tensor, model_output: Tensor, cs: Conditioners) -> Tensor:
        d = cs.c_skip * noisy_next_obs + cs.c_out * model_output
        d = d.clamp(-1, 1).add(1).div(2).mul(255).byte().div(255).mul(2).sub(1)
        return d

    @torch.no_grad()
    def denoise(self, noisy_next_obs: Tensor, sigma: Tensor, sigma_cond: Optional[Tensor],
                    obs: Tensor, act: Optional[Tensor]) -> Tensor:
        cs = self.compute_conditioners(sigma, sigma_cond)
        model_output, _ = self.compute_model_output(noisy_next_obs, obs, act, cs)
        denoised = self.wrap_model_output(noisy_next_obs, model_output, cs)
        return denoised
