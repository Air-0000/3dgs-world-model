#!/bin/bash
# ==============================================================================
# SNN + GWM 联合训练脚本
#
# 使用 SNN 时序编码器替代原始 channel 拼接，与 DiT 扩散模型协同训练。
# SNN 负责时序编码 (LIF 膜电位跨帧记忆)，
# DiT 负责扩散去噪生成未来帧。
# ==============================================================================

set -euo pipefail

export HYDRA_FULL_ERROR=1

# GPU 配置
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
GPU_NUMS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)

DATASET=${DATASET:-droid}
DATA_PATH=${GWM_PATH:?请先设置 GWM_PATH 环境变量}/data/

echo "============================================"
echo " SNN + GWM 联合训练"
echo " Dataset: ${DATASET}"
echo " Data Path: ${DATA_PATH}"
echo " GPUs: ${CUDA_VISIBLE_DEVICES} (${GPU_NUMS})"
echo "============================================"

# 分布式训练入口
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" torchrun \
    --nproc_per_node="${GPU_NUMS}" \
    --master_port 12345 \
    gaussianwm/train_diffusion.py \
    --config-name train_gwm \
    dataset="${DATASET}" \
    "dataset.data_path=${DATA_PATH}" \
    "world_model.observation.use_gs=true" \
    "world_model.reward.use_reward_model=false" \
    "world_model.vae.use_vae=false" \
    "world_model.snn.use_snn=true" \
    "world_model.snn.latent_channels=14" \
    "world_model.snn.hidden_channels=256" \
    "world_model.snn.temporal_depth=2" \
    "world_model.snn.tau_initial=2.0" \
    "world_model.snn.v_threshold=1.0" \
    "world_model.snn.use_plif=false" \
    "world_model.model.in_channels=14" \
    use_wandb=true \
    "wandb.name=snn_gwm_\$(date +%Y%m%d_%H%M%S)"

echo "训练完成!"
