# Gaussian World Model (GWM) - 面向自动驾驶的3DGS世界模型

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-blue)
![CUDA](https://img.shields.io/badge/CUDA-12.1-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

[English](README.md) | **中文**

</div>

---

## 📖 项目简介

本项目是基于 **[GWM (ICCV 2025)](https://arxiv.org/abs/2508.17600)** 的改进版本，面向自动驾驶场景：

- **自监督度量-语义表征学习**：结合几何、语义、时序三种监督信号
- **开放集场景理解**：物体级+场景级双层开放集检测
- **3DGS世界模型**：基于3D Gaussian Splatting的场景表征

### 核心技术

```
输入：多视角RGB图像 + 相机位姿
    ↓
┌─────────────────────────────────────┐
│  3DGS重建模块（基于GWM）            │
│  ├── 3D Gaussian VAE               │
│  └── DiT未来预测                    │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  自监督度量-语义表征学习             │
│  ├── 几何分支：DINOv2 + 深度/法向量 │
│  ├── 语义分支：CLIP对齐              │
│  └── 时序分支：多视角对比学习        │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  开放集场景理解                     │
│  ├── 物体级：3D几何先验辅助         │
│  └── 场景级：能量基OOD检测          │
└─────────────────────────────────────┘
    ↓
输出：3DGS场景 + 度量语义特征 + 开放集标签
```

---

## 🚀 快速开始

### 环境要求

- **Python**: 3.10
- **CUDA**: 12.1+
- **GPU**: NVIDIA GPU (推荐RTX 3060+)
- **系统**: Linux / WSL (Windows Subsystem for Linux)

### 一键安装

```bash
# 克隆仓库
git clone https://github.com/Air-0000/3dgs-snn-world-model.git
cd 3dgs-snn-world-model

# 运行安装脚本
bash install.sh

# 激活环境
conda activate gwm

# 设置路径
export GWM_PATH=$(pwd)
export PYTHONPATH="${GWM_PATH}:${PYTHONPATH}"
```

### 或手动安装

```bash
# 1. 创建Python环境
conda create -n gwm python=3.10 -y
conda activate gwm

# 2. 安装PyTorch
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 3. 安装依赖
pip install numpy==1.26.4 trimesh pyyaml h5py opencv-python open3d einops
pip install omegaconf timm diffusers transformers hydra-core peft huggingface_hub
pip install termcolor dotmap lightning==2.5.0.post0 lpips viser plyfile
pip install imageio imageio-ffmpeg gradio wandb accelerate

# 4. 安装3DGS相关包
pip install git+https://github.com/dcharatan/diff-gaussian-rasterization-modified --no-build-isolation
pip install git+https://github.com/facebookresearch/pytorch3d.git --no-build-isolation

# 5. 下载Splatt3r权重
mkdir -p third_party/splatt3r/checkpoints/splatt3r_v1.0
cd third_party/splatt3r/checkpoints/splatt3r_v1.0
wget https://huggingface.co/brandonsmart/splatt3r_v1.0/resolve/main/epoch%3D19-step%3D1200.ckpt
```

### 运行Demo

```bash
cd $GWM_PATH
python gaussianwm/demo.py
```

---

## 📁 项目结构

```
gaussianwm/
├── gaussianwm/              # 核心代码
│   ├── __init__.py
│   ├── gwm_predictor.py     # 核心预测器
│   ├── demo.py             # 演示脚本
│   ├── train_diffusion.py  # DiT训练
│   ├── train_vae.py        # VAE训练
│   ├── codec/             # 编解码器
│   ├── diffusion/          # DiT扩散模型
│   ├── encoder/            # 3DGS编码器
│   ├── processor/          # 数据处理
│   └── util/               # 工具函数
├── configs/                # 配置文件
├── scripts/                # 训练脚本
├── docs/                   # 文档
├── data/                   # 数据目录
├── third_party/            # 第三方库
│   └── splatt3r/          # Splatt3r
├── install.sh              # ⭐ 安装脚本
├── requirements.txt        # ⭐ 依赖清单
└── README_zh.md           # ⭐ 中文说明
```

---

## 🎓 毕设相关

### 论文题目

> **面向自动驾驶的3DGS世界模型：自监督度量-语义表征学习与开放集场景理解**

### 技术路线

| 模块 | 技术 |
|------|------|
| 基础框架 | GWM (ICCV 2025) |
| 自监督表征 | DINOv2 + 几何 + 语义 + 时序 |
| 开放集检测 | 3D几何先验 + 能量基OOD |
| 验证数据 | nuScenes / Waymo |

### 创新点

1. **混合监督的自监督表征**：几何+语义+时序联合学习
2. **3D几何先验辅助开放集**：用3D结构辅助未知检测
3. **端到端联合优化**：统一loss，非两阶段pipeline

### 目标会议

**CVPR 2026**

---

## 📚 相关论文

### 核心基线

- [GWM: Towards Scalable Gaussian World Models](https://arxiv.org/abs/2508.17600) - ICCV 2025
- [HERMES: Unified 3D Scene Understanding and Generation](https://arxiv.org/) - ICCV 2025
- [DINOv2: Learning Robust Visual Features](https://arxiv.org/abs/2304.07193) - Meta AI 2023

### 技术参考

- [GS-LTS: 3DGS for Long-Term Service](https://arxiv.org/)
- [DynamicGSG: Dynamic Scene Graph Generation](https://arxiv.org/)
- [EmbodiedSplat: Real-to-Sim-to-Real Navigation](https://arxiv.org/) - ICCV 2025

---

## 🔧 训练

### 预训练VAE

```bash
bash scripts/pretrain/vae.sh
```

### 训练DiT

```bash
bash scripts/pretrain/dit.sh
```

### 评估

```bash
python gaussianwm/eval.py
```

---

## 📊 数据集

### 主要数据集

| 数据集 | 用途 | 规模 |
|--------|------|------|
| nuScenes | 主实验 | 1000场景 |
| Waymo | 跨域泛化 | 2030场景 |
| ScanNet | 室内泛化 | 1500场景 |

---

## 🙏 致谢

本项目基于以下优秀工作：

- [GWM](https://github.com/Gaussian-World-Model/gaussianwm) - Gaussian World Model
- [iVideoGPT](https://github.com/thuml/iVideoGPT) - Video Prediction
- [diamond](https://github.com/eloialonso/diamond) - Diffusion Transformer
- [Splatt3R](https://github.com/akasha-indexer/splatt3r) - 3DGS Reconstruction

---

## 📄 许可证

MIT License

---

## 📧 引用

如果你觉得这个项目有帮助，请引用：

```bibtex
@article{lu2025gwm,
  title={GWM: Towards Scalable Gaussian World Models for Robotic Manipulation},
  author={Lu, Guanxing and Jia, Baoxiong and Li, Puhao and others},
  booktitle={ICCV},
  year={2025},
}
```

---

<div align="center">

**⭐ 如果对你有帮助，请star一下！**

</div>