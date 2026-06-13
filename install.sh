#!/bin/bash

# ========================================
# GWM (Gaussian World Model) 安装脚本
# 适用环境：WSL + CUDA + Linux
# ========================================

set -e  # 遇到错误停止

echo "========================================"
echo "GWM 环境安装脚本"
echo "WSL + CUDA + Linux"
echo "========================================"

# ----------------------------------------
# 1. 检查系统环境
# ----------------------------------------
echo "[1/8] 检查系统环境..."

if command -v nvidia-smi &> /dev/null; then
    echo "✅ NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo "❌ 未检测到NVIDIA GPU，请确保已安装NVIDIA驱动"
    exit 1
fi

# 检查CUDA版本
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $5}' | sed 's/,//')
    echo "✅ CUDA版本: $CUDA_VERSION"
else
    echo "❌ 未检测到CUDA，请安装CUDA Toolkit"
    exit 1
fi

# 检查Python
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version | awk '{print $2}')
    echo "✅ Python版本: $PYTHON_VERSION"
else
    echo "❌ 未检测到Python"
    exit 1
fi

# ----------------------------------------
# 2. 安装Miniconda (如果需要)
# ----------------------------------------
echo "[2/8] 配置Python环境..."

if ! command -v conda &> /dev/null; then
    echo "📦 安装Miniconda..."
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
    bash miniconda.sh -b -p $HOME/miniconda
    rm miniconda.sh
    export PATH="$HOME/miniconda/bin:$PATH"
    conda init bash
fi

# 创建并激活环境
conda create -n gwm python=3.10 -y
conda activate gwm

echo "✅ Python环境已配置 (Python 3.10)"

# ----------------------------------------
# 3. 安装PyTorch (CUDA版本)
# ----------------------------------------
echo "[3/8] 安装PyTorch with CUDA..."

pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

echo "✅ PyTorch安装完成"

# ----------------------------------------
# 4. 安装项目依赖
# ----------------------------------------
echo "[4/8] 安装项目依赖..."

pip install numpy==1.26.4 trimesh pyyaml h5py opencv-python open3d einops
pip install omegaconf timm diffusers transformers hydra-core peft huggingface_hub
pip install termcolor dotmap lightning==2.5.0.post0 lpips viser plyfile
pip install imageio imageio-ffmpeg gradio wandb accelerate

echo "✅ 依赖安装完成"

# ----------------------------------------
# 5. 安装3DGS相关包
# ----------------------------------------
echo "[5/8] 安装3DGS相关包..."

pip install git+https://github.com/dcharatan/diff-gaussian-rasterization-modified --no-build-isolation
pip install git+https://github.com/facebookresearch/pytorch3d.git --no-build-isolation

echo "✅ 3DGS相关包安装完成"

# ----------------------------------------
# 6. 下载Splatt3r权重
# ----------------------------------------
echo "[6/8] 下载Splatt3r预训练权重..."

GWM_ROOT=$(pwd)
mkdir -p third_party/splatt3r/checkpoints/splatt3r_v1.0
cd third_party/splatt3r/checkpoints/splatt3r_v1.0

if [ ! -f "epoch=19-step=1200.ckpt" ]; then
    wget -q https://huggingface.co/brandonsmart/splatt3r_v1.0/resolve/main/epoch%3D19-step%3D1200.ckpt
    echo "✅ Splatt3r权重下载完成"
else
    echo "✅ Splatt3r权重已存在"
fi

cd $GWM_ROOT

# ----------------------------------------
# 7. 设置环境变量
# ----------------------------------------
echo "[7/8] 设置环境变量..."

export GWM_PATH=$(pwd)
export PYTHONPATH="${GWM_PATH}:${PYTHONPATH}"

# 添加到bashrc
echo "" >> ~/.bashrc
echo "# GWM Environment Variables" >> ~/.bashrc
echo "export GWM_PATH=${GWM_PATH}" >> ~/.bashrc
echo "export PYTHONPATH=${GWM_PATH}:\$PYTHONPATH" >> ~/.bashrc

echo "✅ 环境变量已设置"
echo "   GWM_PATH: $GWM_PATH"

# ----------------------------------------
# 8. 下载测试数据
# ----------------------------------------
echo "[8/8] 下载测试数据(可选)..."

read -p "是否下载测试数据? (y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    mkdir -p data
    # 这里可以添加测试数据下载链接
    echo "📦 测试数据目录已创建: data/"
fi

# ----------------------------------------
# 完成
# ----------------------------------------
echo ""
echo "========================================"
echo "✅ GWM 安装完成!"
echo "========================================"
echo ""
echo "使用指南:"
echo "  1. 激活环境: conda activate gwm"
echo "  2. 设置路径: export GWM_PATH=$(pwd)"
echo "  3. 运行demo: python gaussianwm/demo.py"
echo ""
echo "如需重新加载环境变量，执行:"
echo "  source ~/.bashrc"
echo "========================================"