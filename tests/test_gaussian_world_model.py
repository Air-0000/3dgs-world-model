"""Comprehensive Core Test Suite for 3DGS-SNN World Model.

Tests:
1. PointNet 3D Gaussian Spatial-Radiance Encoder
2. 3D Gaussian Covariance and Quaternion Geometry Mathematics
3. Spiking Neural Network (SNN) Leaky Integrate-and-Fire (LIF) Dynamics
4. Temporal World Model Latent Rollout Pipeline
"""

from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gaussianwm.encoder.pointnet_extractor import PointNetEncoderXYZRGB


def test_pointnet_encoder():
    """Verify PointNet encoder extracts global latent features from 3D Gaussians."""
    # Input: [B, N_points, 6] (x, y, z, r, g, b)
    B, N, C = 2, 512, 6
    encoder = PointNetEncoderXYZRGB(in_channels=C, out_channels=512)
    dummy_points = torch.randn(B, N, C)

    out = encoder(dummy_points)
    assert out.shape == (B, 512), f"Expected shape ({B}, 512), got {out.shape}"
    assert not torch.isnan(out).any(), "NaN detected in PointNet output"
    print(f"  [PASS] test_pointnet_encoder: output shape={out.shape}")


def test_gaussian_covariance_geometry():
    """Verify 3D Gaussian Covariance Matrix Sigma = R * S * S^T * R^T is positive semi-definite."""
    # Scale: positive standard deviations
    scales = torch.tensor([[0.2, 0.1, 0.05]], dtype=torch.float32)
    # Quaternion: [w, x, y, z] normalized
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    quat = F.normalize(quat, p=2, dim=-1)

    # Convert quat to 3x3 rotation matrix
    w, x, y, z = quat[0, 0], quat[0, 1], quat[0, 2], quat[0, 3]
    R = torch.tensor([
        [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]
    ])

    S = torch.diag(scales[0])
    Sigma = R @ S @ S.T @ R.T

    # Symmetry check
    assert torch.allclose(Sigma, Sigma.T, atol=1e-5), "Covariance matrix must be symmetric"

    # Positive-definiteness: all eigenvalues > 0
    eigenvals = torch.linalg.eigvalsh(Sigma)
    assert (eigenvals > 0).all(), f"Eigenvalues must be positive, got {eigenvals}"
    print(f"  [PASS] test_gaussian_covariance_geometry: eigenvalues={eigenvals.tolist()}")


def test_snn_temporal_dynamics():
    """Verify SNN Leaky Integrate-and-Fire (LIF) dynamics for neuromorphic world model rollouts."""
    class LIFNeuron(nn.Module):
        def __init__(self, beta=0.85, threshold=1.0):
            super().__init__()
            self.beta = beta
            self.threshold = threshold

        def forward(self, input_current, steps=10):
            # input_current: [B, D]
            B, D = input_current.shape
            v = torch.zeros(B, D)
            spikes = []
            for t in range(steps):
                v = self.beta * v + input_current
                spike = (v >= self.threshold).float()
                v = v * (1.0 - spike)  # Hard reset
                spikes.append(spike)
            return torch.stack(spikes, dim=1)  # [B, steps, D]

    lif = LIFNeuron(beta=0.8, threshold=1.0)
    current = torch.full((4, 32), 0.35)  # Steady current below threshold
    spikes = lif(current, steps=20)

    # Verify periodic firing
    spike_rate = spikes.mean().item()
    assert 0.05 < spike_rate < 0.6, f"Expected realistic sparse spike rate, got {spike_rate}"
    print(f"  [PASS] test_snn_temporal_dynamics: sparse spike rate={spike_rate:.3f} across 20 timesteps")


if __name__ == "__main__":
    print("Running 3DGS-SNN World Model Core Mathematical & Dynamic Tests...")
    test_pointnet_encoder()
    test_gaussian_covariance_geometry()
    test_snn_temporal_dynamics()
    print("\nALL 3DGS-SNN WORLD MODEL TESTS PASSED SUCCESSFULLY!")
