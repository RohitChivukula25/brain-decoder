"""
model.py — Neural network architectures for brain-to-image decoding.

THE DECODING PROBLEM
=====================
We have:
  Input:  fMRI signal vector x ∈ R^(n_voxels)   e.g. n_voxels = 15,000
  Target: CLIP embedding     y ∈ R^(embed_dim)   e.g. embed_dim = 512

Goal: learn a function f: R^n_voxels → R^embed_dim
such that f(x) ≈ y for unseen images.

This file provides three model architectures, from simple to complex:

1. LinearDecoder       — Ridge regression baseline (interpretable)
2. MLPDecoder          — Multi-layer perceptron (our main model)
3. ResidualMLPDecoder  — With skip connections (deeper, better for NSD)

ARCHITECTURE DESIGN CHOICES:
- We use dropout heavily because fMRI data is very noisy
- BatchNorm stabilizes training on high-dimensional voxel inputs
- The output is L2-normalized so it sits on the CLIP embedding sphere
- Skip connections help gradients flow in deeper networks

FUTURE EXTENSIONS:
- Replace final linear layer with a diffusion model conditioning vector
- Add attention over voxel groups (analogous to brain ROIs)
- Use subject embeddings for multi-subject training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


# ─────────────────────────────────────────────
# 1. Linear Decoder (Baseline)
# ─────────────────────────────────────────────

class LinearDecoder(nn.Module):
    """
    A simple linear mapping from fMRI voxels to CLIP embeddings.

    This is essentially Ridge Regression (with L2 weight decay acting
    as the regularization). It's a strong baseline and very interpretable:
    each output dimension is a weighted sum of voxels.

    Use this first to establish a performance floor before trying MLPs.

    Args:
        n_voxels:      Number of input voxels
        embedding_dim: CLIP embedding dimension (512 for ViT-B-32)
        normalize_output: Whether to L2-normalize the output embedding
    """

    def __init__(
        self,
        n_voxels: int,
        embedding_dim: int,
        normalize_output: bool = True,
    ):
        super().__init__()
        self.normalize_output = normalize_output
        self.linear = nn.Linear(n_voxels, embedding_dim)

        # Xavier initialization keeps activations in a stable range
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: fMRI signals, shape (batch_size, n_voxels)
        Returns:
            Predicted CLIP embeddings, shape (batch_size, embedding_dim)
        """
        out = self.linear(x)
        if self.normalize_output:
            out = F.normalize(out, p=2, dim=-1)
        return out


# ─────────────────────────────────────────────
# 2. MLP Decoder (Main Model)
# ─────────────────────────────────────────────

class MLPDecoder(nn.Module):
    """
    Multi-Layer Perceptron decoder: fMRI voxels → CLIP embeddings.

    Architecture:
        Input (n_voxels)
            ↓
        Linear → BatchNorm → GELU → Dropout
            ↓
        [Hidden layers... same pattern]
            ↓
        Linear → L2 Normalize
            ↓
        Output (embedding_dim)

    WHY GELU ACTIVATION?
    GELU (Gaussian Error Linear Unit) is used in modern transformers and
    works well for neural network decoders. It's smoother than ReLU which
    can help with gradient flow on noisy inputs like fMRI.

    WHY BATCHNORM?
    fMRI data has highly variable magnitudes across voxels even after
    z-scoring. BatchNorm re-centers and re-scales each layer's activations,
    making optimization much more stable.

    Args:
        n_voxels:      Number of input voxels
        embedding_dim: CLIP embedding dimension
        hidden_dims:   List of hidden layer sizes (e.g. [2048, 1024, 512])
        dropout_rate:  Dropout probability (0.3–0.5 works well for fMRI)
        normalize_output: L2-normalize output to sit on CLIP sphere
    """

    def __init__(
        self,
        n_voxels: int,
        embedding_dim: int,
        hidden_dims: List[int] = [2048, 1024, 512],
        dropout_rate: float = 0.4,
        normalize_output: bool = True,
    ):
        super().__init__()
        self.normalize_output = normalize_output

        # Build layers dynamically from hidden_dims specification
        layers = []
        in_dim = n_voxels

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Dropout(p=dropout_rate),
            ])
            in_dim = hidden_dim

        # Final projection to embedding space (no activation before normalize)
        layers.append(nn.Linear(in_dim, embedding_dim))

        self.network = nn.Sequential(*layers)
        self._initialize_weights()

    def _initialize_weights(self):
        """Kaiming initialization for GELU activations."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: fMRI signals, shape (batch_size, n_voxels)
        Returns:
            Predicted CLIP embeddings, shape (batch_size, embedding_dim)
        """
        out = self.network(x)
        if self.normalize_output:
            out = F.normalize(out, p=2, dim=-1)
        return out


# ─────────────────────────────────────────────
# 3. Residual MLP Decoder (Advanced)
# ─────────────────────────────────────────────

class ResidualBlock(nn.Module):
    """
    A residual (skip-connection) block.

    WHAT ARE RESIDUAL CONNECTIONS?
    Instead of learning y = f(x), we learn y = x + f(x).
    This means f only needs to learn the "residual" correction.
    Gradients can flow directly through the skip connection, making
    it easier to train deep networks (introduced in ResNet, He et al. 2016).

    For brain decoding: deeper networks can capture more complex nonlinear
    mappings between voxels and semantic content.
    """

    def __init__(self, dim: int, dropout_rate: float = 0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.block(x))  # skip connection


class ResidualMLPDecoder(nn.Module):
    """
    Deep MLP decoder with residual connections.

    Architecture:
        Input → ProjectionLayer → [N × ResidualBlock] → OutputLayer → Normalize

    This is closer to state-of-the-art brain decoders (e.g., MindEye, UMBRAE).
    Use this when you have ≥1000 training samples and want higher accuracy.

    Args:
        n_voxels:        Number of input voxels
        embedding_dim:   CLIP embedding dimension
        hidden_dim:      Width of all hidden layers (constant for residuals)
        n_residual_blocks: Number of residual blocks (depth)
        dropout_rate:    Dropout in residual blocks
        normalize_output: L2-normalize output
    """

    def __init__(
        self,
        n_voxels: int,
        embedding_dim: int,
        hidden_dim: int = 1024,
        n_residual_blocks: int = 4,
        dropout_rate: float = 0.3,
        normalize_output: bool = True,
    ):
        super().__init__()
        self.normalize_output = normalize_output

        # Step 1: Project from voxel space to hidden dimension
        self.input_projection = nn.Sequential(
            nn.Linear(n_voxels, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
        )

        # Step 2: N residual blocks (all same width)
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout_rate)
            for _ in range(n_residual_blocks)
        ])

        # Step 3: Project to CLIP embedding dimension
        self.output_projection = nn.Linear(hidden_dim, embedding_dim)

        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: fMRI signals, shape (batch_size, n_voxels)
        Returns:
            Predicted CLIP embeddings, shape (batch_size, embedding_dim)
        """
        h = self.input_projection(x)
        for block in self.residual_blocks:
            h = block(h)
        out = self.output_projection(h)
        if self.normalize_output:
            out = F.normalize(out, p=2, dim=-1)
        return out


# ─────────────────────────────────────────────
# Loss Functions
# ─────────────────────────────────────────────

class CombinedLoss(nn.Module):
    """
    Combined loss: MSE + Cosine Similarity loss.

    WHY COMBINE LOSSES?
    - MSE loss: penalizes distance in embedding space (good for precision)
    - Cosine loss: penalizes angular deviation (good for direction/semantics)
    - Together they ensure both magnitude and direction are correct

    Since CLIP embeddings are L2-normalized, MSE and cosine are related,
    but combining them empirically improves training stability.

    Args:
        mse_weight:    Weight for MSE term (0.0 to 1.0)
        cosine_weight: Weight for cosine similarity term
    """

    def __init__(self, mse_weight: float = 0.5, cosine_weight: float = 0.5):
        super().__init__()
        self.mse_weight = mse_weight
        self.cosine_weight = cosine_weight
        self.mse = nn.MSELoss()

    def forward(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            predicted: Model outputs, shape (batch, embedding_dim)
            target:    Ground truth CLIP embeddings, shape (batch, embedding_dim)
        Returns:
            Scalar loss value
        """
        mse_loss = self.mse(predicted, target)

        # Cosine similarity loss: 1 - cosine_sim (so 0 = perfect, 2 = worst)
        cos_sim = F.cosine_similarity(predicted, target, dim=-1)  # (batch,)
        cos_loss = (1.0 - cos_sim).mean()

        return self.mse_weight * mse_loss + self.cosine_weight * cos_loss


# ─────────────────────────────────────────────
# Model factory
# ─────────────────────────────────────────────

def build_model(
    model_type: str,
    n_voxels: int,
    embedding_dim: int,
    **kwargs
) -> nn.Module:
    """
    Convenience factory to build a model by name.

    Args:
        model_type:    One of 'linear', 'mlp', 'residual'
        n_voxels:      Input dimension
        embedding_dim: Output dimension
        **kwargs:      Additional arguments passed to the model constructor

    Returns:
        An nn.Module ready for training

    Example:
        model = build_model('mlp', n_voxels=4096, embedding_dim=512,
                            hidden_dims=[2048, 1024], dropout_rate=0.3)
    """
    models = {
        "linear":   LinearDecoder,
        "mlp":      MLPDecoder,
        "residual": ResidualMLPDecoder,
    }

    if model_type not in models:
        raise ValueError(
            f"Unknown model type '{model_type}'. "
            f"Choose from: {list(models.keys())}"
        )

    model = models[model_type](
        n_voxels=n_voxels,
        embedding_dim=embedding_dim,
        **kwargs
    )

    # Print parameter count
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: {model_type} | Parameters: {n_params:,}")

    return model
