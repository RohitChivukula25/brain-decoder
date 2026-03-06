"""
utils.py — Shared utility functions for the Brain Decoder project.

Contains helpers for:
- Setting random seeds (reproducibility)
- Cosine similarity metrics
- Top-k retrieval accuracy
- Saving/loading checkpoints
- Logging and pretty printing
"""

import os
import random
import numpy as np
import torch
import torch.nn.functional as F


# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────

def set_seed(seed: int = 42):
    """
    Fix all random seeds so results are reproducible across runs.
    Always call this at the top of train.py and evaluate.py.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Makes cuDNN deterministic (slightly slower but reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─────────────────────────────────────────────
# Embedding helpers
# ─────────────────────────────────────────────

def normalize_embeddings(embeddings: torch.Tensor) -> torch.Tensor:
    """
    L2-normalize a batch of embeddings so they lie on the unit hypersphere.
    This is required before computing cosine similarity via dot product.

    Args:
        embeddings: Tensor of shape (N, D)

    Returns:
        Tensor of shape (N, D) with each row having unit norm
    """
    return F.normalize(embeddings, p=2, dim=-1)


def cosine_similarity_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise cosine similarities between two sets of embeddings.

    Args:
        a: Tensor of shape (N, D)  — predicted embeddings
        b: Tensor of shape (M, D)  — database embeddings

    Returns:
        Tensor of shape (N, M) where entry [i,j] = cosine_sim(a[i], b[j])
    """
    a = normalize_embeddings(a)
    b = normalize_embeddings(b)
    return torch.mm(a, b.T)  # (N, M)


# ─────────────────────────────────────────────
# Retrieval accuracy metrics
# ─────────────────────────────────────────────

def top_k_accuracy(
    predicted_embeddings: torch.Tensor,
    target_embeddings: torch.Tensor,
    k_values: list = [1, 5, 10]
) -> dict:
    """
    Measure retrieval accuracy: for each predicted embedding, rank all
    target embeddings by cosine similarity and check if the correct one
    appears in the top-k results.

    This is the standard evaluation metric in brain decoding papers.

    Args:
        predicted_embeddings: (N, D) — model output for N test samples
        target_embeddings:    (N, D) — ground truth CLIP embeddings
        k_values: list of k thresholds to evaluate

    Returns:
        dict mapping k → accuracy (0.0 to 1.0)
    """
    with torch.no_grad():
        sim_matrix = cosine_similarity_matrix(
            predicted_embeddings, target_embeddings
        )  # (N, N)

        results = {}
        n = sim_matrix.shape[0]

        for k in k_values:
            # For each query i, get the indices of the top-k most similar targets
            topk_indices = sim_matrix.topk(k, dim=1).indices  # (N, k)

            # The correct answer for query i is index i (diagonal)
            correct = torch.arange(n, device=sim_matrix.device).unsqueeze(1)  # (N,1)
            hits = (topk_indices == correct).any(dim=1).float()
            results[f"top{k}"] = hits.mean().item()

    return results


def mean_cosine_similarity(
    predicted: torch.Tensor,
    targets: torch.Tensor
) -> float:
    """
    Compute the average cosine similarity between each predicted
    embedding and its paired ground-truth embedding.

    A score near 1.0 means the model predicts embeddings very close
    to the true CLIP embeddings. Near 0.0 means random/orthogonal.
    """
    pred_norm = normalize_embeddings(predicted)
    tgt_norm = normalize_embeddings(targets)
    sims = (pred_norm * tgt_norm).sum(dim=-1)   # (N,)
    return sims.mean().item()


# ─────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    path: str
):
    """
    Save model weights + optimizer state to disk so training can
    be resumed or the model can be loaded for evaluation.

    Args:
        model:     The decoder network
        optimizer: The optimizer (needed to resume training)
        epoch:     Current epoch number
        loss:      Current validation loss
        path:      File path to save to (e.g. 'checkpoints/best_model.pt')
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }, path)
    print(f"  ✓ Checkpoint saved → {path}  (epoch {epoch}, loss {loss:.4f})")


def load_checkpoint(
    model: torch.nn.Module,
    path: str,
    optimizer: torch.optim.Optimizer = None,
    device: str = "cpu"
) -> dict:
    """
    Load a previously saved checkpoint back into a model.

    Args:
        model:     The decoder network (must have same architecture)
        path:      Path to the .pt checkpoint file
        optimizer: Optional — pass in to also restore optimizer state
        device:    Where to map the tensors ('cpu' or 'cuda')

    Returns:
        The full checkpoint dict (contains epoch, loss, etc.)
    """
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    print(f"  ✓ Loaded checkpoint from {path}  (epoch {checkpoint['epoch']})")
    return checkpoint


# ─────────────────────────────────────────────
# Pretty printing / logging
# ─────────────────────────────────────────────

def print_section(title: str, width: int = 60):
    """Print a visually clear section header to the terminal."""
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def print_metrics(metrics: dict, prefix: str = ""):
    """Pretty-print a dictionary of metric name → value."""
    for key, val in metrics.items():
        if isinstance(val, float):
            print(f"  {prefix}{key}: {val:.4f}")
        else:
            print(f"  {prefix}{key}: {val}")
