"""
evaluate.py — Evaluation and image retrieval for the Brain Decoder.

WHAT DOES EVALUATION MEAN HERE?
=================================
After training, we want to know: given a brain scan of someone viewing
an image, can our model retrieve the correct image from a database?

This is the "brain reading" / "mind reading" task!

We measure this with Top-K Retrieval Accuracy:
  - For each test fMRI sample, predict a CLIP embedding
  - Rank ALL database images by cosine similarity to the predicted embedding
  - Check if the correct image appears in the top-K results

Top-1 accuracy: Did we retrieve the exact right image?
Top-5 accuracy: Was the right image in the 5 closest results?
Top-10 accuracy: Was it in the top 10?

WHY RETRIEVAL AND NOT RECONSTRUCTION?
Retrieval is easier and well-defined. Direct pixel reconstruction
requires a generative model (e.g. diffusion model). Once our decoder
can predict CLIP embeddings well, we can swap in a diffusion model
conditioned on those embeddings for full reconstruction.

USAGE:
  python evaluate.py --checkpoint checkpoints/best_model.pt
  python evaluate.py --checkpoint checkpoints/best_model.pt --visualize
"""

import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tqdm import tqdm

from data_loader import create_synthetic_dataloaders
from model import build_model
from utils import (
    set_seed, load_checkpoint, print_section, print_metrics,
    top_k_accuracy, mean_cosine_similarity, normalize_embeddings
)


# ─────────────────────────────────────────────
# Collect all predictions on test set
# ─────────────────────────────────────────────

@torch.no_grad()
def get_predictions(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str
):
    """
    Run the full test set through the model and collect:
      - All predicted CLIP embeddings
      - All ground-truth CLIP embeddings

    Args:
        model:  Trained decoder network
        loader: Test DataLoader
        device: 'cuda' or 'cpu'

    Returns:
        (predicted_embeddings, target_embeddings)
        Both tensors of shape (N, embedding_dim)
    """
    model.eval()
    all_predicted = []
    all_targets   = []

    for fmri_batch, target_batch in tqdm(loader, desc="  Running inference"):
        fmri_batch = fmri_batch.to(device)
        predicted  = model(fmri_batch)
        all_predicted.append(predicted.cpu())
        all_targets.append(target_batch)

    return torch.cat(all_predicted, dim=0), torch.cat(all_targets, dim=0)


# ─────────────────────────────────────────────
# Similarity embedding plot (t-SNE style but simpler)
# ─────────────────────────────────────────────

def plot_embedding_scatter(
    predicted: torch.Tensor,
    targets: torch.Tensor,
    n_samples: int = 200,
    save_path: str = "outputs/embedding_scatter.png"
):
    """
    Scatter plot of predicted vs target embeddings using PCA projection.

    If the model works well, predicted and target embeddings for the
    same image should land close together in the 2D projection.
    Connected lines show the "error" for each sample.

    Args:
        predicted:  (N, D) predicted embeddings
        targets:    (N, D) ground-truth embeddings
        n_samples:  How many samples to visualize (cap for readability)
        save_path:  Where to save the figure
    """
    from sklearn.decomposition import PCA

    n = min(n_samples, predicted.shape[0])
    pred_np = predicted[:n].numpy()
    tgt_np  = targets[:n].numpy()

    # PCA on combined set so they share the same 2D axes
    combined = np.vstack([pred_np, tgt_np])
    pca = PCA(n_components=2)
    projected = pca.fit_transform(combined)
    proj_pred = projected[:n]
    proj_tgt  = projected[n:]

    fig, ax = plt.subplots(figsize=(8, 8))

    # Draw lines connecting each prediction to its target
    for i in range(n):
        ax.plot(
            [proj_pred[i, 0], proj_tgt[i, 0]],
            [proj_pred[i, 1], proj_tgt[i, 1]],
            color="gray", alpha=0.15, linewidth=0.8
        )

    ax.scatter(proj_tgt[:, 0],  proj_tgt[:, 1],  c="steelblue", s=20,
               alpha=0.7, label="Ground truth")
    ax.scatter(proj_pred[:, 0], proj_pred[:, 1], c="coral",     s=20,
               alpha=0.7, label="Predicted")

    var_explained = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({var_explained[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({var_explained[1]*100:.1f}% var)")
    ax.set_title("Predicted vs Ground-Truth CLIP Embeddings (PCA)")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  ✓ Embedding scatter saved → {save_path}")


# ─────────────────────────────────────────────
# Retrieval visualization
# ─────────────────────────────────────────────

def visualize_retrieval(
    predicted: torch.Tensor,
    targets: torch.Tensor,
    n_queries: int = 5,
    top_k: int = 5,
    save_path: str = "outputs/retrieval_results.png"
):
    """
    Visualize retrieval results as a grid.

    For each query (row):
      - Left column: "Correct" image indicator
      - Top-K retrieved embeddings shown as cosine similarity scores
        (since we have synthetic data, we show similarity heatmaps)

    In the real NSD setting, you would show actual retrieved images here.
    With synthetic data, we show the cosine similarity profile instead.

    Args:
        predicted:  (N, D) predicted embeddings
        targets:    (N, D) ground truth embeddings
        n_queries:  How many query examples to show
        top_k:      How many retrievals to show per query
        save_path:  Output file
    """
    from utils import cosine_similarity_matrix

    pred_norm = normalize_embeddings(predicted)
    tgt_norm  = normalize_embeddings(targets)
    sim_matrix = torch.mm(pred_norm, tgt_norm.T).numpy()  # (N, N)

    n = min(n_queries, predicted.shape[0])
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.5 * n))
    if n == 1:
        axes = [axes]

    for i in range(n):
        sims = sim_matrix[i]  # similarities of query i to all targets
        sorted_idx = np.argsort(sims)[::-1]  # descending order
        top_k_idx  = sorted_idx[:top_k]

        ax = axes[i]
        colors = ["green" if idx == i else "steelblue" for idx in top_k_idx]
        bars = ax.bar(
            range(top_k),
            [sims[idx] for idx in top_k_idx],
            color=colors, edgecolor="white"
        )

        ax.set_xticks(range(top_k))
        ax.set_xticklabels(
            [f"Item {idx}\n(sim={sims[idx]:.3f})" for idx in top_k_idx],
            fontsize=8
        )
        ax.set_ylabel("Cosine Sim")
        ax.set_title(f"Query {i}: correct item = #{i}")
        ax.set_ylim(0, 1.1)

        # Annotate if correct answer is in top-K
        correct_rank = np.where(sorted_idx == i)[0][0] + 1
        rank_color = "green" if correct_rank <= top_k else "red"
        ax.text(
            0.98, 0.95,
            f"Correct rank: #{correct_rank}",
            transform=ax.transAxes, ha="right", va="top",
            color=rank_color, fontweight="bold", fontsize=9
        )

    plt.suptitle("Top-K Retrieval Results (green = correct)", fontsize=12, y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Retrieval visualization saved → {save_path}")


# ─────────────────────────────────────────────
# Main evaluation function
# ─────────────────────────────────────────────

def evaluate(args):
    """
    Full evaluation pipeline:
    1. Load test data
    2. Load trained model from checkpoint
    3. Run inference on test set
    4. Compute Top-K accuracy and mean cosine similarity
    5. Visualize results
    """
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print_section(f"Brain Decoder Evaluation  [{device.upper()}]")

    # ── 1. Data ──────────────────────────────
    print("\n[1/4] Loading test data...")
    _, _, test_loader = create_synthetic_dataloaders(
        n_train=800,
        n_val=100,
        n_test=args.n_test,
        n_voxels=args.n_voxels,
        embedding_dim=args.embedding_dim,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    # ── 2. Load Model ────────────────────────
    print("\n[2/4] Loading model from checkpoint...")
    model = build_model(
        model_type=args.model,
        n_voxels=args.n_voxels,
        embedding_dim=args.embedding_dim,
    )
    model = model.to(device)

    if args.checkpoint and os.path.exists(args.checkpoint):
        load_checkpoint(model, args.checkpoint, device=device)
    else:
        print(
            "  ⚠ No checkpoint provided or found. "
            "Evaluating with random weights (expect ~chance performance)."
        )

    # ── 3. Inference ─────────────────────────
    print("\n[3/4] Running inference on test set...")
    predicted, targets = get_predictions(model, test_loader, device)
    print(f"  Predictions shape: {predicted.shape}")

    # ── 4. Metrics ───────────────────────────
    print("\n[4/4] Computing metrics...\n")

    # Top-K retrieval accuracy
    topk_metrics = top_k_accuracy(predicted, targets, k_values=[1, 5, 10])

    # Mean cosine similarity (1.0 = perfect, 0.0 = random)
    mean_cos = mean_cosine_similarity(predicted, targets)

    # Chance level: 1/N for random retrieval
    n_test = predicted.shape[0]
    chance_top1  = 1.0 / n_test
    chance_top5  = 5.0 / n_test
    chance_top10 = 10.0 / n_test

    print("  ┌─────────────────────────────────────────┐")
    print("  │         Evaluation Results              │")
    print("  ├──────────────────────┬──────────────────┤")
    print(f"  │ Top-1  Accuracy      │ {topk_metrics['top1']:.4f}  (chance: {chance_top1:.4f}) │")
    print(f"  │ Top-5  Accuracy      │ {topk_metrics['top5']:.4f}  (chance: {chance_top5:.4f}) │")
    print(f"  │ Top-10 Accuracy      │ {topk_metrics['top10']:.4f}  (chance: {chance_top10:.4f}) │")
    print(f"  │ Mean Cosine Sim      │ {mean_cos:.4f}                   │")
    print("  └──────────────────────┴──────────────────┘")

    improvement_top1 = topk_metrics['top1'] / chance_top1
    print(f"\n  Top-1 improvement over chance: {improvement_top1:.1f}×")

    if args.visualize:
        print("\n  Generating visualizations...")
        plot_embedding_scatter(predicted, targets,
                               save_path="outputs/embedding_scatter.png")
        visualize_retrieval(predicted, targets,
                            save_path="outputs/retrieval_results.png")

    print_section("Evaluation Complete")

    return {
        **topk_metrics,
        "mean_cosine_similarity": mean_cos,
    }


# ─────────────────────────────────────────────
# Argument parser
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained brain decoder",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--checkpoint",    type=str,
                        default="checkpoints/best_model.pt")
    parser.add_argument("--model",         type=str, default="mlp",
                        choices=["linear", "mlp", "residual"])
    parser.add_argument("--n_voxels",      type=int, default=4096)
    parser.add_argument("--embedding_dim", type=int, default=512)
    parser.add_argument("--n_test",        type=int, default=100)
    parser.add_argument("--batch_size",    type=int, default=32)
    parser.add_argument("--seed",          type=int, default=42)
    parser.add_argument("--visualize",     action="store_true",
                        help="Generate and save visualization plots")
    parser.add_argument("--cpu",           action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
