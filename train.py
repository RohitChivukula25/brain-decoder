"""
train.py — Training loop for the Brain Decoder.

USAGE EXAMPLES:
  # Quick synthetic run (no data needed):
  python train.py --model mlp --epochs 50

  # With more voxels/samples (simulate larger dataset):
  python train.py --model residual --n_voxels 8192 --n_train 2000 --epochs 100

  # Change learning rate and dropout:
  python train.py --lr 1e-3 --dropout 0.5 --batch_size 64

  # Resume from checkpoint:
  python train.py --resume checkpoints/best_model.pt
"""

import os
import argparse
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib.pyplot as plt
from tqdm import tqdm

from data_loader import create_synthetic_dataloaders
from model import build_model, CombinedLoss
from utils import set_seed, save_checkpoint, load_checkpoint, print_section, print_metrics


# ─────────────────────────────────────────────
# Training step (single epoch)
# ─────────────────────────────────────────────

def train_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: str,
) -> float:
    """
    Run one full pass through the training data.

    Args:
        model:     The decoder network
        loader:    DataLoader yielding (fmri, clip_embedding) batches
        optimizer: e.g. AdamW
        criterion: Loss function (CombinedLoss)
        device:    'cuda' or 'cpu'

    Returns:
        Average training loss for this epoch
    """
    model.train()
    total_loss = 0.0

    for fmri_batch, target_batch in loader:
        fmri_batch   = fmri_batch.to(device)
        target_batch = target_batch.to(device)

        # Forward pass: predict CLIP embeddings from fMRI
        predicted = model(fmri_batch)

        # Compute loss between predicted and true CLIP embeddings
        loss = criterion(predicted, target_batch)

        # Backward pass: compute gradients and update weights
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping: prevents exploding gradients on noisy fMRI data
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


# ─────────────────────────────────────────────
# Validation step
# ─────────────────────────────────────────────

@torch.no_grad()
def validate_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: str,
) -> float:
    """
    Evaluate model on validation set (no gradient updates).

    Returns:
        Average validation loss
    """
    model.eval()
    total_loss = 0.0

    for fmri_batch, target_batch in loader:
        fmri_batch   = fmri_batch.to(device)
        target_batch = target_batch.to(device)
        predicted    = model(fmri_batch)
        loss         = criterion(predicted, target_batch)
        total_loss  += loss.item()

    return total_loss / len(loader)


# ─────────────────────────────────────────────
# Plot training curves
# ─────────────────────────────────────────────

def plot_training_curves(
    train_losses: list,
    val_losses: list,
    save_path: str = "outputs/training_curves.png"
):
    """
    Save a plot of training and validation loss over epochs.
    Loss curves help diagnose overfitting, underfitting, and convergence.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_losses, label="Train loss", color="steelblue", linewidth=2)
    ax.plot(val_losses,   label="Val loss",   color="coral",     linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Brain Decoder: Training Curves")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  ✓ Training curves saved → {save_path}")


# ─────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────

def train(args):
    """
    Full training pipeline:
    1. Set seed for reproducibility
    2. Create data loaders
    3. Build model
    4. Set up optimizer and scheduler
    5. Train for N epochs with validation
    6. Save best checkpoint
    7. Plot training curves
    """
    set_seed(args.seed)

    device = "cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu"
    print_section(f"Brain Decoder Training  [{device.upper()}]")

    # ── 1. Data ──────────────────────────────
    print("\n[1/5] Loading data...")
    train_loader, val_loader, _ = create_synthetic_dataloaders(
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        n_voxels=args.n_voxels,
        embedding_dim=args.embedding_dim,
        batch_size=args.batch_size,
        noise_std=args.noise_std,
        seed=args.seed,
    )

    # ── 2. Model ─────────────────────────────
    print("\n[2/5] Building model...")
    model = build_model(
        model_type=args.model,
        n_voxels=args.n_voxels,
        embedding_dim=args.embedding_dim,
        hidden_dims=args.hidden_dims if args.model != "residual" else None,
        dropout_rate=args.dropout,
    ) if args.model != "residual" else build_model(
        model_type="residual",
        n_voxels=args.n_voxels,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dims[0] if args.hidden_dims else 1024,
        dropout_rate=args.dropout,
    )
    model = model.to(device)

    # ── 3. Loss + Optimizer ──────────────────
    print("\n[3/5] Setting up optimizer...")
    criterion = CombinedLoss(mse_weight=0.5, cosine_weight=0.5)

    # AdamW adds decoupled weight decay (better regularization than Adam)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Cosine annealing: learning rate starts at args.lr, decays to ~0
    # This helps the model fine-tune at the end of training
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # ── Optional: resume from checkpoint ────
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        print(f"\n  Resuming from checkpoint: {args.resume}")
        ckpt = load_checkpoint(model, args.resume, optimizer, device)
        start_epoch = ckpt["epoch"] + 1

    # ── 4. Training loop ─────────────────────
    print(f"\n[4/5] Training for {args.epochs} epochs...")
    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    best_epoch = -1

    for epoch in range(start_epoch, args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss   = validate_epoch(model, val_loader, criterion, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Print progress every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            lr = scheduler.get_last_lr()[0]
            print(
                f"  Epoch {epoch+1:4d}/{args.epochs} | "
                f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | LR: {lr:.6f}"
            )

        # Save best model checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            save_checkpoint(
                model, optimizer, epoch + 1, val_loss,
                path=os.path.join(args.checkpoint_dir, "best_model.pt")
            )

    print(f"\n  Best model: epoch {best_epoch}, val loss {best_val_loss:.4f}")

    # ── 5. Save artifacts ────────────────────
    print("\n[5/5] Saving outputs...")
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    plot_training_curves(
        train_losses, val_losses,
        save_path="outputs/training_curves.png"
    )

    print_section("Training Complete")
    print(f"  Best checkpoint saved at: {args.checkpoint_dir}/best_model.pt")
    print(f"  Run evaluation with:")
    print(f"    python evaluate.py --checkpoint {args.checkpoint_dir}/best_model.pt")


# ─────────────────────────────────────────────
# Argument parser
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a brain decoder: fMRI → CLIP embeddings",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Data arguments
    parser.add_argument("--n_voxels",     type=int, default=4096,
                        help="Number of fMRI voxels (input dimension)")
    parser.add_argument("--embedding_dim", type=int, default=512,
                        help="CLIP embedding dimension (512 for ViT-B-32)")
    parser.add_argument("--n_train",      type=int, default=800)
    parser.add_argument("--n_val",        type=int, default=100)
    parser.add_argument("--n_test",       type=int, default=100)
    parser.add_argument("--noise_std",    type=float, default=0.3,
                        help="Gaussian noise on synthetic fMRI signals")
    parser.add_argument("--batch_size",   type=int, default=32)

    # Model arguments
    parser.add_argument("--model",        type=str, default="mlp",
                        choices=["linear", "mlp", "residual"],
                        help="Model architecture")
    parser.add_argument("--hidden_dims",  type=int, nargs="+",
                        default=[2048, 1024, 512],
                        help="Hidden layer sizes for MLP")
    parser.add_argument("--dropout",      type=float, default=0.4)

    # Training arguments
    parser.add_argument("--epochs",       type=int, default=100)
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed",         type=int, default=42)

    # Misc
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--resume",          type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--cpu",             action="store_true",
                        help="Force CPU even if GPU is available")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
