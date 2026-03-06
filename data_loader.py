"""
data_loader.py — Dataset classes and data generation for Brain Decoder.

NEUROSCIENCE BACKGROUND FOR BEGINNERS
======================================
fMRI (functional Magnetic Resonance Imaging) measures brain activity
indirectly by detecting blood oxygenation changes (the BOLD signal).
Each "voxel" is a tiny 3D cube of brain tissue (~2mm³).

When a subject views an image, thousands of voxels in visual cortex
activate in a pattern unique to that image. We want to learn the mapping:

    fMRI voxel pattern → CLIP image embedding

This file provides:
1. A SYNTHETIC dataset generator — no downloads needed, great for learning.
2. A real NSD-style dataset loader — for when you get the actual data.
3. A CLIP embedding extractor.

The Natural Scenes Dataset (NSD):
  - 8 subjects viewed ~73,000 images (COCO dataset)
  - Each image viewed 3 times for signal averaging
  - ~15,000 voxels per subject in visual cortex
  - Paper: Allen et al., 2022, Nature Neuroscience
  - Data: https://naturalscenesdataset.org (requires registration)
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import requests
from io import BytesIO
from typing import Optional, Tuple
import open_clip


# ─────────────────────────────────────────────
# CLIP Embedding Extractor
# ─────────────────────────────────────────────

class CLIPEmbeddingExtractor:
    """
    Wraps OpenCLIP to extract image embeddings.

    WHAT IS CLIP?
    CLIP (Contrastive Language-Image Pretraining, OpenAI 2021) learns a
    shared embedding space for images and text. Images that are visually
    similar land close together in this space.

    We use CLIP embeddings as our reconstruction target because:
    1. They capture high-level semantic content (objects, scenes, style)
    2. They're compact (512-1024 dimensions vs millions of pixels)
    3. They can later be used to condition diffusion models for generation

    We use open_clip (an open-source reimplementation) instead of the
    original CLIP to avoid dependency on OpenAI's proprietary weights.
    """

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: str = "cpu"
    ):
        """
        Args:
            model_name: CLIP architecture. ViT-B-32 is fast; ViT-L-14 is stronger.
            pretrained: Weight source. 'openai' gives original CLIP weights.
            device:     'cuda' for GPU, 'cpu' otherwise.
        """
        self.device = device
        print(f"  Loading CLIP model '{model_name}' ({pretrained}) on {device}...")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = self.model.to(device).eval()
        self.embedding_dim = self.model.visual.output_dim
        print(f"  ✓ CLIP ready. Embedding dimension: {self.embedding_dim}")

    @torch.no_grad()
    def embed_images(self, images: list, batch_size: int = 64) -> torch.Tensor:
        """
        Convert a list of PIL Images → CLIP embedding matrix.

        Args:
            images:     List of PIL.Image objects
            batch_size: How many images to process at once (reduce if OOM)

        Returns:
            Tensor of shape (N, embedding_dim), L2-normalized
        """
        all_embeddings = []
        for i in range(0, len(images), batch_size):
            batch = images[i: i + batch_size]
            # Preprocess: resize to 224×224, normalize pixel values
            tensors = torch.stack([self.preprocess(img) for img in batch])
            tensors = tensors.to(self.device)
            embeddings = self.model.encode_image(tensors)
            # L2-normalize so we can use dot product as cosine similarity
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            all_embeddings.append(embeddings.cpu())
        return torch.cat(all_embeddings, dim=0)  # (N, D)


# ─────────────────────────────────────────────
# Synthetic Dataset (No downloads required)
# ─────────────────────────────────────────────

def generate_synthetic_fmri_dataset(
    n_samples: int = 1000,
    n_voxels: int = 4096,
    embedding_dim: int = 512,
    noise_std: float = 0.3,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate a synthetic fMRI dataset for learning and debugging.

    WHY SYNTHETIC DATA?
    The NSD dataset requires a data use agreement and is ~200GB.
    This synthetic generator lets you understand the pipeline immediately.
    The structure mirrors real data: sparse fMRI signals map to dense
    CLIP embeddings with added Gaussian noise.

    HOW IT WORKS:
    1. Sample random "true" CLIP embeddings (unit vectors in R^512)
    2. Create a random linear projection: embeddings → voxels
    3. Add Gaussian noise to simulate measurement noise
    4. A perfect decoder would invert this projection

    Args:
        n_samples:     Number of (fMRI, image) pairs
        n_voxels:      Number of brain voxels (real NSD has ~15k)
        embedding_dim: CLIP embedding size (512 for ViT-B-32)
        noise_std:     Gaussian noise on fMRI signals (SNR control)
        seed:          Random seed for reproducibility

    Returns:
        fmri_signals:     Tensor of shape (n_samples, n_voxels)
        clip_embeddings:  Tensor of shape (n_samples, embedding_dim)
    """
    rng = np.random.RandomState(seed)

    # Step 1: Sample random unit-norm CLIP embeddings
    raw_embeddings = rng.randn(n_samples, embedding_dim).astype(np.float32)
    norms = np.linalg.norm(raw_embeddings, axis=1, keepdims=True)
    clip_embeddings = raw_embeddings / norms  # L2 normalize

    # Step 2: Create a random "brain encoding" matrix (embedding → voxels)
    # In reality this is the forward model of the brain; we learn its inverse
    encoding_matrix = rng.randn(embedding_dim, n_voxels).astype(np.float32) * 0.1

    # Step 3: Generate fMRI signals + noise
    fmri_signals = clip_embeddings @ encoding_matrix  # (N, n_voxels)
    noise = rng.randn(*fmri_signals.shape).astype(np.float32) * noise_std
    fmri_signals = fmri_signals + noise

    # Step 4: Z-score normalize each voxel (standard fMRI preprocessing)
    mean = fmri_signals.mean(axis=0, keepdims=True)
    std = fmri_signals.std(axis=0, keepdims=True) + 1e-8
    fmri_signals = (fmri_signals - mean) / std

    return (
        torch.tensor(fmri_signals),
        torch.tensor(clip_embeddings)
    )


# ─────────────────────────────────────────────
# Dataset class: pairs fMRI signals with CLIP embeddings
# ─────────────────────────────────────────────

class BrainDataset(Dataset):
    """
    PyTorch Dataset that pairs fMRI voxel patterns with CLIP embeddings.

    Each sample is:
        x = fMRI signal vector  → shape (n_voxels,)
        y = CLIP embedding      → shape (embedding_dim,)

    The model learns: f(x) ≈ y

    Args:
        fmri_data:         Tensor of shape (N, n_voxels)
        clip_embeddings:   Tensor of shape (N, embedding_dim)
        image_ids:         Optional list of image identifiers for retrieval
    """

    def __init__(
        self,
        fmri_data: torch.Tensor,
        clip_embeddings: torch.Tensor,
        image_ids: Optional[list] = None,
    ):
        assert fmri_data.shape[0] == clip_embeddings.shape[0], (
            f"Number of fMRI samples ({fmri_data.shape[0]}) must match "
            f"number of embeddings ({clip_embeddings.shape[0]})"
        )
        self.fmri_data = fmri_data.float()
        self.clip_embeddings = clip_embeddings.float()
        self.image_ids = image_ids or list(range(len(fmri_data)))

    def __len__(self) -> int:
        return len(self.fmri_data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.fmri_data[idx], self.clip_embeddings[idx]

    @property
    def n_voxels(self) -> int:
        return self.fmri_data.shape[1]

    @property
    def embedding_dim(self) -> int:
        return self.clip_embeddings.shape[1]


# ─────────────────────────────────────────────
# High-level factory functions
# ─────────────────────────────────────────────

def create_synthetic_dataloaders(
    n_train: int = 800,
    n_val: int = 100,
    n_test: int = 100,
    n_voxels: int = 4096,
    embedding_dim: int = 512,
    batch_size: int = 32,
    noise_std: float = 0.3,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train/val/test DataLoaders from synthetic fMRI data.

    This is the quickest way to get started — no data downloads needed.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    total = n_train + n_val + n_test
    fmri, embeddings = generate_synthetic_fmri_dataset(
        n_samples=total,
        n_voxels=n_voxels,
        embedding_dim=embedding_dim,
        noise_std=noise_std,
        seed=seed,
    )

    dataset = BrainDataset(fmri, embeddings)
    train_ds, val_ds, test_ds = random_split(
        dataset,
        [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(seed)
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)

    print(f"  Synthetic dataset created:")
    print(f"    Train: {len(train_ds)} samples")
    print(f"    Val:   {len(val_ds)} samples")
    print(f"    Test:  {len(test_ds)} samples")
    print(f"    fMRI voxels: {n_voxels}  |  Embedding dim: {embedding_dim}")

    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────────
# NSD-style real data loader (for future use)
# ─────────────────────────────────────────────

class NSDDataset(Dataset):
    """
    Loader for the Natural Scenes Dataset (NSD).

    HOW TO GET THE NSD DATA:
    1. Register at https://naturalscenesdataset.org
    2. Download the preprocessed betas (brain responses) and stimuli
    3. The betas are stored as HDF5 files; each 'beta' is one trial's
       fMRI response, already normalized to percent signal change

    Expected directory structure:
        nsd_root/
            betas/         ← fMRI responses, one file per subject
                subj01_betas.npy    shape: (n_trials, n_voxels)
            embeddings/    ← precomputed CLIP embeddings
                clip_embeddings.npy shape: (n_images, 512)
            trial_image_idx.npy    ← which image was shown each trial

    NOTE: This class is a template. Exact filenames may vary depending
    on which NSD preprocessing level you download.
    """

    def __init__(self, nsd_root: str, subject: int = 1, split: str = "train"):
        """
        Args:
            nsd_root: Path to downloaded NSD data directory
            subject:  Subject number 1-8
            split:    'train' or 'test'
        """
        self.nsd_root = nsd_root
        subj = f"subj0{subject}"

        # Load fMRI betas: (n_trials, n_voxels)
        beta_path = os.path.join(nsd_root, "betas", f"{subj}_betas.npy")
        self.betas = np.load(beta_path)  # float32

        # Load CLIP embeddings: (n_unique_images, embedding_dim)
        emb_path = os.path.join(nsd_root, "embeddings", "clip_embeddings.npy")
        self.clip_embeddings = np.load(emb_path)

        # Load trial→image mapping: (n_trials,) integer indices
        idx_path = os.path.join(nsd_root, "trial_image_idx.npy")
        self.trial_image_idx = np.load(idx_path)

        # NSD uses first 9000 shared images for test, rest for train
        n_shared_test = 9000  # standard NSD split
        if split == "train":
            mask = self.trial_image_idx >= n_shared_test
        else:
            mask = self.trial_image_idx < n_shared_test

        self.betas = torch.tensor(self.betas[mask], dtype=torch.float32)
        self.trial_image_idx = self.trial_image_idx[mask]

        # Z-score voxels (standard NSD preprocessing step)
        mean = self.betas.mean(dim=0, keepdim=True)
        std  = self.betas.std(dim=0, keepdim=True) + 1e-6
        self.betas = (self.betas - mean) / std

        self.clip_embeddings = torch.tensor(
            self.clip_embeddings, dtype=torch.float32
        )

    def __len__(self) -> int:
        return len(self.betas)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        fmri = self.betas[idx]
        img_idx = self.trial_image_idx[idx]
        clip_emb = self.clip_embeddings[img_idx]
        return fmri, clip_emb
