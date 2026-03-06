# 🧠 Brain Decoder: fMRI → Image Reconstruction

A beginner-friendly research implementation of brain-to-image decoding using PyTorch and CLIP.

> **Concept**: When you view an image, your brain's visual cortex activates in a unique pattern.  
> We train a neural network to read that pattern and predict which image you were seeing.

```
fMRI voxels (15,000 numbers)  →  MLP Decoder  →  CLIP embedding (512 numbers)
                                                         ↓
                                              Retrieve closest image
                                              (or generate via diffusion)
```

---

## 📋 Table of Contents
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [How It Works](#-how-it-works)
- [Running the Code](#-running-the-code)
- [Using Real fMRI Data (NSD)](#-using-real-fmri-data-nsd)
- [Extending with Diffusion Models](#-extending-with-diffusion-models)
- [Key Papers](#-key-papers)

---

## ⚡ Quick Start

```bash
# 1. Clone or download this project
cd brain-decoder

# 2. Install dependencies (Python 3.9+ recommended)
pip install -r requirements.txt

# 3. Train on synthetic data (no downloads needed!)
python train.py --model mlp --epochs 50

# 4. Evaluate the trained model
python evaluate.py --checkpoint checkpoints/best_model.pt --visualize

# 5. Explore the interactive notebook
jupyter notebook notebook_demo.ipynb
```

---

## 📁 Project Structure

```
brain-decoder/
│
├── data_loader.py      # Dataset classes, CLIP extractor, synthetic data generator
├── model.py            # Neural network architectures (Linear, MLP, ResidualMLP)
├── train.py            # Training loop with checkpointing and LR scheduling
├── evaluate.py         # Top-K retrieval accuracy and visualizations
├── utils.py            # Metrics, checkpointing, seeding utilities
│
├── notebook_demo.ipynb # Interactive walkthrough of the full pipeline
├── requirements.txt    # Python dependencies
└── README.md           # You are here
```

---

## 🧠 How It Works

### 1. The Problem
fMRI measures brain activity as a **voxel vector** — thousands of numbers representing
blood oxygenation levels across different brain regions. When you view an image,
your visual cortex produces a unique activation pattern.

We want to **decode** that pattern to figure out what image was seen.

### 2. Why CLIP Embeddings?
Instead of predicting raw pixels (which would require a generative model), we predict
**CLIP embeddings** — 512-dimensional vectors that capture the semantic content of images.

Benefits:
- Compact and well-structured representation
- Semantically meaningful (similar images → close embeddings)
- Can directly condition diffusion models for full image generation

### 3. The Model
```
Input: fMRI vector (n_voxels,)
   ↓ Linear → BatchNorm → GELU → Dropout  [hidden layer 1]
   ↓ Linear → BatchNorm → GELU → Dropout  [hidden layer 2]
   ↓ Linear → BatchNorm → GELU → Dropout  [hidden layer 3]
   ↓ Linear
   ↓ L2 Normalize
Output: CLIP embedding (512,)
```

### 4. The Loss Function
We minimize a combination of:
- **MSE loss**: penalizes distance in embedding space
- **Cosine similarity loss**: penalizes angular deviation

### 5. Evaluation: Top-K Retrieval
For each test sample, we predict a CLIP embedding and rank all database images by
cosine similarity. We measure whether the correct image appears in the top 1/5/10 results.

---

## 🚀 Running the Code

### Training

```bash
# Default (MLP, synthetic data, 100 epochs)
python train.py

# Lightweight linear baseline
python train.py --model linear --epochs 50

# Deeper residual network (best for larger datasets)
python train.py --model residual --epochs 200 --n_voxels 8192

# Custom architecture
python train.py --model mlp --hidden_dims 2048 1024 512 --dropout 0.4

# Adjust data size and noise
python train.py --n_train 2000 --n_val 200 --noise_std 0.2

# Resume interrupted training
python train.py --resume checkpoints/best_model.pt
```

### Evaluation

```bash
# Basic evaluation
python evaluate.py --checkpoint checkpoints/best_model.pt

# With visualizations (saves PNG files to outputs/)
python evaluate.py --checkpoint checkpoints/best_model.pt --visualize

# Evaluate a different model type
python evaluate.py --checkpoint checkpoints/best_model.pt --model residual
```

### Output Files

After training and evaluation, the `outputs/` and `checkpoints/` directories will contain:
```
checkpoints/
    best_model.pt          # Best model weights

outputs/
    training_curves.png    # Train/val loss over epochs
    embedding_scatter.png  # Predicted vs true embeddings (PCA)
    retrieval_results.png  # Top-K retrieval visualization
```

---

## 🔬 Using Real fMRI Data (NSD)

The **Natural Scenes Dataset** is the gold standard for brain decoding research.

### Getting the Data
1. Register at [naturalscenesdataset.org](https://naturalscenesdataset.org)
2. Sign the data use agreement
3. Download preprocessed betas for one subject (~10GB per subject)

### Preparing Embeddings
```python
from data_loader import CLIPEmbeddingExtractor
from PIL import Image
import numpy as np

# Load your images
images = [Image.open(f) for f in image_paths]

# Extract CLIP embeddings
extractor = CLIPEmbeddingExtractor(model_name="ViT-B-32", pretrained="openai")
embeddings = extractor.embed_images(images)  # (N, 512)

np.save("nsd_data/embeddings/clip_embeddings.npy", embeddings.numpy())
```

### Using the NSD Loader
```python
from data_loader import NSDDataset
from torch.utils.data import DataLoader

train_ds = NSDDataset(nsd_root="./nsd_data", subject=1, split="train")
test_ds  = NSDDataset(nsd_root="./nsd_data", subject=1, split="test")

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
```

### Training on NSD
```bash
# NSD has ~15,000 voxels per subject
python train.py --model residual --n_voxels 15000 --epochs 200 --batch_size 64
```

---

## 🎨 Extending with Diffusion Models

Once your decoder predicts good CLIP embeddings, plug them into a diffusion model:

```python
# Install: pip install diffusers accelerate
from diffusers import StableUnCLIPImg2ImgPipeline

pipe = StableUnCLIPImg2ImgPipeline.from_pretrained(
    "stabilityai/stable-diffusion-2-1-unclip",
    torch_dtype=torch.float16
).to("cuda")

# Predict CLIP embedding from fMRI
with torch.no_grad():
    predicted_clip = brain_decoder(fmri_sample.to("cuda"))

# Generate image!
image = pipe(image_embeds=predicted_clip, num_inference_steps=30).images[0]
image.save("reconstructed.png")
```

**Architecture of full reconstruction pipeline:**
```
fMRI → MLP Decoder → CLIP embedding
                          ↓
              StableUnCLIP / Versatile Diffusion
                          ↓
                  Reconstructed Image
```

---

## 📚 Key Papers

| Paper | What It Does |
|-------|-------------|
| [MindEye (Scotti et al. 2023)](https://arxiv.org/abs/2305.18274) | CLIP + diffusion on NSD, state-of-the-art |
| [Brain Diffuser (Ozcelik 2023)](https://arxiv.org/abs/2306.11577) | Multi-stage reconstruction |
| [UMBRAE (Zhou et al. 2023)](https://arxiv.org/abs/2312.02205) | Unified brain encoder |
| [NSD (Allen et al. 2022)](https://www.nature.com/articles/s41593-021-00962-x) | The benchmark dataset |
| [CLIP (Radford et al. 2021)](https://arxiv.org/abs/2103.00020) | Image-text embedding space |

---

## 🛠 Troubleshooting

**`CUDA out of memory`**: Reduce `--batch_size` to 16 or 8.

**`Module not found`**: Run `pip install -r requirements.txt` in the project root.

**Low accuracy on synthetic data**: This is expected — synthetic data is designed for
learning the pipeline, not achieving high numbers. Real NSD accuracy can reach 90%+ Top-1 with state-of-the-art models.

**Slow training on CPU**: Use `--epochs 30 --n_train 400` for a quick test run.

---

## 📝 Citation

If you use this project for your research, please cite the NSD paper:

```bibtex
@article{allen2022massive,
  title={A massive 7T fMRI dataset to bridge cognitive neuroscience and AI},
  author={Allen, Emily J and others},
  journal={Nature neuroscience},
  year={2022}
}
```
