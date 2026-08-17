# Convolutional Variational Autoencoder for Image Reconstruction

A PyTorch implementation of a convolutional **Variational Autoencoder (VAE)** for learning compact latent representations of images and reconstructing them from those representations.

This project is primarily an implementation and learning project focused on understanding how a VAE works end-to-end: image preprocessing, convolutional encoding, probabilistic latent representations, the reparameterization trick, decoding, ELBO optimization, checkpointing, TensorBoard monitoring, and inference.

The current experiment uses the **Cornell Grasping Dataset** and focuses on image reconstruction. The repository intentionally uses a straightforward convolutional VAE rather than a highly optimized or state-of-the-art image generation architecture.

---

## Inference

The repository includes `inference.py` for reconstructing individual images using a trained checkpoint.

The repository provides two inference scripts:

- `inference.py` for reconstructing and inspecting a single image.
- `sample.py` for randomly selecting multiple images and generating reconstruction examples for qualitative evaluation.

The basic command is:

```bash
python inference.py \
    --checkpoint path/to/model_best.pth \
    --image path/to/image.png
```

For example:

```bash
python inference.py \
    --checkpoint ../saved/models/VAE_Cornell/<experiment>/model_best.pth \
    --image dataset_samples/Images/pcd0478r_preprocessed_7.png
```

The inference script:

1. Loads the trained checkpoint.
2. Loads the input image.
3. Resizes it to `224 × 224`.
4. Converts it to a tensor.
5. Runs the image through the VAE.
6. Produces the reconstruction.
7. Displays the original and reconstructed images.
8. Saves the resulting images for later inspection.
9. Prints useful latent statistics such as the ranges of `mu` and `logvar`.

The reconstruction is the primary qualitative diagnostic of this project. A decreasing numerical loss does not necessarily mean that fine image details are being reconstructed well.


### Reconstruction Examples

Each image shows the original input on the left and the corresponding VAE reconstruction on the right.

| Input Image | VAE Reconstruction |
| :---------: | :----------------: |
| <img src="./plotting/dataset_samples/Images/15_pcd0149r_preprocessed_4.png" width="250"> | <img src="./plotting/dataset_samples/Reconstructed/15_pcd0149r_preprocessed_4_reconstructed.png" width="250"> |
| <img src="./plotting/dataset_samples/Images/20_pcd0111r_preprocessed_3.png" width="250"> | <img src="./plotting/dataset_samples/Reconstructed/20_pcd0111r_preprocessed_3_reconstructed.png" width="250"> |

The inference process can be summarized as:

```text
Input Image
     │
     ▼
Preprocessing
     │
     ▼
Trained VAE
     │
     ▼
Latent Representation
     │
     ▼
Decoder
     │
     ▼
Reconstruction
```

---

## Overview

A conventional autoencoder learns a deterministic mapping:

$$
x \rightarrow z \rightarrow \hat{x}
$$

where $x$ is the input image, $z$ is the compressed representation, and $\hat{x}$ is the reconstruction.

A VAE instead represents the latent space probabilistically. The encoder predicts the parameters of a Gaussian distribution:

$$
q_\phi(z|x)
===========

\mathcal{N}
\left(
\mu(x),
\operatorname{diag}(\sigma^2(x))
\right)
$$

A latent sample is obtained using the reparameterization trick:

$$
z = \mu + \sigma \odot \epsilon,
\qquad
\epsilon \sim \mathcal{N}(0,I)
$$

The decoder maps the sampled latent representation back into image space:

$$
z \rightarrow \hat{x}
$$

This allows the model to learn image reconstructions while maintaining a structured latent space that can also be sampled.

The implementation follows the original Variational Autoencoder framework introduced by Kingma and Welling.

---

# Project Goals

This project focuses on:

* Implementing a convolutional Vanilla VAE in PyTorch.
* Learning a compact probabilistic latent representation of images.
* Reconstructing `224 × 224` RGB images.
* Understanding the encoder, latent distribution, reparameterization trick, and decoder.
* Monitoring training through TensorBoard.
* Saving checkpoints and retaining the best model according to validation loss.
* Providing standalone inference for visual inspection of reconstructions.

The project also serves as a foundation for experimenting with different latent dimensions, reconstruction objectives, architectural changes, and perceptual reconstruction losses.

---

# Dataset

The project uses the **Cornell Grasping Dataset**.

The current data pipeline expects prepared images in:

```text
dataset/
└── Images/
```

The prepared images used in the current baseline are resized to:

```text
224 × 224
```

and converted to tensors in the range:

```text
[0, 1]
```

The VAE does not use class labels. Each image is both the input and the reconstruction target:

```text
image
  │
  ├───────────────┐
  │               │
  ▼               │
Encoder           │
  │               │
  ▼               │
latent z          │
  │               │
  ▼               │
Decoder           │
  │               │
  ▼               │
reconstruction ───┘
```

## Object-Level Train/Validation Split

The dataset is split by **object identity** rather than simply splitting individual image files.

This is important because multiple views of the same physical object can exist in the dataset. Randomly splitting individual images could therefore place different views of the same object in both training and validation sets.

The split instead follows:

```text
Objects
   │
   ├── Training objects
   │      └── Training images
   │
   └── Validation objects
          └── Validation images
```

The current configuration uses a validation fraction of `20%`.

---

# Image Preprocessing

The baseline intentionally uses a simple preprocessing pipeline:

```text
Input image
    │
    ▼
Resize to 224 × 224
    │
    ▼
Convert to RGB
    │
    ▼
Tensor
    │
    ▼
[0, 1]
```

The baseline does **not** apply CLAHE or additional contrast enhancement.

Earlier experiments included CLAHE and contrast preprocessing. These transformations were removed from the baseline to avoid unnecessarily changing the image distribution while establishing a clean VAE reconstruction baseline.

The `CornellDataModule` checks whether `dataset/Images` already contains prepared images. If they exist, they are used directly. Otherwise, the preprocessing pipeline can generate the resized images into that directory.

---

# Architecture

The model is a convolutional Vanilla VAE.

The input is an RGB image with resolution:

```text
3 × 224 × 224
```

The encoder progressively reduces spatial resolution while increasing the number of feature channels:

```text
Input
3 × 224 × 224
        │
        ▼
Conv2d
32 × 112 × 112
        │
        ▼
Conv2d
64 × 56 × 56
        │
        ▼
Conv2d
128 × 28 × 28
        │
        ▼
Conv2d
256 × 14 × 14
        │
        ▼
Conv2d
512 × 7 × 7
        │
        ▼
Flatten
        │
        ├──────────────┐
        ▼              ▼
      μ(x)          log σ²(x)
        │              │
        └──────┬───────┘
               ▼
      Reparameterization
               │
               ▼
          z ∈ R^128
               │
               ▼
          Linear layer
               │
               ▼
        512 × 7 × 7
               │
               ▼
      ConvTranspose2d
        256 × 14 × 14
               │
               ▼
        128 × 28 × 28
               │
               ▼
         64 × 56 × 56
               │
               ▼
         32 × 112 × 112
               │
               ▼
      Final decoder layer
               │
               ▼
         3 × 224 × 224
```

The overall architecture is:

```text
Input
  │
  ▼
Convolutional Encoder
  │
  ├── μ
  └── log variance
         │
         ▼
 Reparameterization
         │
         ▼
      Latent z
         │
         ▼
   Linear Projection
         │
         ▼
Transposed-Convolutional Decoder
         │
         ▼
Reconstructed Image
```

The convolutional bottleneck compresses the input image into a **128-dimensional latent representation** before decoding it back to image space.

---

# Latent Representation

The encoder produces two vectors:

```text
μ
logvar
```

These represent the mean and log-variance of the Gaussian posterior for each input image.

The standard deviation is calculated from the log-variance:

$$
\sigma =
\exp
\left(
\frac{1}{2}\log\sigma^2
\right)
$$

A latent vector is then sampled using the reparameterization trick:

$$
z =
\mu +
\sigma \odot \epsilon,
\qquad
\epsilon \sim \mathcal{N}(0,I)
$$

Here, `logvar` refers to the logarithm of the variance, $\log\sigma^2$.

This sampling formulation allows gradients to flow through the stochastic latent representation during training.

For the current experiment:

```text
Input image:       3 × 224 × 224
Latent vector:     128 dimensions
```

The latent representation is therefore a highly compressed representation of the input image rather than a direct copy of its pixels.

---

# Loss Function

The VAE uses a reconstruction objective together with KL regularization.

The implementation follows the **β-VAE** formulation:

$$
\mathcal{L}_{\beta}
===================

\mathbb{E}*{q*\phi(z|x)}
\left[
\log p_\theta(x|z)
\right]
-------

\beta
D_{KL}
\left(
q_\phi(z|x)\parallel p(z)
\right)
$$

The reconstruction term encourages the decoder to reproduce the input image, while the KL term encourages the learned latent distribution to remain close to the prior:

$$
p(z)=\mathcal{N}(0,I)
$$

Higher $\beta$ values increase the weight of the KL term, forcing the latent distribution to match the prior more closely and potentially producing more structured or disentangled representations.

In implementation terms, because training minimizes a loss rather than maximizes the ELBO, the objective is expressed as a reconstruction loss plus a β-weighted KL divergence.

### Loss Scaling

During development, the original implementation used a reconstruction loss with a full-batch sum:

```python
MSELoss(reduction="sum")
```

For a batch of 18 images at `224 × 224` resolution, this produces millions of pixel-wise error terms. The resulting gradients became extremely large and caused numerical instability and CUDA memory pressure.

The loss was therefore reformulated so that the reconstruction and KL terms are computed on a per-sample basis and combined with an explicit KL weighting factor `β`.

The current implementation of the exact scaling and `β` value is defined in:

```text
model/loss.py
```

This keeps the experimental loss configuration in the implementation rather than duplicating it as a hard-coded README claim.

---

# Training Stability

Several practical stability measures are part of the current training setup.

### Gradient Clipping

Gradients are clipped before the optimizer update:

```python
torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=5.0,
)
```

This helps prevent a single unstable update from causing the latent statistics or model parameters to diverge.

### Decoder Output Range

The dataset is represented in:

```text
[0, 1]
```

so the decoder uses a sigmoid output:

```python
nn.Sigmoid()
```

This keeps reconstructed images in the same numerical range as the input.

### Validation Monitoring

The trainer monitors:

```text
val_loss
```

and saves the best checkpoint whenever the validation loss improves.

---

# Training Configuration

The main configuration is stored in:

```text
config.json
```

The important parameters of the documented baseline are:

| Parameter         |     Setting | Purpose                     |
| ----------------- | ----------: | --------------------------- |
| `latent_dims`     |       `128` | Latent representation size  |
| `in_channels`     |         `3` | RGB input                   |
| Image size        | `224 × 224` | Input resolution            |
| Optimizer         |      `Adam` | Optimization algorithm      |
| Learning rate     |    `0.0001` | Initial learning rate       |
| Weight decay      |       `0.0` | L2 regularization           |
| AMSGrad           |      `true` | Adam variant                |
| Epochs            |        `20` | Training duration           |
| Number of workers |         `4` | DataLoader workers          |
| TensorBoard       |      `true` | Experiment visualization    |
| Monitored metric  |  `val_loss` | Checkpoint selection metric |
| Scheduler         |    `StepLR` | Learning-rate scheduler     |
| Scheduler step    |        `50` | Scheduler interval          |
| Scheduler gamma   |       `0.1` | Scheduler decay             |

The current training entry point constructs its own `CornellDataModule` and passes the datasets to `Trainer`. Therefore, the `data_loader` section of `config.json` should be treated as configuration metadata rather than the source of every DataLoader parameter used by the trainer.

The current `Trainer` explicitly uses:

```text
train_batch_size = 18
test_batch_size  = 18
```

---

# TensorBoard Monitoring

TensorBoard is enabled in the current configuration:

```json
"tensorboard": true
```

The training logs are stored under the configured experiment log directory, for example:

```text
saved/log/
```

Start TensorBoard with:

```bash
tensorboard --logdir saved/log
```

The training dashboard records scalar metrics such as:

```text
epoch/train_loss
epoch/val_loss
epoch/learning_rate
```

It also logs input and reconstruction images:

```text
train/input
train/reconstruction

valid/input
valid/reconstruction

reconstruction/input
reconstruction/output
reconstruction/input_vs_output
```

These visualizations are particularly useful for determining whether decreasing loss corresponds to actual improvements in reconstruction quality.

---

# Checkpoints

Checkpoints are managed by `BaseTrainer`.

Depending on the configured experiment directory, the training process maintains checkpoints such as:

```text
checkpoint-epoch1.pth
checkpoint-epoch2.pth
...
model_best.pth
```

The most important checkpoint is:

```text
model_best.pth
```

It corresponds to the best validation loss observed during training.

Therefore, the final epoch is not automatically considered the best model.

For example:

```text
Epoch 16 → val_loss = 390.2
Epoch 17 → val_loss = 365.8
Epoch 18 → val_loss = 351.0  ← best
Epoch 19 → val_loss = 357.2
Epoch 20 → val_loss = 360.5
```

In this situation, `model_best.pth` corresponds to epoch 18.

---

# Resuming Training

Training can be resumed from a saved checkpoint:

```bash
python train.py \
    --config config.json \
    --resume path/to/checkpoint.pth
```

The checkpoint contains model parameters, optimizer state, training epoch, and monitoring information, allowing training to continue rather than starting from scratch.

---

# Running the Project

## Installation

Clone the repository and install its dependencies:

```bash
git clone <YOUR_REPOSITORY_URL>
cd vae_cornell

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

A CUDA-capable PyTorch installation is recommended when training on an NVIDIA GPU.

---

# Preparing the Dataset

Place prepared `224 × 224` RGB images under:

```text
dataset/
└── Images/
```

For example:

```text
dataset/
└── Images/
    ├── pcd0001r_preprocessed_1.png
    ├── pcd0001r_preprocessed_2.png
    ├── pcd0002r_preprocessed_1.png
    └── ...
```

The current data module detects existing images in `dataset/Images` and uses them directly.

If the directory does not contain prepared images, configure the raw dataset location in `train.py`; the preprocessing pipeline can then resize the raw images and populate `dataset/Images`.

---

# Training

The basic training command is:

```bash
python train.py --config config.json
```

The training pipeline is:

```text
dataset/Images
       │
       ▼
object-level train/validation split
       │
       ├───────────────┐
       ▼               ▼
   Training        Validation
       │               │
       ▼               ▼
     VAE             VAE
       │               │
       ▼               ▼
 training loss    validation loss
       │               │
       └───────┬───────┘
               ▼
        TensorBoard
               │
               ▼
        Best checkpoint
```

---

# Results

The current documented experiment uses the following baseline configuration:

```text
Input resolution:       224 × 224
Latent dimensions:      128
Encoder channels:       [32, 64, 128, 256, 512]
Decoder channels:       [512, 256, 128, 64, 32]
Optimizer:              Adam
Learning rate:          1e-4
Batch size:             18
Epochs:                 20
Validation split:       20%
```

The best checkpoint observed in the completed baseline run was saved from:

```text
Epoch: 18
```

with a recorded validation loss of approximately:

```text
351.04
```

This value should be interpreted only within the context of the current loss implementation and its reduction/scaling choices. It is **not presented as a standardized benchmark score**.

Qualitatively, the trained VAE was able to reconstruct the overall structure and location of objects in many images. More visually complicated objects could lose high-frequency details, thin structures, and sharp edges during reconstruction.

This behavior is expected to some degree from a compact convolutional VAE and is an important direction for improving reconstruction quality.

---

# Limitations

### Reconstruction Detail

The VAE can reconstruct the overall structure of an image, but complicated objects may lose fine details and sharp boundaries.

This is a common challenge with pixel-wise reconstruction objectives and compact latent representations.

### Reconstruction Quality vs. Latent Regularization

Increasing the KL contribution can make the latent space more regularized, but excessive regularization can reduce the amount of image-specific information retained in the latent representation.

The reconstruction quality therefore depends on balancing the reconstruction objective with the KL term.

### Reconstruction Objective

The current reconstruction objective is based on pixel-level reconstruction loss combined with KL regularization.

Perceptual losses, SSIM-based objectives, multi-scale reconstruction objectives, and other alternatives have not yet been systematically evaluated.

### Architecture

The model is intentionally a relatively straightforward convolutional VAE.

More advanced architectures could potentially improve reconstruction fidelity, including residual blocks, richer spatial bottlenecks, larger latent representations, alternative upsampling strategies, hierarchical latent variables, and perceptual reconstruction losses.

---

# References

1. **Diederik P. Kingma and Max Welling.**
   *Auto-Encoding Variational Bayes.*
   International Conference on Learning Representations, 2014.
   https://arxiv.org/abs/1312.6114

2. **Diederik P. Kingma and Max Welling.**
   *An Introduction to Variational Autoencoders.*
   Foundations and Trends in Machine Learning, 2019.
   https://arxiv.org/abs/1906.02691

3. **Hussein Sheikho.**
   *Variational Autoencoders (VAEs).*
   HackMD.
   https://hackmd.io/@husseinsheikho/pytorch-4A

4. **AntixK.**
   *PyTorch-VAE: A Collection of Variational Autoencoders in PyTorch.*
   https://github.com/AntixK/PyTorch-VAE

5. **Victorresque et al.**
   *PyTorch Template Project.*
   https://github.com/victoresque/pytorch-template
