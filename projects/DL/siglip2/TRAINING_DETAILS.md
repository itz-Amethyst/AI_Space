# Training and dataset details

This note records the settings used for the completed ImageNet-100 Phase 1 run. The authoritative configuration is `configs/imagenet100_a100.py`; the Modal image and runner are defined in `train_modal.py`.

## Dataset

- Source: `clane9/imagenet-100`
- Revision: `dd6859fcd34d100536a604f715357462f829bcf5`
- Source records: 126,689 from `train` and 5,000 from `validation`
- Split: pooled source records, then class-stratified 80/20 split with seed 42
- Prepared roles: `train/` and `test/` only
- Approximate counts: 105,351 train and 26,338 test
- Source image copy: 160-pixel shorter side; model input: 224 × 224

The source `validation` name records where those examples came from. It does not create an experiment validation split. The ImageNet-100 release does not run validation or early stopping, and the test split is evaluated after training.

## Phase 1 recipe

| Setting | Value |
|---|---:|
| Vision tower | 12 layers, width 768, 12 heads |
| Text tower | 12 layers, width 768, 12 heads |
| Patch size | 16 × 16 |
| Input size | 224 × 224 |
| Projection size | 768 |
| Physical batch | 256 |
| Epoch target | 80 |
| Optimizer | AdamW |
| Learning rate | `8e-5` |
| Weight decay | `0.05` |
| Warmup | 5% |
| Precision | BF16 |
| Gradient clipping | `1.0` |
| Loss | SigLIP + `0.25 ×` class-prompt cross entropy |
| GPU | A100 40 GB |

Training encodes the 100 unique class prompts once per step and gathers the text rows for each image. This is equivalent to encoding the repeated class captions for this dataset, where captions are fixed by class, and reduces redundant text-tower work. On CUDA, JPEG decoding is performed by DataLoader workers and stochastic image augmentation is performed on the GPU.

The production Modal image pins Python 3.12, PyTorch 2.6.0 + CUDA 12.4, torchvision 0.21.0 + CUDA 12.4, Transformers 4.51.3, Hugging Face Hub 0.30.2, SentencePiece 0.2.0, and PyArrow 19.0.1. The local Modal client version is pinned separately in `requirements-modal.txt`.

## Checkpoints

The run writes full resumable checkpoints every five epochs. The final artifacts are:

- `final.pt`: weights-only model checkpoint.
- `checkpoint-final.pt`: final full training state.
- `checkpoint-<step>.pt`: periodic full training states, retaining the latest two.
- `inference/`: exported weights, config, and tokenizer state.
- `evaluation/`: final test metrics and predictions.

Do not use a weights-only file to resume optimizer state. Use a full `checkpoint-<step>.pt` or `checkpoint-final.pt` for resuming.

## Reproducibility notes

The split seed, source revision, split metadata, model configuration, and training settings are saved with the prepared dataset and run manifest. The class-aware sampler uses a deterministic epoch seed. The loader uses out-of-order batch delivery to reduce worker stalls, so a resumed run restores the sampler epoch and training state but does not promise bit-for-bit batch-arrival replay.

The saved test result was later reviewed during error analysis and linear-probe exploration. It is useful for comparing project iterations, but it should not be presented as a fresh, untouched benchmark.

## Phase 2 status

The trainer includes the EMA teacher, masked-patch loss, and local-to-global objective. These components are configured for Phase 2 but have not been trained end to end for this release. See the Phase 2 section in the README before starting a continuation.
