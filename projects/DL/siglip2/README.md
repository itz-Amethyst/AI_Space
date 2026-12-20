# A custom SigLIP2-inspired model trained on ImageNet-100

This repository contains a vision–language model implemented from scratch and trained on **ImageNet-100**. It follows the main ideas behind SigLIP: separate image and text encoders, normalized embeddings, and a pairwise sigmoid contrastive objective. The project also adds a supervised class-prompt loss for the 100 ImageNet classes.

This is a **custom SigLIP2-inspired implementation**, not Google's official SigLIP 2 model or a reproduction of its published training run. The vision and text encoders were initialized randomly. The SigLIP 2 tokenizer was reused; pretrained encoder weights were not.

> **Training status**
>
> - **Phase 1 — complete:** from-scratch dual-encoder training, inference export, and ImageNet-100 evaluation.
> - **Phase 2 — implemented, not trained:** EMA teacher, masked-patch loss, and local-to-global feature alignment are in the codebase for a future continuation. There is no Phase 2 checkpoint or Phase 2 result in this release.
>
> The frozen-feature linear probe is kept as a separate analysis utility. It is not a training phase.

## Project at a glance

![High-level project overview](assets/readme_overview.png)

The overview image is an early project sketch. Some of its numeric callouts describe an earlier configuration; the released model and training settings are listed below and in [`configs/imagenet100_a100.py`](configs/imagenet100_a100.py).

| Item | Released Phase 1 setup |
|---|---|
| Dataset | ImageNet-100, pinned Hugging Face revision |
| Split | Class-stratified 80/20 train/test, seed 42 |
| Source examples | 131,689 pooled from the source `train` and `validation` partitions |
| Approximate split size | 105,351 train / 26,338 test |
| Image input | 224 × 224 RGB |
| Vision tower | 12-layer ViT-B/16-style encoder, width 768, 12 heads |
| Text tower | Custom 12-layer transformer, width 768 |
| Pooling | Learned multi-head attention pooling (MAP) |
| Projection size | 768 |
| Parameters | Approximately 188.1 million |
| Training device | One NVIDIA A100 40 GB through Modal |
| Precision | BF16 |
| Training target | 80 epochs |
| Objective | Multi-positive SigLIP loss + 0.25 × class-prompt cross entropy |

Exact split counts and the source revision are stored in the generated `dataset/dataset_info.json` and the run manifest. The approximate counts above are not a replacement for those files.

## Architecture

The model has two independently parameterized encoders. Both produce token sequences, use learned MAP pooling to obtain a single representation, and project that representation into the shared embedding space.

### Vision encoder

![Vision transformer architecture](assets/visual_arch.png)

The vision tower uses a 16 × 16 convolutional patch embedding followed by 12 transformer blocks. For a 224 × 224 image, it processes **196 patch tokens**. A learned MAP query pools the final patch features before projection.

The drawing is a design sketch and includes a class-token path. The released implementation does **not** prepend a class token; it uses the 196 patch tokens and the MAP pooling module in [`models/vision_transformer.py`](models/vision_transformer.py) and [`models/map_pooling.py`](models/map_pooling.py).

### Text encoder

![Text transformer architecture](assets/text_arch.png)

The text tower embeds token IDs, adds learned positional embeddings, applies 12 transformer blocks, and uses its own MAP pooling and projection layers. Class prompts follow the template:

```text
a photo of a {class_name}
```

The tokenizer comes from `google/siglip2-so400m-patch16-256` at the revision pinned in the configuration. The project builds a compact vocabulary from the tokens used by its prompts. The text encoder itself is custom and randomly initialized.

The text diagram is also a design sketch. In the released code, `TextAttention` applies the tokenizer's padding mask; it does not apply a causal attention mask. The implementation in [`models/text_transformer.py`](models/text_transformer.py) is the source of truth.

### Contrastive and class-prompt objectives

For each physical batch, the model creates a square image/text similarity matrix. Samples with the same class label are positive pairs; pairs from different classes are negative pairs. The SigLIP loss is reduced over all batch pairs and divided by the batch size, rather than by the number of matrix elements.

The total Phase 1 loss is:

\[
\mathcal{L} = \mathcal{L}_{\text{SigLIP}} + 0.25\,\mathcal{L}_{\text{class}}
\]

The class loss is a 100-way cross-entropy objective over the encoded class prompts. This gives the model a direct class-discrimination signal alongside the image–text alignment objective.

## Dataset and evaluation protocol

The dataset preparation code uses [`clane9/imagenet-100`](https://huggingface.co/datasets/clane9/imagenet-100) at revision `dd6859fcd34d100536a604f715357462f829bcf5`.

The original Hugging Face `train` and `validation` partitions are pooled before splitting. A deterministic, class-stratified **80/20 split** is then created with seed `42`. The original `validation` label is retained only as source provenance; it is not an experiment validation set. The prepared dataset contains only:

```text
dataset/
├── train/
│   ├── images/
│   └── metadata.jsonl
├── test/
│   ├── images/
│   └── metadata.jsonl
└── dataset_info.json
```

There is no validation loop or validation-selected `best.pt` in the ImageNet-100 Phase 1 run. The released weights come from the final training checkpoint; the held-out test split is evaluated after training. The preparation code rejects older three-way manifests and stale `val/` or `validation/` directories.

The image files, downloaded Parquet shards, generated manifests, and model checkpoints are not included in this repository. They are created during dataset preparation or stored in the Modal Volume; the pinned source revision and preparation code make that process repeatable without committing large experiment artifacts.

The upstream dataset copy has already been resized to a 160-pixel shorter side. The training pipeline produces 224 × 224 inputs; upsampling does not restore detail lost in the source images.

## Phase 1 training

The production configuration is defined in [`configs/imagenet100_a100.py`](configs/imagenet100_a100.py). Its main settings are:

| Setting | Value |
|---|---:|
| Physical batch size | 256 |
| Epoch target | 80 |
| Peak learning rate | `8e-5` |
| Optimizer | AdamW |
| Weight decay | `0.05` |
| Warmup | 5% of the schedule |
| Scheduler | Cosine decay |
| Gradient clipping | `1.0` |
| Precision | BF16 |
| Checkpoint interval | Every 5 epochs |
| DataLoader workers | 8 |
| GPU augmentation | Enabled |

![Phase 1 training configuration](assets/training_setting.png)

The production Modal image pins Python 3.12, PyTorch 2.6.0 with CUDA 12.4, torchvision 0.21.0, Transformers 4.51.3, and the other training dependencies in [`train_modal.py`](train_modal.py). The A100 preflight checks the production batch, BF16 forward/backward pass, optimizer-state allocation, and resumable-checkpoint snapshot before the training loop starts.

### Training curve and compute records

![Recorded SigLIP training loss](assets/siglip_loss.jpeg)

This plot shows the recorded training-loss trace. It is useful for following optimization, but it is not a test-accuracy curve and should not be read as a measure of generalization.

![Modal training resource metrics](assets/modal_gpu_metrics.jpeg)

This image is a snapshot of the Modal resource dashboard during project runs. It is included as a record of the remote training environment, not as a hardware benchmark or a guarantee of utilization on another run.

## Phase 1 result

The saved Phase 1 report records the following ImageNet-100 test metrics:

| Metric | Result |
|---|---:|
| Top-1 accuracy | **62.7420%** |
| Top-5 accuracy | **79.2961%** |

These are the results reported by this project, not a claim that the model matches Google's published SigLIP 2 benchmark. The test split was later examined during error analysis and the optional linear-probe comparison, so it should be treated as a development/evaluation result rather than a completely untouched benchmark.

The model is a closed-set classifier for the 100 classes in this dataset. It is not an object detector, an open-vocabulary classifier, or a general-purpose image understanding model.

## Phase 2 — EMA continuation (implemented, not trained)

Phase 2 adds an EMA teacher built from the Phase 1 visual representation path. The training code includes:

- An EMA copy of the visual encoder, MAP pooling, and image projection (`models/emamodel.py`).
- Masked-patch feature prediction (`losses/masked_patch.py`).
- Local-view to teacher-global alignment (`losses/local_global.py`).
- The student-side local and masked projection heads (`models/siglip2.py`).
- Phase 2 training logic and hyperparameters in [`training/trainer.py`](training/trainer.py) and the model configs.

The ImageNet-100 configuration sets an EMA decay of `0.996`, a mask ratio of `0.5`, two student local views, and separate weights for the auxiliary losses. **These components have not been trained end to end for this release.** There is no Phase 2 checkpoint, evaluation score, or claimed improvement.

The generic local training entry point exposes `--phase 2`. The current Modal launcher is configured for the completed Phase 1 run; it does not provide a dedicated remote Phase 2 entry point. After preparing the dataset and making the Phase 1 weights available locally, a continuation can be started with:

```bash
python train.py \
  --config imagenet100 \
  --phase 2 \
  --fresh \
  --skip-data-prep \
  --output-dir outputs/<run-name> \
  --phase2-init-from outputs/<run-name>/phase1/final.pt \
  --device cuda
```

This starts a new Phase 2 optimizer/scheduler state from the Phase 1 weights. It does not resume a Phase 2 run. Review the Phase 2 configuration and available GPU memory before launching it.

## Optional analysis: frozen-feature linear probe

[`linear_probe.py`](linear_probe.py) extracts frozen Phase 1 visual features and trains small 100-way linear heads on top of them. It does not update the image encoder, text encoder, or SigLIP objective. It is retained as a separate analysis utility, not as another project phase. See [`LINEAR_PROBE.md`](LINEAR_PROBE.md) for the procedure and [`LINEAR_PROBE_RESULTS.md`](LINEAR_PROBE_RESULTS.md) for the recorded comparison.

For this run, neither probe improved Top-1 over the Phase 1 zero-shot baseline. The pooled-feature probe improved Top-5, but it was not selected for the final demo.

## Inference demo

The repository includes a Streamlit interface running locally and a Modal class service that performs inference on a T4 GPU. The service loads the Phase 1 inference bundle and test-set samples from the existing Modal Volume; the laptop does not need the training dataset or CUDA PyTorch installation.

![Streamlit inference interface](assets/streamlit.png)

The screenshot is an interface preview from development. The current app provides four tabs: image upload, held-out test browser, random test batch, and model/benchmark information. Attention displays are internal diagnostics, not calibrated saliency maps or causal explanations.

See [`INFERENCE_DEMO_GUIDE.md`](INFERENCE_DEMO_GUIDE.md) for setup and deployment. The short setup is:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-modal-demo.txt
python -m modal setup
python -m streamlit run streamlit_app.py
```

The inference service deploys through the Modal Python SDK. To deploy or refresh it explicitly:

```bash
python deploy_modal_inference.py --environment main --force
```

The default Modal environment is `main`. The service expects the existing Volume `siglip2-imagenet100` and the Phase 1 run directory described in the inference guide.

## Reproducing Phase 1

The supported production path is Modal. It uses the pinned remote image in `train_modal.py`, a Modal Volume V2 named `siglip2-imagenet100`, and a W&B secret named `wandb` containing `WANDB_API_KEY`.

1. Install the local Modal client:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements-modal.txt
   python -m modal setup
   ```

2. Make sure the Modal workspace has the `wandb` secret with `WANDB_API_KEY`. The Modal preparation and training functions both verify this secret before starting.

3. Prepare the dataset on CPU without allocating the A100:

   ```bash
   modal run train_modal.py --prepare-only
   ```

4. Start Phase 1 training:

   ```bash
   modal run -d train_modal.py \
     --run-name siglip2-imagenet100-train-test-80-20-main \
     --resume-mode fresh
   ```

5. For an interrupted run, inspect the committed files in the Volume and resume with the same run name:

   ```bash
   modal run -d train_modal.py \
     --run-name siglip2-imagenet100-train-test-80-20-main \
     --resume-mode resume
   ```

Do not start two trainers against the same run directory. A checkpoint is durable only after it appears in the Volume. See [`RESUMING_EXISTING_RUN.md`](RESUMING_EXISTING_RUN.md) before resuming an existing run.

## Checkpoints and output layout

The Modal Volume stores the completed run under:

```text
/mnt/siglip2/outputs/<run-name>/
├── phase1/
│   ├── final.pt                  # weights-only Phase 1 checkpoint
│   ├── checkpoint-final.pt       # full resumable training state
│   ├── checkpoint-<step>.pt      # periodic resumable checkpoints
│   ├── run_manifest.json
│   ├── metrics.jsonl
│   ├── inference/
│   │   ├── model.safetensors
│   │   ├── config.json
│   │   └── tokenizer/
│   └── evaluation/
│       ├── test_metrics.json
│       └── test_predictions.jsonl
└── linear_probe/                 # optional analysis outputs, when run
```

`final.pt` contains model weights for evaluation and export. `checkpoint-final.pt` and the periodic `checkpoint-*.pt` files contain the optimizer and training state needed to resume. They are not interchangeable.

## Repository structure

```text
.
├── assets/                      # figures and screenshots used in this README
├── configs/                     # debug, local, A10, A100, and ImageNet-100 profiles
├── data/                        # ImageNet-100 preparation, tokenizer, dataset, transforms
├── evaluation/                  # zero-shot classification and retrieval metrics
├── losses/                      # SigLIP and Phase 2 auxiliary objectives
├── models/                      # vision/text encoders, MAP pooling, EMA, dual encoder
├── tests/                       # unit and regression tests
├── training/                    # trainer, checkpointing, scheduler, W&B, Modal helpers
├── README.md                    # project overview, results, setup, and file guide
├── TRAINING_DETAILS.md          # exact dataset and Phase 1 training protocol
├── INFERENCE_DEMO_GUIDE.md      # local Streamlit and remote Modal setup
├── RESUMING_EXISTING_RUN.md     # safe resume procedure for the A100 run
├── LINEAR_PROBE.md              # optional frozen-feature analysis procedure
├── LINEAR_PROBE_RESULTS.md      # recorded linear-probe comparison
├── train.py                     # local Phase 1 / Phase 2 training entry point
├── train_modal.py               # Modal dataset preparation and Phase 1 training
├── evaluate.py                  # standalone checkpoint evaluation
├── inference.py                 # inference bundle export and loading
├── linear_probe.py              # optional frozen-feature analysis utility
├── modal_inference.py           # remote Modal inference service
├── modal_service_manager.py     # deploy/lookup through Modal's Python SDK
├── modal_sdk_compat.py          # Modal SDK and image-builder compatibility checks
├── deploy_modal_inference.py    # explicit inference service deployment
├── streamlit_app.py             # local demo UI for remote inference
├── debug.py                     # small synthetic forward/backward smoke test
├── check_modal_sdk.py           # local Modal SDK diagnostic
├── requirements.txt             # local training/runtime dependencies (except PyTorch)
├── requirements-modal.txt       # pinned local Modal SDK
├── requirements-modal-demo.txt  # local inference UI dependencies
├── requirements-optional.txt    # optional W&B dependency
└── requirements-dev.txt         # test and development dependencies
```

## Main files

| File or directory | Purpose |
|---|---|
| `models/` | Model architecture and EMA teacher |
| `losses/` | Contrastive and Phase 2 auxiliary losses |
| `data/` | ImageNet-100 preparation, tokenization, loading, augmentation |
| `configs/imagenet100_a100.py` | Released ImageNet-100 training profile |
| `train.py` | Local training for Phase 1 or the untrained Phase 2 path |
| `train_modal.py` | Modal data preparation and Phase 1 A100 run |
| `evaluate.py`, `evaluation/` | Test evaluation and retrieval metrics |
| `inference.py` | Bundle export and loading |
| `modal_inference.py` | Remote T4 service and test-sample access |
| `streamlit_app.py` | Browser-based inference UI |
| `tests/` | Model, data, checkpoint, evaluation, and Modal wiring tests |

## Development checks

Run the test suite from the repository root:

```bash
PYTHONPATH=. pytest -q
python -m compileall -q .
```

A small synthetic forward/backward check is also available:

```bash
python debug.py --device cpu
```

The synthetic check does not download the dataset or train a checkpoint. For local training, install `requirements.txt` after installing a matching PyTorch/torchvision pair. For tests, use `pip install -r requirements-dev.txt` (it includes the base requirements and pytest). Install `requirements-optional.txt` only when using W&B. A successful local test run does not replace a real Modal deployment or A100 execution check.

## Scope and limitations

- The model is trained from scratch; only the tokenizer is reused.
- The reported result is for the 100 known ImageNet classes.
- The experiment has train and test splits only; there is no separate validation split.
- Phase 2 is implemented but has not been trained or evaluated.
- The optional linear probe did not improve Phase 1 Top-1 and is not used by the demo.
- Modal deployment requires access to the named Volume, workspace, and secrets. A live deployment cannot be verified from a source checkout alone.
