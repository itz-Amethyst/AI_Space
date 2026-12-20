# Remote inference demo

The project runs Streamlit on the local machine and performs model inference in a Modal class service. The UI does not load PyTorch or the model checkpoint locally.

## What runs where

| Local machine | Modal |
|---|---|
| Streamlit UI and image preview | SigLIP2-inspired model |
| Modal SDK calls and service status | T4 GPU inference |
| Result tables and attention plots | Phase 1 inference bundle and held-out test images |

The service uses the Phase 1 weights from the existing Modal Volume `siglip2-imagenet100` (Volume V2). The default run is `siglip2-imagenet100-train-test-80-20-main`.

## Required files on the Volume

```text
/mnt/siglip2/
├── dataset/test/
│   ├── images/
│   └── metadata.jsonl
└── outputs/<run-name>/phase1/
    ├── final.pt
    ├── inference/
    │   ├── model.safetensors
    │   ├── config.json
    │   └── tokenizer/
    └── evaluation/test_metrics.json
```

The service checks that `final.pt` is a weights-only checkpoint and that its optimizer step and checkpoint identity match the exported inference bundle. It also checks the saved test report. The service reads from the Volume; it does not update the training artifacts.

## Local setup

Use Python 3.12 and the Modal profile that has access to the existing Volume:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-modal-demo.txt
python -m modal setup
```

The project pins the local Modal client to `1.7.1`. The service uses the Modal Python SDK to deploy and look up its class; it does not depend on resolving a `modal` executable through `PATH`. Before importing Modal, the code sets the image-builder version to `2025.06` so an obsolete builder value in a saved profile does not break deployment.

Start the UI from the repository root:

```bash
python -m streamlit run streamlit_app.py
```

The default Modal environment is `main`. To use another environment, set it before starting Streamlit:

```bash
export SIGLIP_MODAL_ENVIRONMENT=<environment-name>
```

## Deploy or update the service

Streamlit attempts to find the named App/class and deploys it through the Python SDK only when it is missing. To deploy explicitly or force an update:

```bash
python deploy_modal_inference.py --environment main --force
```

The deployed resources are:

- App: `siglip2-imagenet100-demo-inference`
- Class: `SigLIPInference`
- Volume: `siglip2-imagenet100` (V2), mounted at `/mnt/siglip2`
- GPU: one NVIDIA T4
- Maximum containers: one

The first inference request after scale-down may take longer while the container starts, reloads the Volume, loads the checkpoint, and prepares text features.

## UI features

1. **Upload image** — send an image to Modal and view the top-k class ranking.
2. **Held-out test browser** — browse the test samples by class and classify a selected sample.
3. **Random test batch** — sample and classify up to 12 test images.
4. **Model and benchmark** — view the saved Phase 1 metrics, model configuration, and checkpoint identity.

The attention view reports final vision-block self-attention and MAP-pooling attention. These are internal model diagnostics. They are not calibrated confidence values, object masks, or causal explanations.

## Stop the service

After a demo, stop the app to prevent further inference calls until it is needed again:

```bash
python -m modal app stop -y siglip2-imagenet100-demo-inference
```

Stopping the app does not delete the Volume or its checkpoints. Check current [Modal pricing](https://modal.com/pricing) before running the service for an extended period.

## Known limitation

A live deployment requires the user's Modal credentials, workspace, Volume, and permissions. Source-level tests cannot verify those account-specific resources. The service has not been deployed from this source archive.
