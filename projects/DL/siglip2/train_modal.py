from __future__ import annotations

"""One-command Modal runner for the from-scratch ImageNet-100 experiment.

Usage:
    modal run train_modal.py --prepare-only
    modal run train_modal.py --run-name siglip2-imagenet100-train-test-80-20 --resume-mode fresh
    modal run train_modal.py --resume-mode auto
    modal run train_modal.py --linear-probe --run-name siglip2-imagenet100-train-test-80-20-main

Dataset download/extraction runs on CPU first. The A100 is allocated only for
model training, checkpointing, export and the one-time final held-out test.
"""

import json
import os
import re
import sys
from pathlib import Path

import modal

PROJECT_DIR = Path(__file__).resolve().parent
REMOTE_PROJECT_DIR = "/root/siglip2"
VOLUME_NAME = "siglip2-imagenet100"
VOLUME_MOUNT = "/mnt/siglip2"
GPU_TYPE = "A100-40GB"
# Training stops cleanly at 5h10m so checkpoint/export/test can finish inside
# the user's six-hour A100 allocation.
TRAIN_FUNCTION_TIMEOUT_SECONDS = 6 * 60 * 60
PREP_FUNCTION_TIMEOUT_SECONDS = 8 * 60 * 60

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.6.0+cu124",
        "torchvision==0.21.0+cu124",
        index_url="https://download.pytorch.org/whl/cu124",
        extra_index_url="https://pypi.org/simple",
    )
    .pip_install(
        "transformers==4.51.3",
        # hf-xet is installed explicitly because this compatible Hub version is
        # older than the release that bundles hf-xet automatically.
        "huggingface_hub==0.30.2",
        "hf-xet>=1.7.0,<2.0",
        "sentencepiece==0.2.0",
        "pyarrow==19.0.1",
        "Pillow>=10.0,<13.0",
        "numpy>=1.26,<3.0",
        "tqdm>=4.66",
        "safetensors>=0.4.5",
        "wandb==0.31.2",
    )
    .env(
        {
            "PYTHONPATH": REMOTE_PROJECT_DIR,
            "HF_HOME": f"{VOLUME_MOUNT}/hf-home",
            "HF_HUB_CACHE": f"{VOLUME_MOUNT}/hf-home/hub",
            "HF_HUB_DISABLE_XET": "0",
            "HF_XET_LOG_DEST": "/tmp/hf-xet-logs/",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
            "TORCHINDUCTOR_CACHE_DIR": f"{VOLUME_MOUNT}/torchinductor-cache",
        }
    )
    .add_local_dir(
        str(PROJECT_DIR),
        remote_path=REMOTE_PROJECT_DIR,
        ignore=[
            ".git", ".git/**", ".env", ".env/**", ".env.*", ".env.*/**",
            ".venv", ".venv/**", "venv", "venv/**", "dataset", "dataset/**",
            "parquet", "parquet/**", "outputs", "outputs/**", "__pycache__",
            "**/__pycache__/**", ".pytest_cache", ".pytest_cache/**", "*.pyc", "*.zip",
        ],
    )
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
wandb_secret = modal.Secret.from_name("wandb", required_keys=["WANDB_API_KEY"])
app = modal.App(name="siglip2-imagenet100-scratch")


def _set_remote_environment() -> None:
    os.environ["HF_HOME"] = f"{VOLUME_MOUNT}/hf-home"
    os.environ["HF_HUB_CACHE"] = f"{VOLUME_MOUNT}/hf-home/hub"
    os.environ["HF_HUB_DISABLE_XET"] = "0"
    os.environ["HF_XET_LOG_DEST"] = "/tmp/hf-xet-logs/"
    Path("/tmp/hf-xet-logs").mkdir(parents=True, exist_ok=True)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"


def _verify_wandb() -> None:
    if not os.environ.get("WANDB_API_KEY", "").strip():
        raise RuntimeError(
            "W&B is required for this release. Create the Modal Secret named 'wandb' "
            "with WANDB_API_KEY before starting; no A100 training will begin."
        )
    import wandb

    try:
        authenticated = wandb.login(verify=True, prompt=False)
    except Exception as exc:
        raise RuntimeError(
            "W&B authentication failed. Verify the Modal Secret 'wandb' / WANDB_API_KEY "
            "before allocating the A100."
        ) from exc
    if not authenticated:
        raise RuntimeError("W&B did not accept the injected key; training was not started")
    print("W&B credentials verified.")


@app.function(
    image=image,
    # Minimal reservation; no hard limit is imposed. Modal charges max(request, actual use),
    # so CPU and RAM scale to measured consumption instead of an 8-core/12-GiB floor.
    cpu=0.125,
    memory=128,
    timeout=PREP_FUNCTION_TIMEOUT_SECONDS,
    startup_timeout=30 * 60,
    retries=0,
    max_containers=1,
    secrets=[wandb_secret],
    volumes={VOLUME_MOUNT: volume},
)
def prepare_dataset_remote(force: bool = False) -> str:
    """Download and extract ImageNet-100 on CPU without occupying an A100."""
    _set_remote_environment()
    # Reload before importing/authenticating libraries that may initialize
    # Hugging Face/Xet and open files. The Xet log destination is /tmp above.
    volume.reload()
    _verify_wandb()
    import hf_xet

    project_root = Path(REMOTE_PROJECT_DIR)
    if not project_root.is_dir():
        raise RuntimeError(f"Project source mount is missing: {project_root}")
    os.chdir(project_root)
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from train import dataset_is_prepared, download_parquet, parquet_ready, prepare_dataset_if_needed

    dataset_root = Path(VOLUME_MOUNT) / "dataset"
    parquet_root = Path(VOLUME_MOUNT) / "parquet"
    print(f"Hugging Face Xet transport installed: {getattr(hf_xet, '__version__', 'version-unreported')}")
    print("HF_XET_HIGH_PERFORMANCE is deliberately left unset; hf-xet's adaptive defaults avoid over-subscribing the available CPU and RAM.")

    if dataset_is_prepared(dataset_root) and not force:
        info = json.loads((dataset_root / "dataset_info.json").read_text(encoding="utf-8"))
        print(
            f"Verified existing {info['dataset_id']} dataset: "
            f"train={info['train']['samples']:,}, test={info['test']['samples']:,}, "
            f"classes={info['class_count']}"
        )
        print("Verified dataset summary:")
        print(json.dumps({
            "dataset_id": info["dataset_id"],
            "dataset_revision": info["dataset_revision"],
            "source_image_shorter_side_px": info["source_image_shorter_side_px"],
            "model_input_size_px": info["model_input_size_px"],
            "class_count": info["class_count"],
            "class_names": info["class_names"],
            "source_sample_count": info["source_sample_count"],
            "merged_hf_source_partition_counts": {
                key: value["samples"] for key, value in info["source_partitions_merged_before_split"].items()
            },
            "train_samples": info["train"]["samples"],
            "test_samples": info["test"]["samples"],
            "train_per_class_min_max": [min(info["train"]["per_class"].values()), max(info["train"]["per_class"].values())],
            "test_per_class_min_max": [min(info["test"]["per_class"].values()), max(info["test"]["per_class"].values())],
        }, indent=2, ensure_ascii=False))
        return str(dataset_root / "dataset_info.json")

    if not parquet_ready(parquet_root):
        print("Downloading the 18 pinned ImageNet-100 Xet Parquet shards to the Modal Volume...")
        download_parquet(parquet_root)
        # Keep the large download durable if extraction is interrupted.
        volume.commit()
    prepare_dataset_if_needed(dataset_root, parquet_root, force=force)
    if not dataset_is_prepared(dataset_root):
        raise RuntimeError("ImageNet-100 dataset manifest/integrity verification failed")
    volume.commit()
    info = json.loads((dataset_root / "dataset_info.json").read_text(encoding="utf-8"))
    print(
        f"Prepared dataset committed: train={info['train']['samples']:,}, "
        f"test={info['test']['samples']:,}, classes={info['class_count']}"
    )
    print("Verified dataset summary:")
    print(json.dumps({
        "dataset_id": info["dataset_id"],
        "dataset_revision": info["dataset_revision"],
        "source_image_shorter_side_px": info["source_image_shorter_side_px"],
        "model_input_size_px": info["model_input_size_px"],
        "class_count": info["class_count"],
        "class_names": info["class_names"],
        "source_sample_count": info["source_sample_count"],
        "merged_hf_source_partition_counts": {
            key: value["samples"] for key, value in info["source_partitions_merged_before_split"].items()
        },
        "train_samples": info["train"]["samples"],
        "test_samples": info["test"]["samples"],
        "train_per_class_min_max": [min(info["train"]["per_class"].values()), max(info["train"]["per_class"].values())],
        "test_per_class_min_max": [min(info["test"]["per_class"].values()), max(info["test"]["per_class"].values())],
    }, indent=2, ensure_ascii=False))
    return str(dataset_root / "dataset_info.json")


@app.function(
    image=image,
    gpu=GPU_TYPE,
    # Minimal request with no hard cap. The 8 JPEG workers can burst when needed;
    # Modal bills CPU/RAM by actual consumption above these minimum requests.
    cpu=0.125,
    memory=128,
    timeout=TRAIN_FUNCTION_TIMEOUT_SECONDS,
    startup_timeout=30 * 60,
    retries=0,
    max_containers=1,
    secrets=[wandb_secret],
    volumes={VOLUME_MOUNT: volume},
)
def train_remote(
    run_name: str,
    max_steps: int = 0,
    batch_size: int = 0,
    num_workers: int = 0,
    resume_mode: str = "fresh",
    wandb_project: str = "",
    wandb_entity: str = "",
) -> str:
    """Train on the 80% training split, export final weights, and test once."""
    _set_remote_environment()
    # Reload before importing/authenticating libraries that may touch the Volume.
    volume.reload()
    _verify_wandb()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", run_name):
        raise ValueError("run_name must be 1-64 chars using letters, digits, '.', '_' or '-'")
    if resume_mode not in {"fresh", "auto", "resume"}:
        raise ValueError("resume_mode must be fresh, auto or resume")
    if max_steps < 0 or batch_size < 0 or num_workers < 0:
        raise ValueError("max_steps, batch_size and num_workers must be >=0")
    if batch_size not in (0, 256):
        raise ValueError("The one-shot ImageNet-100 profile uses physical batch size 256; do not override it")

    project_root = Path(REMOTE_PROJECT_DIR)
    if not project_root.is_dir():
        raise RuntimeError(f"Project source mount is missing: {project_root}")
    os.chdir(project_root)
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    import torch
    import wandb
    from train import dataset_is_prepared, find_latest_checkpoint, run_training
    from evaluate import run_evaluation

    if not torch.cuda.is_available():
        raise RuntimeError("Modal assigned a GPU but torch.cuda.is_available() is False")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    dataset_root = Path(VOLUME_MOUNT) / "dataset"
    if not dataset_is_prepared(dataset_root, verify_all_images=False):
        raise FileNotFoundError(
            "Verified ImageNet-100 data is missing. Run the normal local entrypoint; "
            "it prepares the dataset in a CPU-only Modal function before allocating the A100."
        )

    output_root = Path(VOLUME_MOUNT) / "outputs" / run_name
    phase_output = output_root / "phase1"
    phase_output.mkdir(parents=True, exist_ok=True)
    latest_checkpoint = find_latest_checkpoint(phase_output)
    existing = list(phase_output.iterdir())
    if latest_checkpoint is not None and resume_mode in {"auto", "resume"}:
        run_manifest_path = phase_output / "run_manifest.json"
        if not run_manifest_path.is_file():
            raise RuntimeError(
                "Refusing to resume a checkpoint without the two-way ImageNet-100 run manifest. "
                "Use a new run name with --resume-mode fresh."
            )
        existing_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        expected_split_policy = "stratified_80_20_over_combined_131689_huggingface_source_examples"
        expected_checkpoint_policy = (
            "final_training_state_no_validation; held-out test is never used for selection"
        )
        if (
            existing_manifest.get("split_policy") != expected_split_policy
            or existing_manifest.get("checkpoint_selection") != expected_checkpoint_policy
        ):
            raise RuntimeError(
                "Refusing to resume a checkpoint created under a different dataset split or checkpoint policy. "
                "Use --run-name siglip2-imagenet100-train-test-80-20 --resume-mode fresh."
            )
    if resume_mode == "fresh":
        if existing:
            raise FileExistsError(
                f"Fresh run directory is not empty: {phase_output}. Use a new --run-name, "
                "or choose --resume-mode auto/resume to continue the existing run."
            )
        resume_checkpoint = None
        no_resume = True
    elif resume_mode == "resume":
        if latest_checkpoint is None:
            raise FileNotFoundError(f"--resume-mode resume requested but no checkpoint exists in {phase_output}")
        resume_checkpoint = latest_checkpoint
        no_resume = False
    else:  # auto
        if latest_checkpoint is None and existing:
            raise RuntimeError(
                f"--resume-mode auto found existing artifacts but no resumable checkpoint in {phase_output}. "
                "Refusing to silently restart; inspect the directory and use a new run name with --resume-mode fresh."
            )
        resume_checkpoint = latest_checkpoint
        no_resume = latest_checkpoint is None

    print("=" * 76)
    print("FROM-SCRATCH SIGLIP2-INSPIRED IMAGENET-100 TRAINING")
    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA: {torch.version.cuda}")
    print(f"Dataset: {dataset_root} | pinned manifest verified")
    print(f"Output: {phase_output} | resume_mode={resume_mode} | checkpoint={resume_checkpoint}")
    print("Encoders: random initialization | tokenizer only: Google SigLIP2 tokenizer")
    print("Objective: class-aware multi-positive sigmoid loss + 0.25 class-prompt CE")
    print("Split: train/test only (stratified 80/20 over all 131,689 source examples); no validation split or validation checkpoint selection.")
    print("Input pipeline: torchvision C++ JPEG decode + padding-aware CUDA augmentation")
    print("DataLoader: 8 workers, prefetch_factor=2, pin_memory=True, out-of-order delivery")
    print("Text encoder: 100 unique class prompts/step; repeated per-image class captions are gathered")
    print("Modal CPU/RAM: 0.125-core / 128-MiB minimum request, no hard cap; billed by active usage")
    print("Phase 2 EMA/masked/local-global objectives are disabled for this six-hour baseline.")
    print("=" * 76)

    args = type("TrainingArgs", (), {})()
    args.config = "imagenet100"
    args.phase = 1
    args.max_steps = max_steps if max_steps > 0 else None
    args.batch_size = batch_size if batch_size > 0 else None
    args.grad_accum = None
    args.output_dir = output_root
    args.dataset_root = dataset_root
    args.parquet_root = Path(VOLUME_MOUNT) / "parquet"
    args.num_workers = num_workers if num_workers > 0 else None
    args.eval_every = None
    args.save_every = None
    args.log_every = None
    args.profile_steps = None
    args.compile_model = False
    args.prepare_data = False
    args.skip_data_prep = True
    args.no_resume = no_resume
    args.resume_from = resume_checkpoint
    args.fresh = False
    args.phase2_init_from = None
    args.device = "cuda"
    args.wandb = True
    args.no_wandb = False
    args.wandb_project = wandb_project or "siglip2-imagenet100-from-scratch"
    args.wandb_entity = wandb_entity or os.environ.get("WANDB_ENTITY") or None
    args.wandb_run_name = f"{run_name}-phase1"
    args.wandb_group = run_name

    result_dir = run_training(args, checkpoint_callback=volume.commit)
    volume.commit()
    print(f"Final-training-state inference bundle: {result_dir}")

    # The stratified 20% holdout is evaluated once after training and is never
    # used for optimizer, early-stopping, or checkpoint-selection decisions.
    evaluation_dir = phase_output / "evaluation"
    test_report = evaluation_dir / "test_metrics.json"
    test_predictions = evaluation_dir / "test_predictions.jsonl"
    report_path = run_evaluation(
        bundle=result_dir,
        dataset_root=dataset_root,
        batch_size=128,
        num_workers=4,
        max_samples=0,
        device="cuda",
        report=test_report,
        predictions=test_predictions,
        print_examples=20,
        split="test",
    )
    test_payload = json.loads(report_path.read_text(encoding="utf-8"))
    test_metrics = test_payload["metrics"]
    metrics_for_wandb = {
        "test/top1": float(test_metrics["top1_accuracy"]),
        "test/top5": float(test_metrics["top5_accuracy"]),
        "test/pair": float(test_metrics["pairwise_true_prompt_beats_other_class_prompts"]),
        "test/examples": int(test_metrics["num_examples"]),
        "test/class_coverage": int(test_metrics["class_coverage"]),
    }
    # Keep final test results in a separate W&B run; test metrics never influence
    # optimizer updates or checkpoint selection.
    test_run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=f"{run_name}-final-test",
        group=run_name,
        job_type="final-held-out-test",
        resume="never",
        mode="online",
        config={
            "dataset": "ImageNet-100",
            "split": "stratified_20pct_holdout_from_combined_131689_source_examples",
            "training_split": "stratified_80pct_of_combined_source",
            "checkpoint": str(Path(result_dir) / "model.safetensors"),
            "checkpoint_selection": "final_training_state_no_validation",
        },
    )
    test_run.log(metrics_for_wandb)
    for key, value in metrics_for_wandb.items():
        test_run.summary[key] = value
    test_run.summary["model_training_step"] = test_payload.get("training_step")
    test_run.finish()
    volume.commit()
    print(
        f"Held-out ImageNet-100 test: Top-1={test_metrics['top1_accuracy']:.4%}, "
        f"Top-5={test_metrics['top5_accuracy']:.4%}, examples={test_metrics['num_examples']:,}"
    )
    print(f"Test report: {test_report}")
    return str(result_dir)


@app.function(
    image=image,
    gpu=GPU_TYPE,
    cpu=0.125,
    memory=128,
    timeout=2 * 60 * 60,
    startup_timeout=30 * 60,
    retries=0,
    max_containers=1,
    volumes={VOLUME_MOUNT: volume},
)
def evaluate_remote(
    run_name: str,
    split: str = "test",
    batch_size: int = 128,
    num_workers: int = 4,
    max_samples: int = 0,
    print_examples: int = 20,
) -> str:
    """Re-evaluate the saved bundle on the final held-out test split only."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", run_name):
        raise ValueError("Invalid run_name")
    if split != "test":
        raise ValueError("This experiment has no validation split; split must be 'test'")
    _set_remote_environment()
    volume.reload()
    project_root = Path(REMOTE_PROJECT_DIR)
    os.chdir(project_root)
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    import torch
    from evaluate import run_evaluation

    if not torch.cuda.is_available():
        raise RuntimeError("Modal evaluator requires CUDA")
    torch.set_num_threads(1)
    dataset_root = Path(VOLUME_MOUNT) / "dataset"
    phase_output = Path(VOLUME_MOUNT) / "outputs" / run_name / "phase1"
    bundle_dir = phase_output / "inference"
    report_dir = phase_output / "evaluation"
    report_path = report_dir / f"{split}_metrics.json"
    predictions_path = report_dir / f"{split}_predictions.jsonl"
    result = run_evaluation(
        bundle=bundle_dir,
        dataset_root=dataset_root,
        batch_size=batch_size,
        num_workers=num_workers,
        max_samples=max_samples,
        device="cuda",
        report=report_path,
        predictions=predictions_path,
        print_examples=print_examples,
        split=split,
    )
    volume.commit()
    return str(result)


@app.function(
    image=image,
    gpu=GPU_TYPE,
    cpu=0.125,
    memory=128,
    timeout=2 * 60 * 60,
    startup_timeout=30 * 60,
    retries=0,
    max_containers=1,
    volumes={VOLUME_MOUNT: volume},
)
def linear_probe_remote(
    run_name: str,
    phase1_checkpoint: str = "",
    feature_batch_size: int = 128,
    feature_workers: int = 8,
    probe_epochs: int = 50,
    probe_batch_size: int = 2048,
    probe_learning_rate: float = 1e-2,
    probe_weight_decay: float = 1e-2,
    validation_fraction: float = 0.10,
    early_stopping_patience: int = 12,
    seed: int = 42,
    force_recache: bool = False,
) -> str:
    """Run the reversible frozen-feature classifier experiment on an A100."""
    _set_remote_environment()
    volume.reload()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", run_name):
        raise ValueError("run_name must be 1-64 chars using letters, digits, '.', '_' or '-'")
    if feature_batch_size < 1 or feature_workers < 0 or probe_batch_size < 1:
        raise ValueError("Feature/probe batch sizes must be positive and feature_workers non-negative")
    if probe_epochs < 1 or early_stopping_patience < 1:
        raise ValueError("probe_epochs and early_stopping_patience must be positive")

    project_root = Path(REMOTE_PROJECT_DIR)
    if not project_root.is_dir():
        raise RuntimeError(f"Project source mount is missing: {project_root}")
    os.chdir(project_root)
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    import torch
    from train import dataset_is_prepared
    from linear_probe import run_linear_probe

    if not torch.cuda.is_available():
        raise RuntimeError("Modal assigned a GPU but torch.cuda.is_available() is False")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    dataset_root = Path(VOLUME_MOUNT) / "dataset"
    if not dataset_is_prepared(dataset_root, verify_all_images=False):
        raise FileNotFoundError(
            "The verified schema-v4 ImageNet-100 train/test dataset is missing. "
            "Run the project's normal CPU-only --prepare-only check before linear-probe experiment."
        )

    checkpoint_path = phase1_checkpoint.strip() or None
    if checkpoint_path is not None:
        candidate = Path(checkpoint_path).expanduser()
        if not candidate.is_absolute():
            candidate = Path(VOLUME_MOUNT) / candidate
        checkpoint_path = str(candidate)

    print("=" * 76)
    print("SIGLIP2 IMAGENET-100 — LINEAR PROBE")
    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA: {torch.version.cuda}")
    print(f"Volume: {VOLUME_NAME} at {VOLUME_MOUNT}")
    print(f"Run name: {run_name}")
    print("No W&B secret is required for this probe-only stage; progress and reports are saved to the Volume.")
    print("The Phase 1 checkpoint and Phase 1 inference files remain read-only inputs.")
    print("=" * 76)

    result = run_linear_probe(
        run_name=run_name,
        volume_root=VOLUME_MOUNT,
        phase1_checkpoint=checkpoint_path,
        feature_batch_size=feature_batch_size,
        feature_workers=feature_workers,
        probe_epochs=probe_epochs,
        probe_batch_size=probe_batch_size,
        probe_learning_rate=probe_learning_rate,
        probe_weight_decay=probe_weight_decay,
        validation_fraction=validation_fraction,
        early_stopping_patience=early_stopping_patience,
        seed=seed,
        force_recache=force_recache,
        device="cuda",
        commit_callback=volume.commit,
    )
    volume.commit()
    print(f"linear-probe experiment artifacts committed: {result}")
    return str(result)


@app.local_entrypoint()
def main(
    run_name: str = "siglip2-imagenet100-train-test-80-20",
    resume_mode: str = "fresh",
    max_steps: int = 0,
    batch_size: int = 0,
    num_workers: int = 0,
    wandb_project: str = "siglip2-imagenet100-from-scratch",
    wandb_entity: str = "",
    force_data_prep: bool = False,
    prepare_only: bool = False,
    linear_probe: bool = False,
    phase1_checkpoint: str = "",
    feature_batch_size: int = 128,
    feature_workers: int = 8,
    probe_epochs: int = 50,
    probe_batch_size: int = 2048,
    probe_learning_rate: float = 1e-2,
    probe_weight_decay: float = 1e-2,
    validation_fraction: float = 0.10,
    early_stopping_patience: int = 12,
    seed: int = 42,
    force_recache: bool = False,
) -> None:
    """Prepare/train Phase 1, or launch the separate frozen-feature linear-probe experiment."""
    if linear_probe:
        if prepare_only or force_data_prep:
            raise ValueError("linear-probe experiment reuses the already prepared dataset; do not combine it with prepare-only or force-data-prep")
        print("Starting linear-probe experiment directly; no dataset download/rebuild or Phase 1 training will be launched.")
        result = linear_probe_remote.remote(
            run_name=run_name,
            phase1_checkpoint=phase1_checkpoint,
            feature_batch_size=feature_batch_size,
            feature_workers=feature_workers,
            probe_epochs=probe_epochs,
            probe_batch_size=probe_batch_size,
            probe_learning_rate=probe_learning_rate,
            probe_weight_decay=probe_weight_decay,
            validation_fraction=validation_fraction,
            early_stopping_patience=early_stopping_patience,
            seed=seed,
            force_recache=force_recache,
        )
        print(f"linear-probe experiment completed. Results and checkpoints: {result}")
        return

    if resume_mode not in {"fresh", "auto", "resume"}:
        raise ValueError("resume_mode must be fresh, auto or resume")
    if batch_size not in (0, 256):
        raise ValueError("batch_size must be 0 (profile default) or 256")
    print(f"Modal Volume V2: {VOLUME_NAME!r} mounted at {VOLUME_MOUNT}")
    print("Step 1/2: verify/download/extract ImageNet-100 on CPU (no A100 allocated)...")
    manifest_path = prepare_dataset_remote.remote(force=force_data_prep)
    print(f"Verified dataset manifest: {manifest_path}")
    if prepare_only:
        print("Preparation-only mode complete: no A100 was allocated and no training was submitted.")
        print("Review the dataset summary above before launching the production command without --prepare-only.")
        return
    print("Step 2/2: start A100-40GB training, final weights export and one-time held-out test...")
    bundle = train_remote.remote(
        run_name=run_name,
        max_steps=max_steps,
        batch_size=batch_size,
        num_workers=num_workers,
        resume_mode=resume_mode,
        wandb_project=wandb_project,
        wandb_entity=wandb_entity,
    )
    print(f"Training and held-out test completed. Inference bundle: {bundle}")
