from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.collator import DataCollator
from data.dataset import ImageCaptionDataset
from data.tokenizer import PROMPT_TEMPLATE, tokenize_texts
from data.transforms import get_val_transforms
from evaluation.zero_shot import evaluate_class_prompts
from inference import load_inference_bundle


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a custom SigLIP2-inspired dual encoder on the held-out ImageNet-100 test set."
    )
    parser.add_argument("--bundle", type=Path, required=True, help="Directory containing config.json and model.safetensors")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "dataset")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0, help="Deterministic prefix limit; 0 evaluates the full selected split")
    parser.add_argument("--split", choices=("test",), default="test", help="The experiment exposes only the final held-out test split")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu", "mps"), default="auto")
    parser.add_argument("--report", type=Path, help="JSON report path; default: <bundle>/evaluation.json")
    parser.add_argument("--predictions", type=Path, help="Per-image JSONL path; defaults beside the metrics report")
    parser.add_argument("--print-examples", type=int, default=10, help="Print this many individual image rankings to the terminal")
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    return device


def run_evaluation(
    bundle: str | Path,
    dataset_root: str | Path,
    *,
    batch_size: int = 128,
    num_workers: int = 4,
    max_samples: int = 0,
    device: str = "auto",
    report: str | Path | None = None,
    predictions: str | Path | None = None,
    print_examples: int = 10,
    split: str = "test",
) -> Path:
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if num_workers < 0:
        raise ValueError("num_workers must be >= 0")
    if max_samples < 0:
        raise ValueError("max_samples must be >= 0")
    if print_examples < 0:
        raise ValueError("print_examples must be >= 0")
    if split != "test":
        raise ValueError("This two-way ImageNet-100 experiment supports only split='test'")

    bundle = Path(bundle).expanduser().resolve()
    dataset_root = Path(dataset_root).expanduser().resolve()
    selected_device = choose_device(device)
    model, tokenizer, class_names, config, metadata = load_inference_bundle(bundle, selected_device)

    prompts = [PROMPT_TEMPLATE.format(label=name) for name in class_names]
    class_ids, class_mask = tokenize_texts(tokenizer, prompts, config.max_length)

    split_dir = dataset_root / split
    if not (split_dir / "metadata.jsonl").is_file():
        raise FileNotFoundError(f"Requested ImageNet-100 {split} metadata does not exist: {split_dir}")
    base_dataset = ImageCaptionDataset(
        str(split_dir),
        transform=get_val_transforms(config.image_size),
        tokenizer=tokenizer,
        max_length=config.max_length,
    )
    if base_dataset.class_names != class_names:
        missing_from_dataset = sorted(set(class_names).difference(base_dataset.class_names))
        extra_in_dataset = sorted(set(base_dataset.class_names).difference(class_names))
        raise ValueError(
            f"Inference bundle and {split} dataset have different class mappings. "
            f"missing_from_dataset={missing_from_dataset[:5]}, extra_in_dataset={extra_in_dataset[:5]}"
        )

    total_available = len(base_dataset)
    sample_count = min(max_samples, total_available) if max_samples else total_available
    dataset = Subset(base_dataset, range(sample_count)) if sample_count != total_available else base_dataset
    sample_paths = [str(sample["image"]) for sample in base_dataset.samples[:sample_count]]

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        collate_fn=DataCollator(),
        pin_memory=selected_device.type == "cuda",
        persistent_workers=num_workers > 0,
    )

    report_path = Path(report).expanduser().resolve() if report else bundle / "evaluation.json"
    predictions_path = (
        Path(predictions).expanduser().resolve()
        if predictions
        else report_path.with_name("per_image_predictions.jsonl")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"Evaluating {sample_count:,}/{total_available:,} ImageNet-100 {split} images | "
        f"classes={len(class_names)} | batch={batch_size} | device={selected_device}"
    )
    metrics = evaluate_class_prompts(
        model,
        loader,
        class_ids,
        class_mask,
        class_names,
        {name: index for index, name in enumerate(class_names)},
        selected_device,
        sample_paths=sample_paths,
        predictions_path=predictions_path,
        print_examples=print_examples,
    )
    payload = {
        "model_type": metadata["model_type"],
        "training_step": metadata.get("training_step"),
        "bundle": str(bundle),
        "dataset_split": split,
        "dataset_root": str(dataset_root),
        "prompt_template": metadata.get("prompt_template", PROMPT_TEMPLATE),
        "class_names": class_names,
        "predictions_file": str(predictions_path),
        "metrics": metrics,
    }
    report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n========== IMAGE-NET-100 {split.upper()} RESULTS ==========")
    print(f"Model training step: {metadata.get('training_step', 'unknown')}")
    print(f"Examples: {metrics['num_examples']:,} | class coverage: {metrics['class_coverage']}/{metrics['num_classes']}")
    print(f"Top-1 accuracy: {metrics['top1_accuracy']:.4%}")
    print(f"Top-5 accuracy: {metrics['top5_accuracy']:.4%}")
    print(
        "PAIR (true prompt beats all other class prompts): "
        f"{metrics['pairwise_true_prompt_beats_other_class_prompts']:.4%}"
    )
    print(f"Metrics report: {report_path}")
    print(f"Per-image rankings: {predictions_path}")
    print("Note: per-image scores are cosine similarities, not calibrated probabilities.")
    return report_path


def main():
    args = parse_args()
    run_evaluation(
        bundle=args.bundle,
        dataset_root=args.dataset_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_samples=args.max_samples,
        device=args.device,
        report=args.report,
        predictions=args.predictions,
        print_examples=args.print_examples,
        split=args.split,
    )


if __name__ == "__main__":
    main()
