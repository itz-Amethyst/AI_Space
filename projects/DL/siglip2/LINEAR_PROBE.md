# Frozen-feature linear probe

This is an optional post-training analysis utility. It is not a numbered training phase and does not fine-tune the Phase 1 encoders.

## Procedure

1. Load the Phase 1 weights-only checkpoint and its exported tokenizer/configuration.
2. Freeze the model and extract deterministic 224-pixel center-crop features from the existing train and test splits.
3. Cache two 768-dimensional representations:
   - `projected`: normalized output of `model.encode_image()`.
   - `pooled`: MAP-pooled visual features before `image_proj`.
4. Split the Phase 1 training features per class into 90% probe-train and 10% probe-validation (seed 42).
5. Train a 100-way linear head for each feature type. The encoder, pooling, and projection layers remain frozen.
6. Select a head using probe-validation Top-1, with validation loss as the tie-break, then evaluate the selected heads on the existing test split.

The linear layer has 76,900 trainable parameters. Feature caches are fingerprinted against the source checkpoint, dataset manifest, class order, image size, and evaluation transform.

## Run on Modal

Use the completed Phase 1 run name:

```bash
modal volume ls siglip2-imagenet100 \
  outputs/siglip2-imagenet100-train-test-80-20-main/phase1

modal run train_modal.py \
  --linear-probe \
  --run-name siglip2-imagenet100-train-test-80-20-main
```

The feature caches and reports are written under:

```text
/mnt/siglip2/outputs/<run-name>/linear_probe/
```

The source Phase 1 checkpoint and inference bundle are read-only inputs. Use `--force-recache` to rebuild the feature cache deliberately.

## Evaluation caveat

The probe-validation features come from Phase 1's training split. The Phase 1 encoder has already seen those images, even though the linear head has not. The original test split was also reviewed during earlier error analysis. Treat the results as an exploratory comparison, not as a fresh independent benchmark.

See [`LINEAR_PROBE_RESULTS.md`](LINEAR_PROBE_RESULTS.md) for the recorded results and deployment decision.
