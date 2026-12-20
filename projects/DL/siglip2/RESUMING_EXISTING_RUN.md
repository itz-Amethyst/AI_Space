# Resume the Phase 1 A100 run

These instructions apply to the existing run:

```text
siglip2-imagenet100-train-test-80-20-main
```

## 1. Check whether the Modal app is still running

The original job was started with `modal run -d`. Check its status before launching another trainer:

```bash
modal app list
modal app info <APP_ID>
modal app logs <APP_ID> --tail 150
```

Do not start a second trainer against the same run directory while the first one is active.

## 2. Check the last committed checkpoint

```bash
modal volume ls siglip2-imagenet100 \
  outputs/siglip2-imagenet100-train-test-80-20-main/phase1
```

The ImageNet-100 training set has 411 full batches per epoch at physical batch size 256. Full checkpoints are written every five epochs, or 2,055 optimizer steps. Expected boundaries include:

| Epoch | Optimizer step |
|---:|---:|
| 50 | 20,550 |
| 55 | 22,605 |
| 60 | 24,660 |
| 65 | 26,715 |

The trainer retains the latest two numbered checkpoints. A checkpoint is durable only after the completed file appears in the Volume listing; a queued-save log message is not enough.

If the run stopped before the next checkpoint was committed, resume from the latest committed file. Work since that checkpoint will be replayed.

## 3. Resume with the same run name

```bash
modal run -d train_modal.py \
  --run-name siglip2-imagenet100-train-test-80-20-main \
  --resume-mode resume
```

Use `resume`, not `fresh`. The strict resume mode fails when no valid full checkpoint exists rather than silently starting from random initialization. The runner also checks that the saved run manifest matches the train/test-only dataset protocol.

The trainer restores model weights, optimizer and scheduler state, scaler state, Python and PyTorch RNG state, and the next sampler epoch. W&B run metadata is reused when the project, entity, run name, and group match the saved run.

## 4. What to expect after resuming

- The optimizer step and cosine schedule continue from the checkpoint.
- The five-epoch checkpoint interval and Phase 1 configuration remain unchanged.
- Updates after the latest committed checkpoint are replayed.
- Batch arrival order may differ because the production DataLoader uses out-of-order delivery. Resume restores the sampler epoch, but does not promise bit-for-bit replay of every batch arrival.
- Metrics logged after the durable checkpoint may remain in `metrics.jsonl` or W&B even though their optimizer updates were not committed. These records do not change the restored model state.

Never run two trainers against the same Modal output directory.
