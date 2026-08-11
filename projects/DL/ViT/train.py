from pathlib import Path
from projects.DL.ViT.visualization import saving_training_plots
from torch.optim.lr_scheduler import LambdaLR

from hydra.utils import get_original_cwd
from hydra.core.hydra_config import HydraConfig
import hydra
import json
import pandas as pd
import os
import torch
from projects.DL.ViT.dataset import (
    train_transform,
    val_transform,
    TomAndJerryDataset,
)
import math
import torch.optim as optim
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset
import logging
from projects.DL.ViT import model
from torchinfo import summary


log = logging.getLogger(__name__)
device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
print(f"Using device: {device}")


def dataset_creation(cfg: DictConfig):
    project_root = Path(get_original_cwd())

    train_path = project_root / cfg.train_dataset_path
    val_path = project_root / cfg.test_dataset_path

    val_transform_ = val_transform
    train_transform_ = train_transform
    train_dataset = TomAndJerryDataset(
        dataset_path=train_path, transform=train_transform_
    )
    val_dataset = TomAndJerryDataset(dataset_path=val_path, transform=val_transform_ )
    train_data_loader = DataLoader(
        train_dataset, batch_size=cfg.batch_size, shuffle=True,  pin_memory=torch.cuda.is_available()
    )
    val_data_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False,pin_memory=torch.cuda.is_available())
    return train_dataset, train_data_loader, val_dataset, val_data_loader


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main_loop(cfg: DictConfig):
    print(f"Current working directory: {os.getcwd()}")
    print(OmegaConf.to_yaml(cfg))
    output_dir = HydraConfig.get().runtime.output_dir
    log.info(f"All artifacts will be saved to: {output_dir}")
    log.info("---- Configuration ----")
    log.info(f"\n{OmegaConf.to_yaml(cfg)}")
    log.info("----------------")

    log.info("Dataset Creation Begin")
    train_dataset, train_data_loader, val_dataset, val_data_loader = dataset_creation(
        cfg=cfg.train
    )
    num_of_classes_in_dataset = len(train_dataset.classes)
    log.info("Dataset creating finished")

    try:
        log.info("Verifying consistency between config and dataset...")
        assert num_of_classes_in_dataset == cfg.model.number_of_classes, (
            f"Mismatch: config expects {cfg.model.number_of_classes} classes, but dataset has {num_of_classes_in_dataset}."
        )
        log.info("✅ Verification successful.")

    except AssertionError as e:
        log.error(f"CONFIGURATION ERROR: {e}")
        import sys

        sys.exit(1)

    log.info("Storing the index vs label mapping for the Current Dataset")
    index_to_class = train_dataset.index_to_class
    mapping_save_path = os.path.join(output_dir, "class_mapping.json")
    with open(mapping_save_path, "w+") as f:
        json.dump(index_to_class, f, indent=4)
    log.info(f"Mapping saved at : {mapping_save_path}")

    log.info("Model Creation Begin")
    vit_model = model.VisionTransformer(
        in_channels=cfg.model.in_channels,
        image_size=cfg.model.image_size,
        patch_size=cfg.model.patch_size,
        number_of_encoder=cfg.model.number_of_encoder,
        embeddings=cfg.model.embedding_dims,
        d_ff_scale=cfg.model.d_ff_scale_factor,
        heads=cfg.model.heads,
        input_dropout_rate=cfg.model.input_dropout_rate,
        attention_dropout_rate=cfg.model.attention_dropout_rate,
        feed_forward_dropout_rate=cfg.model.feed_forward_dropout_rate,
        number_of_classes=cfg.model.number_of_classes,
    ).to(device)
    test_input = torch.randn(
        (
            cfg.train.batch_size,
            cfg.model.in_channels,
            cfg.model.image_size,
            cfg.model.image_size,
        )
    ).to(device)
    log.info("Model Creation Completed.")
    # print(summary(vit_model,input_data= test_input))
    log.info("--- Model Summary ---")
    log.info(summary(vit_model, input_data=test_input))
    log.info("--------------------")

    total_training_steps = cfg.train.epochs * len(train_data_loader)
    num_warmup_steps = int(0.23 * total_training_steps)

    def accuracy_fn(y_pred, y_true):
        preds = torch.argmax(y_pred, dim=1)
        correct = (preds == y_true).sum().item()
        acc = correct / y_true.size(0)
        return acc

    def lr_lambda(current_step: int):
        """Learning Rate schedule."""
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, total_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    optimizer = optim.AdamW(
        vit_model.parameters(),
        lr=cfg.optimizer.lr,
        betas=(cfg.optimizer.beta1, cfg.optimizer.beta2),
        weight_decay=cfg.optimizer.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    scheduler = LambdaLR(optimizer=optimizer, lr_lambda=lr_lambda)

    log.info("MODEL TRAINING BEGINS...")
    train_acc = []
    train_loss = []
    learning_rates = []
    val_acc = []
    val_loss = []
    n_train = len(train_data_loader)
    n_val = len(val_data_loader)
    best_val_acc = 0.0
    for epoch in range(cfg.train.epochs):
        vit_model.train()
        loss_avg = 0
        accuracy_avg = 0
        for image, label in train_data_loader:
            optimizer.zero_grad()
            learning_rates.append(scheduler.get_last_lr()[0])
            image = image.to(device)
            label = label.to(device)
            pred_logits = vit_model(image)
            loss = criterion(pred_logits, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vit_model.parameters(), max_norm=1.0)

            optimizer.step()

            scheduler.step()

            loss_avg += loss.item()
            accuracy_avg += accuracy_fn(pred_logits, label)

        epoch_avg_loss = loss_avg / n_train
        epoch_avg_acc = accuracy_avg / n_train
        train_loss.append(epoch_avg_loss)
        train_acc.append(epoch_avg_acc)

        vit_model.eval()
        val_avg_loss = 0
        val_avg_acc = 0

        with torch.inference_mode():
            for test_images, test_labels in val_data_loader:
                test_images = test_images.to(device)
                test_labels = test_labels.to(device)
                pred_logits = vit_model(test_images)
                loss = criterion(pred_logits, test_labels)

                val_avg_loss += loss.item()
                val_avg_acc += accuracy_fn(pred_logits, test_labels)

        val_epoch_avg_loss = val_avg_loss / n_val
        val_epoch_avg_accuracy = val_avg_acc / n_val
        val_loss.append(val_epoch_avg_loss)
        val_acc.append(val_epoch_avg_accuracy)

        log.info(
            f"Epoch {epoch + 1} | "
            f"train_loss: {epoch_avg_loss:.4f} | train_accuracy: {epoch_avg_acc:.4f} | "
            f"val_loss: {val_epoch_avg_loss:.4f} | val_accuracy: {val_epoch_avg_accuracy:.4f} | "
            f"LR: {scheduler.get_last_lr()[0]:.6f}"
        )

        # storing model for inference at later point of time===== model checkpointing ====
        if val_epoch_avg_accuracy > best_val_acc:
            best_val_acc = val_epoch_avg_accuracy
            model_path = os.path.join(output_dir, "best_model.pt")

            torch.save(vit_model.state_dict(), model_path)
            log.info(
                f"New best model saved {model_path}, with accuracy of {best_val_acc}"
            )

    learning_rates.append(scheduler.get_last_lr()[0])

    log.info("Storing the training artifacts detials")

    data = list(zip(train_loss, train_acc, val_loss, val_acc))
    df = pd.DataFrame(data, columns=["train loss", "train acc", "val loss", "val acc"])

    csv_path = os.path.join(output_dir, "training_history.csv")
    df.to_csv(csv_path, index_label="epoch")
    log.info("Generating Training Plots...")
    saving_training_plots(df, learning_rates, output_dir)
    df = {"learning_rates_per_step": learning_rates}
    df = pd.DataFrame(df)
    csv_path = os.path.join(output_dir, "learning_rates_per_step.csv")
    df.to_csv(csv_path, index_label="steps")

    log.info(f"😎 Training Completed, details stored in {output_dir}")


if __name__ == "__main__":
    main_loop()
