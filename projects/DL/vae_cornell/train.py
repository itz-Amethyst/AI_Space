from projects.DL.vae_cornell.data_loader.preprocess import CornellDataModule

import argparse
import collections
import os
import sys

import numpy as np
import torch

import projects.DL.vae_cornell.model.loss as module_loss
import projects.DL.vae_cornell.model.model as module_arch

from projects.DL.vae_cornell.parse_config import ConfigParser
from projects.DL.vae_cornell.trainer.trainer import Trainer
from projects.DL.vae_cornell.utils import prepare_device


SEED = 123

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def main(config):
    logger = config.get_logger("train")

    raw_root = "./dataset/raw"
    image_root = "./dataset/Images"

    dm = CornellDataModule(
        raw_root=raw_root,
        image_root=image_root,
        image_size=(224, 224),
        batch_size=18,
        num_workers=4,
        test_size=0.2,
        random_state=42,
    )

    dm.preprocess()

    train_loader, test_loader = dm.setup()

    x_train = dm.x_train
    x_test = dm.x_test

    print("=" * 80)
    print("DATASET")
    print("=" * 80)
    print(f"Image directory: {image_root}")
    print(f"Training images: {len(x_train)}")
    print(f"Validation images: {len(x_test)}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(test_loader)}")
    print("=" * 80)
    print()
    print()

    model = config.init_obj(
        "arch",
        module_arch
    )

    logger.info(model)

    device, device_ids = prepare_device(
        config["n_gpu"]
    )

    model = model.to(device)

    if len(device_ids) > 1:
        model = torch.nn.DataParallel(
            model,
            device_ids=device_ids
        )

    criterion = getattr(
        module_loss,
        config["loss"]
    )

    trainable_params = filter(
        lambda p: p.requires_grad,
        model.parameters()
    )

    optimizer = config.init_obj(
        "optimizer",
        torch.optim,
        trainable_params,
    )

    lr_scheduler = config.init_obj(
        "lr_scheduler",
        torch.optim.lr_scheduler,
        optimizer,
    )

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        config=config,
        device=device,
        x_train=x_train,
        x_test=x_test,
        valid_data_loader=None,
        lr_scheduler=lr_scheduler,
        train_batch_size=18,
        test_batch_size=18,
        num_workers=4,
    )

    trainer.train()


if __name__ == "__main__":
    print("Current sys.path:")

    for path in sys.path:
        print(path)

    print()
    print("PYTHONPATH environment variable:")
    print(os.environ.get("PYTHONPATH"))

    parser = argparse.ArgumentParser(
        description="Train Vanilla VAE on Cornell dataset"
    )

    parser.add_argument(
        "-c",
        "--config",
        default=None,
        type=str,
        help="Path to configuration file",
    )

    parser.add_argument(
        "-r",
        "--resume",
        default=None,
        type=str,
        help="Path to checkpoint",
    )

    parser.add_argument(
        "-d",
        "--device",
        default=None,
        type=str,
        help="GPU indices to enable",
    )

    CustomArgs = collections.namedtuple(
        "CustomArgs",
        "flags type target"
    )

    options = [
        CustomArgs(
            ["--lr", "--learning_rate"],
            type=float,
            target="optimizer;args;lr",
        ),
        CustomArgs(
            ["--bs", "--batch_size"],
            type=int,
            target="data_loader;args;batch_size",
        ),
    ]

    config = ConfigParser.from_args(
        parser,
        options,
    )

    main(config)
