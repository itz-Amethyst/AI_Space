from pathlib import Path
from torchvision.utils import make_grid
from projects.DL.vae_cornell.base import BaseTrainer
# from projects.DL.vae_cornell.data_loader.data_loaders import Data
from torch.utils.data import DataLoader
from projects.DL.vae_cornell.utils import inf_loop, MetricTracker
import torch
import numpy as np

class Trainer(BaseTrainer):
    def __init__(
        self,
        model,
        criterion,
        optimizer,
        config,
        device,
        x_train,
        x_test,
        valid_data_loader=None,
        lr_scheduler=None,
        train_batch_size=18,
        test_batch_size=18,
        num_workers=4,
        len_epoch=None,
    ):
        super().__init__(
            model,
            criterion,
            optimizer,
            config,
        )

        self.config = config
        self.device = device
        self.lr_scheduler = lr_scheduler

        self.data_loader = DataLoader(
            x_train,
            batch_size=train_batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        self.valid_data_loader = DataLoader(
            x_test,
            batch_size=test_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        if len_epoch is None:
            self.len_epoch = len(self.data_loader)
        else:
            self.data_loader = self._inf_loop(
                self.data_loader
            )
            self.len_epoch = len_epoch

        self.do_validation = (
            self.valid_data_loader is not None
        )

        self.log_step = max(
            1,
            int(np.sqrt(train_batch_size)),
        )

        self.train_metrics = MetricTracker(
            "loss",
            writer=self.writer,
        )

        self.valid_metrics = MetricTracker(
            "loss",
            writer=self.writer,
        )

        self._visual_input = None
        self._visual_reconstruction = None

    def _inf_loop(self, data_loader):
        while True:
            for batch in data_loader:
                yield batch

    def _log_epoch_parameters(self, epoch):
        self.writer.set_step(
            epoch,
            "epoch",
        )

        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue

            self.writer.add_histogram(
                f"parameters/{name}",
                parameter.detach().cpu(),
                bins="auto",
            )

            if parameter.grad is not None:
                self.writer.add_histogram(
                    f"gradients/{name}",
                    parameter.grad.detach().cpu(),
                    bins="auto",
                )

    def _log_epoch_reconstruction(self, epoch):
        if (
            self._visual_input is None
            or self._visual_reconstruction is None
        ):
            return

        self.writer.set_step(
            epoch,
            "epoch",
        )

        input_grid = make_grid(
            self._visual_input,
            nrow=8,
            normalize=True,
        )

        reconstruction_grid = make_grid(
            self._visual_reconstruction,
            nrow=8,
            normalize=True,
        )

        comparison_grid = make_grid(
            torch.cat(
                [
                    self._visual_input,
                    self._visual_reconstruction,
                ],
                dim=0,
            ),
            nrow=8,
            normalize=True,
        )

        self.writer.add_image(
            "reconstruction/input",
            input_grid,
        )

        self.writer.add_image(
            "reconstruction/output",
            reconstruction_grid,
        )

        self.writer.add_image(
            "reconstruction/input_vs_output",
            comparison_grid,
        )

    def _log_epoch_scalars(
        self,
        epoch,
        train_loss,
        val_loss,
    ):
        self.writer.set_step(
            epoch,
            "epoch",
        )

        self.writer.add_scalar(
            "epoch/train_loss",
            train_loss,
        )

        self.writer.add_scalar(
            "epoch/val_loss",
            val_loss,
        )

        self.writer.add_scalar(
            "epoch/learning_rate",
            self.optimizer.param_groups[0]["lr"],
        )

    def _train_epoch(self, epoch):
        self.model.train()
        self.train_metrics.reset()

        for batch_idx, data in enumerate(
            self.data_loader
        ):
            data = data.to(
                self.device,
                non_blocking=True,
            )

            self.optimizer.zero_grad(
                set_to_none=True
            )

            output, mu, logvar = self.model(
                data
            )

            loss = self.criterion(
                output,
                data,
                mu,
                logvar,
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite training loss detected "
                    f"at epoch {epoch}, "
                    f"batch {batch_idx}: "
                    f"{loss.item()}"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=5.0,
            )

            self.optimizer.step()

            global_step = (
                (epoch - 1) * self.len_epoch
                + batch_idx
            )

            self.writer.set_step(
                global_step,
                "train",
            )

            self.train_metrics.update(
                "loss",
                loss.item(),
            )

            if batch_idx % self.log_step == 0:
                self.logger.debug(
                    "Train Epoch: {} {} Loss: {:.6f}".format(
                        epoch,
                        self._progress(batch_idx),
                        loss.item(),
                    )
                )

                self.writer.add_image(
                    "train/input",
                    make_grid(
                        data.detach().cpu(),
                        nrow=8,
                        normalize=True,
                    ),
                )

                self.writer.add_image(
                    "train/reconstruction",
                    make_grid(
                        output.detach().cpu(),
                        nrow=8,
                        normalize=True,
                    ),
                )

            if batch_idx + 1 >= self.len_epoch:
                break

        train_log = self.train_metrics.result()

        train_loss = float(
            train_log["loss"]
        )

        val_log = {}

        if self.do_validation:
            val_log = self._valid_epoch(
                epoch
            )

        val_loss = float(
            val_log["loss"]
        ) if val_log else train_loss

        self._log_epoch_scalars(
            epoch,
            train_loss,
            val_loss,
        )

        self._log_epoch_reconstruction(
            epoch
        )

        self._log_epoch_parameters(
            epoch
        )

        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        log = {
            "loss": train_loss,
        }

        log.update(
            {
                f"val_{key}": value
                for key, value in val_log.items()
            }
        )

        return log

    def _valid_epoch(self, epoch):
        self.model.eval()
        self.valid_metrics.reset()

        with torch.no_grad():
            for batch_idx, data in enumerate(
                self.valid_data_loader
            ):
                data = data.to(
                    self.device,
                    non_blocking=True,
                )

                output, mu, logvar = self.model(
                    data
                )

                loss = self.criterion(
                    output,
                    data,
                    mu,
                    logvar,
                )

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite validation loss detected "
                        f"at epoch {epoch}, "
                        f"batch {batch_idx}: "
                        f"{loss.item()}"
                    )

                global_step = (
                    (epoch - 1)
                    * len(self.valid_data_loader)
                    + batch_idx
                )

                self.writer.set_step(
                    global_step,
                    "valid",
                )

                self.valid_metrics.update(
                    "loss",
                    loss.item(),
                )

                self.writer.add_image(
                    "valid/input",
                    make_grid(
                        data.detach().cpu(),
                        nrow=8,
                        normalize=True,
                    ),
                )

                self.writer.add_image(
                    "valid/reconstruction",
                    make_grid(
                        output.detach().cpu(),
                        nrow=8,
                        normalize=True,
                    ),
                )

                if batch_idx == 0:
                    self._visual_input = (
                        data.detach().cpu()
                    )

                    self._visual_reconstruction = (
                        output.detach().cpu()
                    )

        return self.valid_metrics.result()

    def _progress(self, batch_idx):
        base = "[{}/{} ({:.0f}%)]"

        if hasattr(
            self.data_loader,
            "n_samples",
        ):
            current = (
                batch_idx
                * self.data_loader.batch_size
            )

            total = self.data_loader.n_samples

        else:
            current = batch_idx
            total = self.len_epoch

        percentage = (
            100.0 * current / total
            if total > 0
            else 0.0
        )

        return base.format(
            current,
            total,
            percentage,
        )
