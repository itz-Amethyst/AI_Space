import torch
from torch.utils.data import DataLoader
from torch.nn.functional import mse_loss
from torchvision.utils import make_grid
from abc import ABC, abstractmethod
from numpy import inf
import numpy as np

from projects.DL.vae_cornell.logger import TensorboardWriter


class BaseTrainer(ABC):
    def __init__(self, model, criterion, optimizer, config):
        self.config = config
        self.logger = config.get_logger(
            'trainer',
            config['trainer']['verbosity']
        )

        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer

        cfg_trainer = config['trainer']

        self.epochs = cfg_trainer['epochs']
        self.save_period = cfg_trainer['save_period']
        self.monitor = cfg_trainer.get('monitor', 'off')

        if self.monitor == 'off':
            self.mnt_mode = 'off'
            self.mnt_best = 0
            self.mnt_metric = None
            self.early_stop = inf
        else:
            self.mnt_mode, self.mnt_metric = self.monitor.split()

            assert self.mnt_mode in ['min', 'max']

            self.mnt_best = (
                inf
                if self.mnt_mode == 'min'
                else -inf
            )

            self.early_stop = cfg_trainer.get(
                'early_stop',
                inf
            )

            if self.early_stop <= 0:
                self.early_stop = inf

        self.start_epoch = 1

        self.checkpoint_dir = config.save_dir
        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.writer = TensorboardWriter(
            config.log_dir,
            self.logger,
            cfg_trainer['tensorboard']
        )

        if config.resume is not None:
            self._resume_checkpoint(
                config.resume
            )

    @abstractmethod
    def _train_epoch(self, epoch):
        raise NotImplementedError

    def train(self):
        not_improved_count = 0

        for epoch in range(
            self.start_epoch,
            self.epochs + 1
        ):
            result = self._train_epoch(
                epoch
            )

            log = {
                'epoch': epoch
            }

            log.update(result)

            for key, value in log.items():
                self.logger.info(
                    '    {:15s}: {}'.format(
                        str(key),
                        value
                    )
                )

            best = False

            if self.mnt_mode != 'off':
                try:
                    improved = (
                        (
                            self.mnt_mode == 'min'
                            and
                            log[self.mnt_metric]
                            <= self.mnt_best
                        )
                        or
                        (
                            self.mnt_mode == 'max'
                            and
                            log[self.mnt_metric]
                            >= self.mnt_best
                        )
                    )

                except KeyError:
                    self.logger.warning(
                        "Metric '{}' is not found. "
                        "Model performance monitoring "
                        "is disabled.".format(
                            self.mnt_metric
                        )
                    )

                    self.mnt_mode = 'off'
                    improved = False

                if improved:
                    self.mnt_best = (
                        log[self.mnt_metric]
                    )

                    not_improved_count = 0
                    best = True

                    self.logger.info(
                        "New best {}: {:.6f}".format(
                            self.mnt_metric,
                            self.mnt_best
                        )
                    )

                else:
                    not_improved_count += 1

                if (
                    not_improved_count
                    > self.early_stop
                ):
                    self.logger.info(
                        "Validation performance didn't "
                        "improve for {} epochs. "
                        "Training stops.".format(
                            self.early_stop
                        )
                    )

                    break

            # Always save the best model immediately.
            #
            # Periodic checkpoints are additionally saved
            # according to save_period.
            if best:
                self._save_checkpoint(
                    epoch,
                    save_best=True
                )

            elif (
                epoch % self.save_period == 0
            ):
                self._save_checkpoint(
                    epoch,
                    save_best=False
                )

    def _save_checkpoint(
        self,
        epoch,
        save_best=False
    ):
        arch = type(self.model).__name__

        state = {
            'arch': arch,
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'monitor_best': self.mnt_best,
            'config': self.config,
        }

        filename = (
            self.checkpoint_dir
            / 'checkpoint-epoch{}.pth'.format(
                epoch
            )
        )

        torch.save(
            state,
            filename
        )

        self.logger.info(
            "Saving checkpoint: {} ...".format(
                filename
            )
        )

        if save_best:
            best_path = (
                self.checkpoint_dir
                / 'model_best.pth'
            )

            torch.save(
                state,
                best_path
            )

            self.logger.info(
                "Saving current best: {} ...".format(
                    best_path
                )
            )

    def _resume_checkpoint(
        self,
        resume_path
    ):
        resume_path = str(resume_path)

        self.logger.info(
            "Loading checkpoint: {} ...".format(
                resume_path
            )
        )

        checkpoint = torch.load(
            resume_path,
            map_location='cpu',
            weights_only=False
        )
        self.start_epoch = (
            checkpoint['epoch'] + 1
        )

        self.mnt_best = (
            checkpoint['monitor_best']
        )

        if (
            checkpoint['config']['arch']
            != self.config['arch']
        ):
            self.logger.warning(
                "Architecture configuration given "
                "in config file is different from "
                "that of checkpoint. This may yield "
                "an exception while state_dict is "
                "being loaded."
            )

        self.model.load_state_dict(
            checkpoint['state_dict']
        )

        if (
            checkpoint['config']['optimizer']['type']
            != self.config['optimizer']['type']
        ):
            self.logger.warning(
                "Optimizer type given in config file "
                "is different from that of checkpoint. "
                "Optimizer parameters will not be resumed."
            )

        else:
            self.optimizer.load_state_dict(
                checkpoint['optimizer']
            )

        self.logger.info(
            "Checkpoint loaded. "
            "Resume training from epoch {}".format(
                self.start_epoch
            )
        )
