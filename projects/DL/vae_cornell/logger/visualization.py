import importlib
from datetime import datetime


class TensorboardWriter:
    def __init__(self, log_dir, logger, enabled):
        self.writer = None
        self.selected_module = ""

        if enabled:
            log_dir = str(log_dir)

            succeeded = False

            for module in (
                "torch.utils.tensorboard",
                "tensorboardX",
            ):
                try:
                    module_obj = importlib.import_module(
                        module
                    )

                    self.writer = (
                        module_obj.SummaryWriter(
                            log_dir
                        )
                    )

                    self.selected_module = module
                    succeeded = True
                    break

                except ImportError:
                    continue

            if not succeeded:
                logger.warning(
                    "TensorBoard visualization is enabled "
                    "but no compatible TensorBoard writer "
                    "was found. Install TensorBoard or "
                    "tensorboardX."
                )

        self.step = 0
        self.mode = "train"

        self.tb_writer_ftns = {
            "add_scalar",
            "add_scalars",
            "add_image",
            "add_images",
            "add_audio",
            "add_text",
            "add_histogram",
            "add_pr_curve",
            "add_embedding",
        }

        self.tag_mode_exceptions = {
            "add_histogram",
            "add_embedding",
        }

        self.timer = datetime.now()

    def set_step(self, step, mode="train"):
        self.mode = mode
        self.step = step

        if step == 0:
            self.timer = datetime.now()
            return

        duration = (
            datetime.now() - self.timer
        ).total_seconds()

        if duration > 0:
            self.add_scalar(
                "steps_per_sec",
                1.0 / duration,
            )

        self.timer = datetime.now()

    def __getattr__(self, name):
        if name in self.tb_writer_ftns:
            if self.writer is None:
                def noop(*args, **kwargs):
                    return None

                return noop

            add_data = getattr(
                self.writer,
                name,
                None,
            )

            if add_data is None:
                def noop(*args, **kwargs):
                    return None

                return noop

            def wrapper(tag, data, *args, **kwargs):
                if name not in self.tag_mode_exceptions:
                    tag = f"{tag}/{self.mode}"

                add_data(
                    tag,
                    data,
                    self.step,
                    *args,
                    **kwargs,
                )

            return wrapper

        try:
            return object.__getattribute__(
                self,
                name,
            )
        except AttributeError as exc:
            raise AttributeError(
                f"'{self.__class__.__name__}' "
                f"has no attribute '{name}'"
            ) from exc
