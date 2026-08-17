import argparse
import random
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from projects.DL.vae_cornell.model.model import VanillaVAE


# Preprocessed Cornell images location
DATASET_IMAGE_DIR = Path("../dataset/Images")

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def load_model(
    checkpoint_path: str,
    device: torch.device,
):
    model = VanillaVAE(
        in_channels=3,
        latent_dims=128,
        hidden_dims=[32, 64, 128, 256, 512],
        input_size=(224, 224),
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        epoch = checkpoint.get(
            "epoch",
            "unknown",
        )
        best_loss = checkpoint.get(
            "monitor_best",
            "unknown",
        )

    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        epoch = checkpoint.get(
            "epoch",
            "unknown",
        )
        best_loss = checkpoint.get(
            "val_loss",
            "unknown",
        )

    else:
        state_dict = checkpoint
        epoch = "unknown"
        best_loss = "unknown"


    model.load_state_dict(
        state_dict
    )

    model.to(device)
    model.eval()


    print(
        f"Loaded checkpoint: {checkpoint_path}"
    )

    print(
        f"Checkpoint epoch: {epoch}"
    )

    print(
        f"Best validation loss: {best_loss}"
    )


    return model



def get_images(
    image_dir: Path,
):

    if not image_dir.exists():

        raise FileNotFoundError(
            f"Image directory does not exist: {image_dir}"
        )


    images = [
        image
        for image in image_dir.iterdir()
        if image.is_file()
        and image.suffix.lower()
        in IMAGE_EXTENSIONS
    ]

    return images



def tensor_to_image(
    tensor,
):

    tensor = tensor.detach().cpu()


    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)


    tensor = tensor.permute(
        1,
        2,
        0,
    )


    tensor = tensor.clamp(
        0,
        1,
    )


    tensor = (
        tensor.numpy() * 255
    ).astype(
        "uint8"
    )


    return Image.fromarray(
        tensor
    )



def main():

    parser = argparse.ArgumentParser(
        description=(
            "Randomly sample images from dataset/Images "
            "and generate VAE reconstructions."
        )
    )


    parser.add_argument(
        "--checkpoint",
        required=True,
        type=str,
        help="Path to trained VAE checkpoint.",
    )


    parser.add_argument(
        "--output-dir",
        default="dataset_samples",
        type=str,
        help=(
            "Directory where input images and "
            "reconstructions are stored."
        ),
    )


    parser.add_argument(
        "--num-samples",
        default=20,
        type=int,
        help=(
            "Number of random images to reconstruct."
        ),
    )


    parser.add_argument(
        "--seed",
        default=None,
        type=int,
        help=(
            "Optional random seed."
        ),
    )


    args = parser.parse_args()



    if args.seed is not None:
        random.seed(
            args.seed
        )



    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    print(
        f"Using device: {device}"
    )



    # --------------------------------------------------
    # Dataset
    # --------------------------------------------------

    images = get_images(
        DATASET_IMAGE_DIR
    )


    if not images:

        raise RuntimeError(
            f"No supported images found in {DATASET_IMAGE_DIR}"
        )



    sample_count = min(
        args.num_samples,
        len(images),
    )


    selected_images = random.sample(
        images,
        sample_count,
    )



    print(
        f"Found {len(images)} images."
    )

    print(
        f"Selected {sample_count} random images."
    )



    # --------------------------------------------------
    # Output directories
    # --------------------------------------------------

    output_dir = Path(
        args.output_dir
    )


    input_dir = (
        output_dir
        /
        "Images"
    )


    reconstruction_dir = (
        output_dir
        /
        "Reconstructed"
    )


    input_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    reconstruction_dir.mkdir(
        parents=True,
        exist_ok=True,
    )



    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = load_model(
        args.checkpoint,
        device,
    )


    transform = transforms.Compose(
        [
            transforms.Resize(
                (224, 224)
            ),
            transforms.ToTensor(),
        ]
    )



    # --------------------------------------------------
    # Inference
    # --------------------------------------------------

    print()
    print(
        "Generating reconstructions..."
    )
    print()



    for index, image_path in enumerate(
        selected_images,
        start=1,
    ):


        original_image = Image.open(
            image_path
        ).convert(
            "RGB"
        )


        input_tensor = transform(
            original_image
        ).unsqueeze(
            0
        )


        input_tensor = input_tensor.to(
            device
        )



        with torch.no_grad():

            reconstruction, _, _ = model(
                input_tensor
            )



        reconstructed_image = tensor_to_image(
            reconstruction
        )



        # ------------------------------------------
        # Save input image
        # ------------------------------------------

        input_output_path = (
            input_dir
            /
            f"{index:02d}_{image_path.name}"
        )


        original_image.resize(
            (224, 224)
        ).save(
            input_output_path
        )



        # ------------------------------------------
        # Save reconstruction
        # ------------------------------------------

        reconstruction_output_path = (
            reconstruction_dir
            /
            f"{index:02d}_{image_path.stem}_reconstructed.png"
        )


        reconstructed_image.save(
            reconstruction_output_path
        )



        print(
            f"[{index:02d}/{sample_count:02d}] "
            f"{image_path.name}"
        )



    print()
    print(
        "Sampling complete."
    )

    print()

    print(
        "Input images:"
    )

    print(
        f"  {input_dir}"
    )


    print()

    print(
        "Reconstructions:"
    )

    print(
        f"  {reconstruction_dir}"
    )



if __name__ == "__main__":
    main()
