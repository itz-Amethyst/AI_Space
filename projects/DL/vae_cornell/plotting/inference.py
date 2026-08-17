import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision import transforms

from projects.DL.vae_cornell.model.model import VanillaVAE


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
        epoch = checkpoint.get("epoch", "unknown")
        best_loss = checkpoint.get("monitor_best", "unknown")
    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        epoch = checkpoint.get("epoch", "unknown")
        best_loss = checkpoint.get("val_loss", "unknown")
    else:
        state_dict = checkpoint
        epoch = "unknown"
        best_loss = "unknown"

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Checkpoint epoch: {epoch}")
    print(f"Best validation loss: {best_loss}")

    return model


def load_image(image_path: str):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)

    return image, tensor


def tensor_to_image(tensor):
    tensor = tensor.detach().cpu()

    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)

    tensor = tensor.permute(1, 2, 0)

    tensor = tensor.clamp(0, 1)

    return tensor.numpy()


def save_results(
    input_image,
    reconstruction,
    output_dir,
    image_name,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison_path = (
        output_dir
        / f"{image_name}_comparison.png"
    )

    reconstruction_path = (
        output_dir
        / f"{image_name}_reconstruction.png"
    )

    input_path = (
        output_dir
        / f"{image_name}_input.png"
    )

    plt.imsave(
        input_path,
        input_image,
    )

    plt.imsave(
        reconstruction_path,
        reconstruction,
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 6),
    )

    axes[0].imshow(input_image)
    axes[0].set_title("Input")
    axes[0].axis("off")

    axes[1].imshow(reconstruction)
    axes[1].set_title("VAE Reconstruction")
    axes[1].axis("off")

    fig.suptitle(
        "VAE Reconstruction",
        fontsize=14,
    )

    fig.tight_layout()

    fig.savefig(
        comparison_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.show()

    print()
    print("Saved:")
    print(f"  Input:          {input_path}")
    print(f"  Reconstruction: {reconstruction_path}")
    print(f"  Comparison:     {comparison_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run plotting.inference using the best trained VAE model."
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="saved/checkpoints/model_best.pth",
        help="Path to trained VAE checkpoint.",
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to an input image.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="inference_results",
        help="Directory where plotting.inference results are saved.",
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Using device: {device}")

    model = load_model(
        args.checkpoint,
        device,
    )

    original_image, input_tensor = load_image(
        args.image
    )

    input_tensor = input_tensor.to(device)

    with torch.no_grad():
        reconstruction, mu, logvar = model(
            input_tensor
        )

    print()
    print("Inference:")
    print(f"Input shape:          {tuple(input_tensor.shape)}")
    print(f"Reconstruction shape: {tuple(reconstruction.shape)}")

    print()
    print(
        "Input range: "
        f"[{input_tensor.min().item():.6f}, "
        f"{input_tensor.max().item():.6f}]"
    )

    print(
        "Reconstruction range: "
        f"[{reconstruction.min().item():.6f}, "
        f"{reconstruction.max().item():.6f}]"
    )

    print()
    print(
        "Mu range: "
        f"[{mu.min().item():.6f}, "
        f"{mu.max().item():.6f}]"
    )

    print(
        "Logvar range: "
        f"[{logvar.min().item():.6f}, "
        f"{logvar.max().item():.6f}]"
    )

    input_image = tensor_to_image(
        input_tensor
    )

    reconstruction_image = tensor_to_image(
        reconstruction
    )

    image_name = Path(
        args.image
    ).stem

    save_results(
        input_image=input_image,
        reconstruction=reconstruction_image,
        output_dir=args.output_dir,
        image_name=image_name,
    )


if __name__ == "__main__":
    main()
