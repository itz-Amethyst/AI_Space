"""Deploy and smoke-check the SigLIP inference service using Modal SDK APIs."""
from __future__ import annotations

import argparse
import os

from modal_sdk_compat import configure_modal_image_builder

configure_modal_image_builder()

import modal

from modal_service_manager import connect_inference_service, modal_environment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--environment",
        default=os.environ.get("SIGLIP_MODAL_ENVIRONMENT", "main"),
        help="Modal Environment to deploy into (default: main)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Deploy even when the named App/Cls already exists",
    )
    args = parser.parse_args()

    os.environ["SIGLIP_MODAL_ENVIRONMENT"] = args.environment
    print(f"Modal SDK: {getattr(modal, '__version__', 'version metadata handled by SDK')}")
    print(f"Target environment: {modal_environment()}")
    print("Deploying SigLIP inference app through App.deploy(); no CLI subprocess is used.")

    _service, health = connect_inference_service(
        force_deploy=args.force,
        show_output=True,
    )
    print("\nSigLIP inference service is ready:")
    for key in (
        "status", "service_version", "run_name", "gpu_name", "device",
        "checkpoint_step", "class_count", "test_samples", "image_size",
    ):
        if key in health:
            print(f"  {key}: {health[key]}")


if __name__ == "__main__":
    main()
