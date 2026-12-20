import ast
import importlib
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from modal_sdk_compat import (
    REQUIRED_APP_CLS_OPTIONS,
    REQUIRED_IMAGE_BUILDER_VERSION,
    configure_modal_image_builder,
    modal_cls_serialization_options,
    validate_modal_sdk,
)


class CompatibleApp:
    def cls(
        self,
        *,
        image=None,
        gpu=None,
        cpu=None,
        memory=None,
        timeout=300,
        startup_timeout=None,
        min_containers=None,
        max_containers=None,
        retries=None,
        allow_pickle=True,
        volumes=None,
    ):
        return None


def test_modal_170_and_newer_versions_with_required_api_are_accepted():
    for version in ("1.7.0", "1.7.1", "1.8.2"):
        modal_module = SimpleNamespace(__version__=version, App=CompatibleApp)
        assert validate_modal_sdk(modal_module) == version
        assert modal_cls_serialization_options(modal_module) == {"allow_pickle": False}


def test_old_modal_sdk_fails_with_install_instructions():
    modal_module = SimpleNamespace(__version__="1.6.4", App=CompatibleApp)

    with pytest.raises(RuntimeError, match="requires modal>=1.7.0") as exc_info:
        validate_modal_sdk(modal_module)

    assert "requirements-modal-demo.txt" in str(exc_info.value)
    assert "python -m streamlit run streamlit_app.py" in str(exc_info.value)


def test_missing_class_options_fail_before_deployment():
    class OldApp:
        def cls(self, *, image=None, gpu=None, cpu=None, memory=None, timeout=300):
            return None

    modal_module = SimpleNamespace(__version__="1.7.1", App=OldApp)

    with pytest.raises(RuntimeError, match="Unsupported/missing @app.cls options") as exc_info:
        validate_modal_sdk(modal_module)

    assert "allow_pickle" in str(exc_info.value)
    assert "startup_timeout" in str(exc_info.value)


def test_required_cls_options_match_the_inference_service_configuration():
    source_path = Path(__file__).resolve().parents[1] / "modal_inference.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    options_node = next(
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_cls_options" for target in node.targets)
    )
    configured_options = {key.value for key in options_node.value.keys if isinstance(key, ast.Constant)}
    configured_options.add("allow_pickle")  # Added by modal_cls_serialization_options().
    assert configured_options == REQUIRED_APP_CLS_OPTIONS


def test_modal_inference_registers_with_the_supported_sdk_contract(monkeypatch):
    registrations = {}

    class FakeImage:
        @classmethod
        def debian_slim(cls, **kwargs):
            return cls()

        def pip_install(self, *packages, **kwargs):
            return self

        def env(self, values):
            return self

        def add_local_dir(self, *args, **kwargs):
            return self

    class FakeVolume:
        @classmethod
        def from_name(cls, *args, **kwargs):
            return object()

    class FakeApp:
        def __init__(self, name=None):
            self.name = name

        def cls(
            self,
            *,
            image=None,
            gpu=None,
            cpu=None,
            memory=None,
            timeout=300,
            startup_timeout=None,
            min_containers=None,
            max_containers=None,
            retries=None,
            allow_pickle=True,
            volumes=None,
        ):
            registrations["class_options"] = {
                "image": image,
                "gpu": gpu,
                "cpu": cpu,
                "memory": memory,
                "timeout": timeout,
                "startup_timeout": startup_timeout,
                "min_containers": min_containers,
                "max_containers": max_containers,
                "retries": retries,
                "allow_pickle": allow_pickle,
                "volumes": volumes,
            }

            def decorate(class_type):
                registrations["class_name"] = class_type.__name__
                return class_type

            return decorate

    def lifecycle_decorator():
        return lambda function: function

    fake_modal = ModuleType("modal")
    fake_modal.__version__ = "1.7.1"
    fake_modal.Image = FakeImage
    fake_modal.Volume = FakeVolume
    fake_modal.App = FakeApp
    fake_modal.enter = lifecycle_decorator
    fake_modal.method = lifecycle_decorator

    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    monkeypatch.delitem(sys.modules, "modal_inference", raising=False)
    module = importlib.import_module("modal_inference")
    try:
        assert module.APP_NAME == "siglip2-imagenet100-demo-inference"
        assert module.IMAGE_BUILDER_VERSION == REQUIRED_IMAGE_BUILDER_VERSION
        assert os.environ["MODAL_IMAGE_BUILDER_VERSION"] == REQUIRED_IMAGE_BUILDER_VERSION
        assert registrations["class_name"] == "SigLIPInference"
        assert registrations["class_options"]["allow_pickle"] is False
        assert registrations["class_options"]["gpu"] == "T4"
        assert registrations["class_options"]["max_containers"] == 1
    finally:
        monkeypatch.delitem(sys.modules, "modal_inference", raising=False)


def test_image_builder_override_replaces_stale_profile_value(monkeypatch):
    monkeypatch.setenv("MODAL_IMAGE_BUILDER_VERSION", "2024.10")
    assert configure_modal_image_builder() == REQUIRED_IMAGE_BUILDER_VERSION
    assert os.environ["MODAL_IMAGE_BUILDER_VERSION"] == REQUIRED_IMAGE_BUILDER_VERSION


def test_explicit_project_builder_setting_is_respected(monkeypatch):
    monkeypatch.setenv("SIGLIP_MODAL_IMAGE_BUILDER", "2025.10")
    assert configure_modal_image_builder() == "2025.10"


def test_streamlit_imports_service_manager_without_a_modal_cli_subprocess():
    source = (Path(__file__).resolve().parents[1] / "streamlit_app.py").read_text(encoding="utf-8")
    assert "import subprocess" not in source
    assert "subprocess.run" not in source
    assert "connect_inference_service" in source


def test_modal_service_sets_builder_before_importing_modal():
    source = (Path(__file__).resolve().parents[1] / "modal_inference.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    configure_line = next(
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "IMAGE_BUILDER_VERSION" for target in node.targets)
    )
    modal_import_line = next(
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.Import) and any(alias.name == "modal" for alias in node.names)
    )
    assert configure_line < modal_import_line


def test_streamlit_deployment_uses_the_modal_sdk_manager():
    source_path = Path(__file__).resolve().parents[1] / "modal_service_manager.py"
    source = source_path.read_text(encoding="utf-8")
    assert "app.deploy(environment_name=environment)" in source
    assert "import subprocess" not in source
    assert "subprocess.run" not in source
