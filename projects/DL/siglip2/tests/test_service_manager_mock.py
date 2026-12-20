from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import modal_service_manager as manager


class NotFoundError(Exception):
    pass


calls = []
app_state = {"deployed": False}


class FakeClsHandle:
    def hydrate(self):
        calls.append(("hydrate", os.environ.get("SIGLIP_MODAL_ENVIRONMENT", "main")))
        if not app_state["deployed"]:
            raise NotFoundError("App 'siglip2-imagenet100-demo-inference' not found in environment 'main'")

    def __call__(self):
        return FakeService()


class FakeCls:
    @classmethod
    def from_name(cls, app_name, class_name, *, environment_name=None):
        calls.append(("lookup", app_name, class_name, environment_name))
        return FakeClsHandle()


class FakeService:
    class _Health:
        @staticmethod
        def remote():
            return {"status": "ready", "gpu_name": "T4"}

    health = _Health()


class FakeApp:
    def deploy(self, *, environment_name=None):
        calls.append(("deploy", environment_name))
        app_state["deployed"] = True


fake_modal = types.SimpleNamespace(
    Cls=FakeCls,
    exception=types.SimpleNamespace(NotFoundError=NotFoundError),
    enable_output=lambda: __import__('contextlib').nullcontext(),
)
fake_inference = types.SimpleNamespace(
    APP_NAME="siglip2-imagenet100-demo-inference",
    CLASS_NAME="SigLIPInference",
    app=FakeApp(),
)
sys.modules["modal"] = fake_modal
sys.modules["modal_inference"] = fake_inference

os.environ["SIGLIP_MODAL_ENVIRONMENT"] = "main"
service, health = manager.connect_inference_service(show_output=False)
assert health["status"] == "ready"
assert ("deploy", "main") in calls
assert calls[-1] == ("hydrate", "main")
print("service manager mock passed; call sequence:")
for call in calls:
    print(" ", call)
