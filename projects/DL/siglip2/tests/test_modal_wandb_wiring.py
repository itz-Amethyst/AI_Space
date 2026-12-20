from __future__ import annotations

import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _calls(tree: ast.AST, attribute_name: str):
    return [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attribute_name
    ]


def test_modal_image_installs_pinned_wandb_sdk():
    tree = ast.parse((PROJECT_ROOT / "train_modal.py").read_text(encoding="utf-8"))
    pip_install_calls = _calls(tree, "pip_install")
    installed = {
        arg.value
        for call in pip_install_calls
        for arg in call.args
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
    }
    assert "wandb==0.31.2" in installed


def test_modal_remote_function_injects_named_secret_with_required_api_key():
    tree = ast.parse((PROJECT_ROOT / "train_modal.py").read_text(encoding="utf-8"))
    secret_calls = _calls(tree, "from_name")
    assert any(
        call.args
        and isinstance(call.args[0], ast.Constant)
        and call.args[0].value == "wandb"
        and any(
            keyword.arg == "required_keys"
            and isinstance(keyword.value, ast.List)
            and any(isinstance(item, ast.Constant) and item.value == "WANDB_API_KEY" for item in keyword.value.elts)
            for keyword in call.keywords
        )
        for call in secret_calls
    )

    function_decorators = [
        decorator
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for decorator in node.decorator_list
        if isinstance(decorator, ast.Call)
        and isinstance(decorator.func, ast.Attribute)
        and decorator.func.attr == "function"
    ]
    assert any(
        keyword.arg == "secrets"
        and isinstance(keyword.value, ast.List)
        and any(isinstance(item, ast.Name) and item.id == "wandb_secret" for item in keyword.value.elts)
        for decorator in function_decorators
        for keyword in decorator.keywords
    )


def test_modal_runner_enables_wandb_and_passes_project_entity():
    source = (PROJECT_ROOT / "train_modal.py").read_text(encoding="utf-8")
    assert "args.wandb = True" in source
    assert "args.no_wandb = False" in source
    assert "args.wandb_project = wandb_project or \"siglip2-imagenet100-from-scratch\"" in source
    assert "args.wandb_entity = wandb_entity or os.environ.get(\"WANDB_ENTITY\") or None" in source


def test_modal_source_never_embeds_an_actual_api_key():
    source = (PROJECT_ROOT / "train_modal.py").read_text(encoding="utf-8")
    # Secret access must be environment based; no API-key literal should be present.
    assert "WANDB_API_KEY" in source
    assert "PASTE_YOUR" not in source
    assert "wandb_secret = modal.Secret.from_name" in source


def test_modal_validates_wandb_credentials_before_data_preparation():
    tree = ast.parse((PROJECT_ROOT / "train_modal.py").read_text(encoding="utf-8"))
    login_calls = [call for call in _calls(tree, "login") if isinstance(call.func.value, ast.Name) and call.func.value.id == "wandb"]
    assert any(
        any(keyword.arg == "verify" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True for keyword in call.keywords)
        and any(keyword.arg == "prompt" and isinstance(keyword.value, ast.Constant) and keyword.value.value is False for keyword in call.keywords)
        for call in login_calls
    )


def test_modal_image_excludes_dotenv_files_from_remote_source_sync():
    tree = ast.parse((PROJECT_ROOT / "train_modal.py").read_text(encoding="utf-8"))
    local_dir_calls = _calls(tree, "add_local_dir")
    ignored_patterns = {
        item.value
        for call in local_dir_calls
        for keyword in call.keywords if keyword.arg == "ignore" and isinstance(keyword.value, ast.List)
        for item in keyword.value.elts if isinstance(item, ast.Constant) and isinstance(item.value, str)
    }
    assert ".env.*" in ignored_patterns
    assert ".env.*/**" in ignored_patterns


def test_modal_uses_only_a_clean_v2_volume_and_has_no_migration_path():
    source = (PROJECT_ROOT / "train_modal.py").read_text(encoding="utf-8")
    assert 'VOLUME_NAME = "siglip2-imagenet100"' in source
    assert 'modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)' in source
    assert "LEGACY_VOLUME_NAME" not in source
    assert "legacy_volume" not in source
    assert "migrate_legacy_volume_to_v2" not in source
    assert "VOLUME_MIGRATION_MARKER" not in source
    assert 'version=1' not in source
    assert '"cp", "-rp"' not in source
    assert 'subprocess.run' not in source


def test_modal_downloads_and_prepares_dataset_directly_on_v2():
    source = (PROJECT_ROOT / "train_modal.py").read_text(encoding="utf-8")
    assert "download_parquet(parquet_root)" in source
    assert "prepare_dataset_if_needed(dataset_root, parquet_root, force=force)" in source
    assert "dataset_root = Path(VOLUME_MOUNT) / \"dataset\"" in source
    assert "local_dataset_root" not in source
    assert "siglip2-dataset-cache" not in source


def test_modal_local_entrypoint_does_not_run_a_separate_migration_function():
    source = (PROJECT_ROOT / "train_modal.py").read_text(encoding="utf-8")
    assert "migrate_legacy_volume_to_v2.remote()" not in source
    assert "train_remote.remote(" in source


def test_modal_training_uses_active_cpu_and_memory_billing_requests_without_hard_caps():
    tree = ast.parse((PROJECT_ROOT / "train_modal.py").read_text(encoding="utf-8"))
    function_defs = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    train_remote = function_defs["train_remote"]
    function_decorators = [
        decorator
        for decorator in train_remote.decorator_list
        if isinstance(decorator, ast.Call)
        and isinstance(decorator.func, ast.Attribute)
        and decorator.func.attr == "function"
    ]
    assert function_decorators
    keywords = {kw.arg: kw.value for kw in function_decorators[0].keywords}
    # Minimal requests set the billing floor; no tuple limit is imposed, so
    # the function can burst above these requests when the input pipeline needs it.
    assert ast.literal_eval(keywords["cpu"]) == 0.125
    assert ast.literal_eval(keywords["memory"]) == 128
    assert "ephemeral_disk" not in keywords
    assert "image" in keywords and isinstance(keywords["image"], ast.Name)


def test_modal_remote_evaluator_reads_the_existing_volume_and_commits_reports():
    source = (PROJECT_ROOT / "train_modal.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert "evaluate_remote" in functions
    evaluator_source = ast.get_source_segment(source, functions["evaluate_remote"])
    assert "volume.reload()" in evaluator_source
    assert "from evaluate import run_evaluation" in evaluator_source
    assert "volume.commit()" in evaluator_source
    assert "WANDB_API_KEY" not in evaluator_source


def test_modal_has_cpu_only_prepare_mode_before_a100_submission():
    source = (PROJECT_ROOT / "train_modal.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    main = functions["main"]
    main_source = ast.get_source_segment(source, main)
    assert "prepare_only: bool = False" in main_source
    assert "if prepare_only:" in main_source
    assert main_source.index("if prepare_only:") < main_source.index("train_remote.remote(")
    assert "no A100 was allocated" in main_source


def test_modal_two_way_runner_uses_xet_tmp_logs_and_final_test_only():
    source = (PROJECT_ROOT / "train_modal.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    prepare_source = ast.get_source_segment(source, functions["prepare_dataset_remote"])
    train_source = ast.get_source_segment(source, functions["train_remote"])
    evaluate_source = ast.get_source_segment(source, functions["evaluate_remote"])
    assert '"HF_XET_LOG_DEST": "/tmp/hf-xet-logs/"' in source
    assert 'Path("/tmp/hf-xet-logs").mkdir(parents=True, exist_ok=True)' in source
    assert prepare_source.index("volume.reload()") < prepare_source.index("_verify_wandb()")
    assert train_source.index("volume.reload()") < train_source.index("_verify_wandb()")
    assert 'split="test"' in train_source
    assert 'split: str = "test"' in evaluate_source
    assert 'split != "test"' in evaluate_source
    assert 'info["validation"]' not in source
    assert '"validation_samples"' not in source
    assert 'run_name: str = "siglip2-imagenet100-train-test-80-20"' in source


def test_modal_auto_resume_never_silently_restarts_a_nonempty_run_directory():
    source = (PROJECT_ROOT / "train_modal.py").read_text(encoding="utf-8")
    assert "--resume-mode auto found existing artifacts but no resumable checkpoint" in source
    assert "no_resume = latest_checkpoint is None" in source
    assert 'existing_manifest.get("split_policy") != expected_split_policy' in source
