from __future__ import annotations

import io
import os
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from modal_service_manager import connect_inference_service

st.set_page_config(
    page_title="SigLIP ImageNet-100 Demo",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.35rem; padding-bottom: 2rem;}
      [data-testid="stMetric"] {background: rgba(128,128,128,.07); padding: 12px 14px; border-radius: 12px;}
      .small-muted {opacity: .72; font-size: .88rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

PROMPT_NOTE = "a photo of a {label}"


@st.cache_resource(show_spinner=False)
def _connect_backend():
    # This function is cached for the Streamlit server process. The manager
    # deploys the Modal App through app.deploy() if the named class is absent.
    return connect_inference_service(show_output=True)


def _prediction_frame(result: dict[str, Any]) -> pd.DataFrame:
    rows = result.get("predictions", [])
    return pd.DataFrame(
        [
            {
                "Rank": int(row["rank"]),
                "Class": str(row["class"]),
                "Cosine similarity": float(row["cosine_similarity"]),
            }
            for row in rows
        ]
    )


def _render_predictions(result: dict[str, Any], *, show_image: bool = True) -> None:
    image_bytes = result.get("image_bytes")
    ground_truth = result.get("ground_truth")
    predictions = result.get("predictions", [])

    left, right = st.columns([1, 1.35], gap="large")
    with left:
        if show_image and image_bytes:
            st.image(image_bytes, use_container_width=True)
        if ground_truth:
            st.metric("Ground truth", str(ground_truth))
        if predictions:
            top = predictions[0]
            correct = ground_truth is not None and str(top["class"]) == str(ground_truth)
            if ground_truth is not None:
                st.metric("Top-1 prediction", str(top["class"]), delta="Correct" if correct else "Incorrect")
            else:
                st.metric("Top-1 prediction", str(top["class"]))
    with right:
        if predictions:
            st.dataframe(_prediction_frame(result), hide_index=True, use_container_width=True)

    _render_attention_diagnostics(result)


def _render_attention_diagnostics(result: dict[str, Any]) -> None:
    payload = result.get("attention_npz")
    if not payload:
        return
    try:
        with np.load(io.BytesIO(payload)) as arrays:
            transformer = np.asarray(arrays["transformer_attention"], dtype=np.float32)
            pooling = np.asarray(arrays["map_pooling_attention"], dtype=np.float32)
    except Exception as exc:
        st.warning(f"Could not decode attention diagnostics: {exc}")
        return

    with st.expander("Internal attention diagnostics", expanded=False):
        st.caption(
            "These are internal transformer/MAP-pooling attention values. They are diagnostic "
            "signals, not a calibrated saliency map, object segmentation, or causal explanation."
        )
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Transformer attention**")
            matrix = transformer
            while matrix.ndim > 2:
                matrix = matrix.mean(axis=0)
            if matrix.ndim == 2:
                st.image(matrix, clamp=True, use_container_width=True)
                st.caption(f"Attention matrix shape: {tuple(transformer.shape)}")
            else:
                st.write(f"Tensor shape: {tuple(transformer.shape)}")
        with col_b:
            st.markdown("**MAP-pooling attention**")
            values = pooling
            while values.ndim > 1:
                values = values.mean(axis=0)
            if values.ndim == 1:
                side = int(round(values.size**0.5))
                if side * side == values.size:
                    st.image(values.reshape(side, side), clamp=True, use_container_width=True)
                else:
                    st.bar_chart(pd.DataFrame({"attention": values}))
                st.caption(f"Pooling tensor shape: {tuple(pooling.shape)}")
            else:
                st.write(f"Tensor shape: {tuple(pooling.shape)}")


def _render_health(health: dict[str, Any]) -> None:
    metrics = health.get("test_metrics") or {}
    a, b, c, d = st.columns(4)
    a.metric("Held-out Top-1", f"{100 * float(metrics.get('top1_accuracy', 0.0)):.2f}%")
    b.metric("Held-out Top-5", f"{100 * float(metrics.get('top5_accuracy', 0.0)):.2f}%")
    c.metric("Test examples", f"{int(metrics.get('num_examples', health.get('test_samples', 0))):,}")
    d.metric("Class coverage", f"{int(metrics.get('class_coverage', health.get('class_count', 0)))}/100")


def _display_batch_item(item: dict[str, Any], index: int) -> None:
    with st.container(border=True):
        st.markdown(f"**Test sample {index + 1}**")
        image_bytes = item.get("image_bytes")
        if image_bytes:
            st.image(image_bytes, use_container_width=True)
        gt = item.get("ground_truth", "unknown")
        predictions = item.get("predictions", [])
        pred = predictions[0]["class"] if predictions else "No prediction"
        st.write(f"Ground truth: **{gt}**")
        st.write(f"Top-1: **{pred}**")
        if predictions:
            st.dataframe(_prediction_frame(item), hide_index=True, use_container_width=True)
        _render_attention_diagnostics(item)


def main() -> None:
    st.title("SigLIP ImageNet-100")
    st.write("Remote inference on Modal GPU · Local Streamlit interface")
    st.caption(
        "The trained Phase 1 custom SigLIP-style dual encoder is served remotely. "
        "Images uploaded through this interface are sent to the Modal inference service."
    )

    with st.sidebar:
        st.subheader("Modal inference service")
        environment = os.environ.get("SIGLIP_MODAL_ENVIRONMENT", "main")
        st.write(f"Environment: `{environment}`")
        st.write("Deployment is managed by the Modal Python SDK; no CLI subprocess is used.")
        if st.button("Redeploy inference service", use_container_width=True):
            with st.spinner("Deploying the SigLIP inference app to Modal…"):
                try:
                    _service, _health = connect_inference_service(force_deploy=True, show_output=True)
                    _connect_backend.clear()
                    st.success("Modal inference service redeployed and healthy.")
                    st.rerun()
                except Exception as exc:
                    st.error("Modal deployment failed.")
                    st.exception(exc)
                    st.stop()

    try:
        with st.spinner("Connecting to Modal and checking the inference service…"):
            service, health = _connect_backend()
    except Exception as exc:
        st.error("Could not connect to the SigLIP inference service.")
        st.exception(exc)
        st.info(
            "Check that this Conda environment has Modal 1.7.1 installed and authenticated, "
            "and that the deployment output above completes successfully."
        )
        st.stop()

    _render_health(health)
    st.caption(
        f"Service `{health.get('service_version', 'unknown')}` · "
        f"Run `{health.get('run_name', 'unknown')}` · "
        f"Checkpoint step `{health.get('checkpoint_step', 'unknown')}` · "
        f"Device `{health.get('gpu_name', health.get('device', 'unknown'))}`"
    )

    tab_upload, tab_browser, tab_random, tab_benchmark = st.tabs(
        ["Upload image", "Held-out test browser", "Random test batch", "Model & benchmark"]
    )

    with tab_upload:
        st.subheader("Classify an uploaded image")
        uploaded = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            key="uploaded_image",
        )
        top_k = st.slider("Top-k predictions", min_value=1, max_value=10, value=5, key="upload_top_k")
        if uploaded is not None:
            st.image(uploaded, caption=uploaded.name, width=360)
            if st.button("Run remote inference", type="primary", key="run_upload"):
                with st.spinner("Running inference on the Modal GPU…"):
                    try:
                        result = service.predict_uploaded_image.remote(uploaded.getvalue(), top_k=top_k)
                        st.session_state["siglip_uploaded_result"] = result
                    except Exception as exc:
                        st.error("Uploaded-image inference failed.")
                        st.exception(exc)
        result = st.session_state.get("siglip_uploaded_result")
        if result:
            _render_predictions(result)

    with tab_browser:
        st.subheader("Browse the held-out ImageNet-100 test set")
        try:
            catalog = service.class_catalog.remote()
        except Exception as exc:
            st.error("Could not load the test-set class catalog.")
            st.exception(exc)
            catalog = []
        if catalog:
            class_names = [str(row["class_name"]) for row in catalog]
            selected_class = st.selectbox("Class", class_names, key="browser_class")
            class_limit = st.slider("Images to display", 1, 24, 8, key="browser_limit")
            with st.spinner(f"Loading held-out images for {selected_class}…"):
                try:
                    samples = service.class_samples.remote(selected_class, limit=class_limit)
                except Exception as exc:
                    st.error("Could not load the selected class images.")
                    st.exception(exc)
                    samples = []
            if samples:
                sample_options = [str(row["sample_id"]) for row in samples]
                selected_sample = st.selectbox(
                    "Sample to classify",
                    sample_options,
                    format_func=lambda value: value.split("/")[-1],
                    key="browser_sample",
                )
                columns = st.columns(4)
                for index, sample in enumerate(samples):
                    with columns[index % 4]:
                        st.image(sample["preview_bytes"], use_container_width=True)
                        st.caption(f"{sample['label']} · {sample['width']}×{sample['height']}")
                browser_top_k = st.slider("Top-k", 1, 10, 5, key="browser_top_k")
                if st.button("Predict selected test image", type="primary", key="predict_browser"):
                    with st.spinner("Running remote inference…"):
                        try:
                            prediction = service.predict_test_sample.remote(
                                selected_sample,
                                top_k=browser_top_k,
                            )
                            st.session_state["siglip_browser_result"] = prediction
                        except Exception as exc:
                            st.error("Test-sample prediction failed.")
                            st.exception(exc)
                if st.session_state.get("siglip_browser_result"):
                    _render_predictions(st.session_state["siglip_browser_result"])

    with tab_random:
        st.subheader("Random held-out test examples")
        batch_count = st.slider("Number of test images", 1, 12, 6, key="batch_count")
        batch_top_k = st.slider("Top-k per image", 1, 10, 5, key="batch_top_k")
        if st.button("Generate random batch", type="primary", key="run_random_batch"):
            with st.spinner(f"Sampling and predicting {batch_count} held-out images on Modal…"):
                try:
                    batch_results = service.predict_random_test_batch.remote(
                        count=batch_count,
                        top_k=batch_top_k,
                    )
                    st.session_state["siglip_random_batch"] = batch_results
                except Exception as exc:
                    st.error("Random-batch inference failed.")
                    st.exception(exc)
        batch_results = st.session_state.get("siglip_random_batch", [])
        if batch_results:
            correct = sum(
                bool(row.get("predictions"))
                and row["predictions"][0]["class"] == row.get("ground_truth")
                for row in batch_results
            )
            st.metric("Batch Top-1", f"{correct}/{len(batch_results)}")
            grid = st.columns(3)
            for index, item in enumerate(batch_results):
                with grid[index % 3]:
                    _display_batch_item(item, index)

    with tab_benchmark:
        st.subheader("Model and held-out benchmark")
        _render_health(health)
        info_left, info_right = st.columns(2)
        with info_left:
            st.markdown("**Model configuration**")
            config_rows = {
                "Model": "Custom SigLIP-style dual encoder (trained from scratch)",
                "Training phase": "Phase 1",
                "Checkpoint": health.get("checkpoint_label", "Phase 1 final checkpoint"),
                "Training step": health.get("checkpoint_step"),
                "Image size": health.get("image_size"),
                "Patch size": health.get("patch_size"),
                "Patch grid": health.get("patch_grid"),
                "Hidden size": health.get("hidden_size"),
                "Vision layers": health.get("vision_layers"),
                "Attention heads": health.get("attention_heads"),
                "Projection size": health.get("projection_size"),
                "Class count": health.get("class_count"),
            }
            st.table(pd.DataFrame([{"Property": k, "Value": v} for k, v in config_rows.items()]))
        with info_right:
            st.markdown("**Evaluation protocol**")
            metrics = health.get("test_metrics") or {}
            eval_rows = {
                "Split": "Held-out test set (80/20 train/test release)",
                "Examples": metrics.get("num_examples"),
                "Class coverage": metrics.get("class_coverage"),
                "Top-1": f"{100 * float(metrics.get('top1_accuracy', 0.0)):.4f}%",
                "Top-5": f"{100 * float(metrics.get('top5_accuracy', 0.0)):.4f}%",
                "Prompt template": health.get("prompt_template", PROMPT_NOTE),
                "Device": health.get("gpu_name", health.get("device")),
                "Modal environment": environment,
            }
            st.table(pd.DataFrame([{"Property": k, "Value": v} for k, v in eval_rows.items()]))
            st.markdown("**Inference artifact identity**")
            st.code(str(health.get("checkpoint_sha256", "unavailable")), language="text")

        st.caption(
            "The evaluation numbers are loaded from the saved test report associated with the deployed "
            "Phase 1 checkpoint. They are not recomputed by this dashboard."
        )


if __name__ == "__main__":
    main()
