"""Streamlit demonstration of the saved exploratory myopia classifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.demo.predictor import (
    RUN_DIR,
    confusion_matrix_table,
    load_demo_model,
    open_uploaded_image,
    predict_image,
)


st.set_page_config(page_title="Myopia Image Classifier", page_icon="👁️", layout="wide")


@st.cache_resource(show_spinner="Loading the saved EfficientNetB0 model…")
def get_model():
    return load_demo_model()


def read_metrics() -> dict:
    return json.loads((RUN_DIR / "test_metrics.json").read_text(encoding="utf-8"))


st.title("Fundus Image Classification Demonstration")
st.caption("EfficientNetB0 · exploratory binary image classification · university project")

with st.sidebar:
    st.header("Explore")
    section = st.radio("Section", ["Home", "Try a prediction", "About the model", "Experiment results"])
    st.divider()
    st.warning("Experimental demonstration only. Not a medical diagnosis or a substitute for professional eye care.")

if section == "Home":
    st.subheader("Abstract")
    st.write(
        "This university demonstration applies an ImageNet-pretrained EfficientNetB0 to classify "
        "fundus-like images according to the source dataset's two folder conventions. It presents "
        "single-image predictions and the experiment's saved held-out results, while making clear "
        "that these folder-derived categories are provisional and the outputs are not clinical advice."
    )
    st.subheader("Project overview")
    st.write(
        "This project demonstrates a transfer-learning image classifier trained to distinguish two "
        "folder-derived image categories in a public myopia image collection. The saved experiment "
        "and this application use those folders as provisional targets; their clinical validity has "
        "not been independently established."
    )
    left, right = st.columns(2)
    with left:
        st.markdown("#### Objectives")
        st.markdown(
            "- Demonstrate a reproducible EfficientNetB0 inference workflow.\n"
            "- Show the model's output and saved held-out test results transparently.\n"
            "- Communicate limits of folder-derived labels and unavailable patient identifiers."
        )
    with right:
        st.markdown("#### Technology stack")
        st.markdown("Python 3.15 · PyTorch · Torchvision · Pillow · Streamlit · JSON configuration")
    st.info("The model predicts image-folder categories. It does not estimate myopia progression, spherical equivalent, axial length, or treatment effects.")

elif section == "Try a prediction":
    st.subheader("Upload a fundus image")
    st.write("Supported file types: JPG, JPEG, PNG. The uploaded image is processed in memory for this prediction.")
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        try:
            image = open_uploaded_image(uploaded.getvalue())
            col_image, col_result = st.columns([1, 1])
            with col_image:
                st.image(image, caption="Uploaded image", use_container_width=True)
            with st.spinner("Preparing image and running inference…"):
                model, device = get_model()
                result = predict_image(image, model, device)
            with col_result:
                st.markdown("### Demonstration output")
                st.metric("Predicted folder category", result["class_name"])
                st.metric("Model confidence", f"{result['confidence'] * 100:.2f}%")
                st.caption(f"Device: {device.type.upper()} · probability of Normal category: {result['probability_normal']:.6f}")
                st.warning("This is an experimental model output using unverified folder-derived labels. It is not a medical diagnosis.")
        except (ValueError, OSError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error("The model could not complete this prediction. Check the saved checkpoint and environment.")
            with st.expander("Technical details"):
                st.code(f"{type(exc).__name__}: {exc}")

elif section == "About the model":
    st.subheader("EfficientNetB0 and transfer learning")
    st.write(
        "EfficientNetB0 is a convolutional image architecture. The experiment initialized its feature "
        "backbone with ImageNet-pretrained weights and replaced the final classifier with a 128-unit "
        "ReLU layer, dropout (0.5 and 0.3), and one sigmoid output."
    )
    st.markdown(
        "**Two-stage training:** Stage 1 froze the feature backbone and trained the classifier head "
        "with Adam at learning rate 0.001 (up to 20 epochs). Stage 2 unfroze the configured final "
        "feature blocks and fine-tuned at 0.00001 (up to 10 epochs). Validation loss controlled "
        "early stopping and checkpoint selection."
    )
    st.markdown("**Inference preprocessing:** RGB conversion, resize to 224×224, tensor conversion, then ImageNet channel normalization (mean 0.485/0.456/0.406; standard deviation 0.229/0.224/0.225). No random augmentation is applied during evaluation or in this app.")
    st.caption("Checkpoint: best validation-loss checkpoint from the saved fine-tuning run. No training occurs in this app.")

else:
    st.subheader("Saved held-out test results")
    try:
        metrics = read_metrics()
        st.warning("These are the saved results from one exploratory held-out evaluation. Folder labels are unverified; results do not establish clinical performance or external validity.")
        metric_cols = st.columns(5)
        for col, label, key in zip(metric_cols, ["Accuracy", "Precision (Normal)", "Recall (Normal)", "F1 (Normal)", "ROC-AUC"], ["accuracy", "precision", "recall", "f1", "roc_auc"]):
            value = metrics.get(key)
            col.metric(label, "Undefined" if value is None else f"{value:.4f}")
        st.markdown("#### Confusion matrix")
        st.caption("Rows = actual folder-derived category; columns = predicted category. Order: Myopia (0), Normal (1).")
        st.dataframe(confusion_matrix_table(metrics["confusion_matrix"]),
                     hide_index=True, width="stretch")
        supports = metrics["class_supports"]
        st.caption(f"Test support: Myopia {supports['0']:,} · Normal {supports['1']:,} · source file: saved experiment test_metrics.json")
    except (OSError, ValueError, KeyError) as exc:
        st.error("Saved held-out metrics could not be loaded.")
        with st.expander("Technical details"):
            st.code(f"{type(exc).__name__}: {exc}")

st.divider()
st.caption("Labels are provisional dataset folder conventions. Patient identifiers are unavailable, so patient-level independence is unknown.")
