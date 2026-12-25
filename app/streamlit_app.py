"""PlantGuard AI — Streamlit Multi-Page Plant Disease Detection Application."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.gradcam import MobileNetGradCAM
from src.inference.predict import PlantDiseasePredictor, parse_class_label
from src.utils.config import load_config, resolve_path

st.set_page_config(
    page_title="PlantGuard AI | Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Green & White Agricultural AI Theme Styling
st.markdown(
    """
    <style>
    .stApp { background-color: #f8faf9; color: #14331d; }
    h1, h2, h3 { color: #14532d !important; }
    .pg-card {
        background-color: #ffffff;
        border: 1px solid #d1e7d8;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 6px rgba(20, 83, 45, 0.06);
    }
    .pg-badge-healthy {
        background: #dcfce7; color: #166534; padding: 4px 12px;
        border-radius: 999px; font-weight: 600; display: inline-block;
    }
    .pg-badge-disease {
        background: #fee2e2; color: #991b1b; padding: 4px 12px;
        border-radius: 999px; font-weight: 600; display: inline-block;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_predictor() -> PlantDiseasePredictor:
    return PlantDiseasePredictor()


cfg = load_config()
st.sidebar.title("🌿 PlantGuard AI")
st.sidebar.caption("Intelligent Plant Leaf Disease Detection")

page = st.sidebar.radio(
    "Navigate",
    ["Home", "Disease Detection", "Visual Explanation", "Model Performance", "About"],
)

st.sidebar.divider()
conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.30,
    max_value=0.95,
    value=float(cfg["inference"]["confidence_threshold"]),
    step=0.05,
)
st.sidebar.info(
    "Predictions are limited to classes in the training dataset and do not replace professional agricultural diagnosis."
)

# ---------------- PAGE 1: HOME ----------------
if page == "Home":
    st.title("🌿 PlantGuard AI — Intelligent Plant Disease Detection")
    st.markdown(
        """
        <div class="pg-card">
        <h3>AI-Assisted Crop Leaf Screening</h3>
        <p>PlantGuard AI uses computer vision and deep transfer learning (<b>MobileNetV2</b>) to identify visible plant leaf diseases from photographs, provide disease information, and highlight influential image regions using <b>Grad-CAM</b>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="pg-card">
            <h4>1. Upload Leaf Photo</h4>
            <p>Upload a clear JPG, PNG, or WebP photograph of a single plant leaf.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="pg-card">
            <h4>2. Deep Learning Analysis</h4>
            <p>MobileNetV2 processes the 224×224 RGB leaf image and outputs top-3 class probabilities.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="pg-card">
            <h4>3. Guidance & Grad-CAM</h4>
            <p>View disease symptoms, prevention tips, and an approximate Grad-CAM heatmap overlay.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Supported Plant Categories")
    try:
        predictor = get_predictor()
        plants = sorted({parse_class_label(c)[0] for c in predictor.class_names})
        st.write(", ".join(f"**{p}**" for p in plants) + f" ({len(predictor.class_names)} total classes)")
    except Exception as exc:
        st.warning(f"Trained model not loaded yet: {exc}")

    st.success("Select **Disease Detection** in the left sidebar to upload a leaf image and run screening.")

# ---------------- PAGE 2: DISEASE DETECTION ----------------
elif page == "Disease Detection":
    st.title("🔍 Leaf Disease Detection")
    uploaded = st.file_uploader("Upload a plant leaf image", type=["jpg", "jpeg", "png", "bmp", "webp"])

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        col_img, col_res = st.columns([1, 1.3])

        with col_img:
            try:
                preview = Image.open(uploaded)
                st.image(preview, caption="Uploaded Leaf Image", use_container_width=True)
            except Exception as exc:
                st.error(f"Could not preview image: {exc}")

        with col_res:
            if st.button("🌿 Detect Disease", type="primary", use_container_width=True):
                try:
                    predictor = get_predictor()
                    result = predictor.predict(raw_bytes, confidence_threshold=conf_threshold)
                    st.session_state["last_prediction"] = result
                    st.session_state["last_image_bytes"] = raw_bytes
                except ValueError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Inference error: {exc}")

            if "last_prediction" in st.session_state:
                res = st.session_state["last_prediction"]
                if not res["is_confident"]:
                    st.warning(res["warning_message"])
                    st.caption(
                        "Note: Softmax confidence alone cannot reliably detect unknown diseases or non-leaf images."
                    )

                is_healthy = "healthy" in res["predicted_label"].lower()
                badge_cls = "pg-badge-healthy" if is_healthy else "pg-badge-disease"
                st.markdown(
                    f"""
                    <div class="pg-card">
                        <span class="{badge_cls}">{res['predicted_condition']}</span>
                        <h3 style="margin-top:0.6rem;">Predicted Plant: {res['predicted_plant']}</h3>
                        <p><b>Confidence:</b> {res['confidence_pct']:.2f}%</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.subheader("Top 3 Predictions")
                for pred in res["top_predictions"]:
                    st.progress(pred["confidence"], text=f"{pred['plant']} — {pred['condition']}: {pred['confidence_pct']:.2f}%")

                info = res["disease_info"]
                st.subheader("Disease Information & Care Guidance")
                st.write(f"**Description:** {info['description']}")
                st.write(f"**Possible Causes:** {info['causes']}")
                st.write("**Common Visible Symptoms:**")
                for s in info["symptoms"]:
                    st.markdown(f"- {s}")
                st.write("**Basic Prevention Measures:**")
                for p in info["prevention"]:
                    st.markdown(f"- {p}")
                st.write("**General Management Recommendations:**")
                for m in info["management"]:
                    st.markdown(f"- {m}")
    else:
        st.info("Upload a leaf photo above to begin.")

# ---------------- PAGE 3: VISUAL EXPLANATION ----------------
elif page == "Visual Explanation":
    st.title("🔥 Visual Explanation (Grad-CAM)")
    if "last_prediction" not in st.session_state:
        st.info("Run a prediction on the **Disease Detection** page first to generate a Grad-CAM explanation.")
    else:
        res = st.session_state["last_prediction"]
        predictor = get_predictor()
        gradcam = MobileNetGradCAM(predictor.model)
        try:
            heatmap_rgb, overlay_rgb = gradcam.generate(res["input_tensor"], res["rgb_image"])
        finally:
            gradcam.close()

        c1, c2, c3 = st.columns(3)
        c1.image(res["rgb_image"], caption="Original Uploaded Image", use_container_width=True)
        c2.image(heatmap_rgb, caption="Grad-CAM Heatmap", use_container_width=True)
        c3.image(overlay_rgb, caption="Combined Overlay", use_container_width=True)

        st.markdown(
            f"""
            <div class="pg-card">
            <h4>Interpretation Note</h4>
            <p>Warmer regions (red/yellow) indicate areas of the leaf that contributed most strongly to MobileNetV2's prediction of <b>{res['predicted_plant']} — {res['predicted_condition']}</b> ({res['confidence_pct']:.2f}%).</p>
            <p><i>Disclaimer: Grad-CAM provides an approximate model explanation and is not a precise disease segmentation mask.</i></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------- PAGE 4: MODEL PERFORMANCE ----------------
elif page == "Model Performance":
    st.title("📊 Model Performance & Evaluation")
    metrics_path = resolve_path(cfg["paths"]["model_metrics"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])

    if not metrics_path.exists():
        st.warning("Model metrics not found. Run `python -m src.models.evaluate` first.")
    else:
        with open(metrics_path, "r", encoding="utf-8") as f:
            m = json.load(f)

        st.write(f"**Architecture:** {m['architecture']} | **Supported Classes:** {m['num_classes']} | **Test Samples:** {m['test_samples']}")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Test Accuracy", f"{m['accuracy']:.2%}")
        k2.metric("Weighted Precision", f"{m['precision_weighted']:.2%}")
        k3.metric("Weighted Recall", f"{m['recall_weighted']:.2%}")
        k4.metric("Weighted F1-Score", f"{m['f1_weighted']:.2%}")

        c_left, c_right = st.columns(2)
        cm_img = reports_dir / "confusion_matrix.png"
        curves_img = reports_dir / "training_curves.png"
        if cm_img.exists():
            c_left.image(str(cm_img), caption="Test Confusion Matrix", use_container_width=True)
        if curves_img.exists():
            c_right.image(str(curves_img), caption="Training & Validation Curves", use_container_width=True)

        rep_txt = reports_dir / "classification_report.txt"
        if rep_txt.exists():
            with st.expander("Per-Class Classification Report"):
                st.code(rep_txt.read_text(encoding="utf-8"))

# ---------------- PAGE 5: ABOUT ----------------
elif page == "About":
    st.title("ℹ️ About PlantGuard AI")
    st.markdown(
        """
        <div class="pg-card">
        <h4>Project Objectives</h4>
        <p>PlantGuard AI demonstrates how transfer learning with <b>MobileNetV2</b> and explainable AI (<b>Grad-CAM</b>) can assist in screening visible plant leaf diseases locally on standard hardware.</p>

        <h4>Technologies Used</h4>
        <ul>
            <li>Python, PyTorch, Torchvision (MobileNetV2)</li>
            <li>OpenCV, Pillow, NumPy, Pandas, Scikit-learn, Matplotlib</li>
            <li>Grad-CAM Explainability & Streamlit Dashboard</li>
        </ul>

        <h4>Limitations</h4>
        <ul>
            <li>Predictions are strictly limited to the plant species and disease classes present in the training dataset.</li>
            <li>Softmax probabilities cannot reliably flag unknown diseases, nutrient deficiencies, or non-leaf images.</li>
            <li>This tool is an educational AI assistant and does not replace professional agricultural diagnosis.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
