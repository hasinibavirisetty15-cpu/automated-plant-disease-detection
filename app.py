"""Streamlit interface for PlantVillage disease classification."""
from pathlib import Path
import streamlit as st
from PIL import Image
from predict import Predictor

st.set_page_config(page_title="LeafLens | Plant Health", page_icon="🌿", layout="wide")
ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "best_model.keras"
LABELS = ROOT / "class_names.json"

st.markdown("<style>.block-container{max-width:1100px;padding-top:2rem}.hero{padding:1.5rem 2rem;border-radius:18px;background:linear-gradient(120deg,#e8f5e9,#f4fbf5);}</style>", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🌿 LeafLens</h1><p>Plant leaf disease screening, powered by deep learning</p></div>', unsafe_allow_html=True)
st.write("Upload a clear leaf photo for a preliminary prediction. Results are educational and need expert confirmation.")

@st.cache_resource
def load_predictor():
    return Predictor(MODEL, LABELS)

uploaded = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png", "webp"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    left, right = st.columns([1, 1])
    with left:
        st.image(image, caption="Uploaded leaf", use_container_width=True)
    with right:
        if not MODEL.exists() or not LABELS.exists():
            st.error("The model files best_model.keras and class_names.json are missing from the repository root.")
        elif st.button("Analyze leaf", type="primary"):
            try:
                result = load_predictor().predict(image)
                st.subheader(result["display_name"])
                st.metric("Model confidence", f'{result["confidence"]:.1%}')
                st.info("Status: " + ("Healthy class" if result["is_healthy"] else "Disease class") + " — confirm with a qualified agricultural expert.")
                st.progress(float(result["confidence"]))
                st.caption("Top predictions")
                for prediction, probability in result["top_predictions"].items():
                    st.write(f"**{prediction}** — {probability:.1%}")
                    st.progress(float(probability))
                cam = load_predictor().gradcam(image)
                if cam is not None:
                    st.image(cam, caption="Grad-CAM: regions influencing this prediction (not a diagnosis)", use_container_width=True)
                st.markdown("**General next steps**")
                st.write("Isolate potentially affected plants when practical, inspect nearby leaves, and seek local agricultural extension guidance. Improve photo quality and retest if the image is blurry. Do not select treatment from this model alone.")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
else:
    st.info("For best results, photograph one leaf in focus with even lighting and a simple background.")

with st.expander("About this tool"):
    st.write("The classifier is intended for learning and preliminary screening on PlantVillage-like images. Field photos can differ from the training set. It does not replace diagnosis by an agricultural professional.")
