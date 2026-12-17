import streamlit as st
import torch
from PIL import Image, ImageOps
from torchvision import models

st.set_page_config(page_title="Image Classifier", page_icon="🖼️")
st.title("🖼️ Image Classifier")
st.caption("A pretrained ResNet18 (trained on ImageNet's 1,000 categories) guesses what is in your photo.")
st.warning("Privacy: please do not upload private photos or photos of people. This model only knows 1,000 object, animal and scene labels.")

MAX_MB = 5

with st.sidebar:
    st.header("Settings")
    min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.50, 0.05)
    top_k = st.slider("Guesses to show", 1, 10, 5)
    st.caption("Below the minimum confidence, the app says it is not sure instead of announcing an answer.")


@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.eval()
    return model, weights.transforms(), weights.meta["categories"]


model, preprocess, categories = load_model()

uploaded = st.file_uploader("Upload a photo (JPG or PNG, up to 5 MB)", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    if uploaded.size > MAX_MB * 1024 * 1024:
        st.error(f"This file is larger than {MAX_MB} MB. Please upload a smaller photo.")
        st.stop()
    try:
        img = Image.open(uploaded)
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((1024, 1024))
    except Exception:
        st.error("Could not read this image. Try another file.")
        st.stop()

    st.image(img)

    batch = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(batch)[0], dim=0)
    values, indices = probs.topk(top_k)
    results = [(categories[int(i)], float(v)) for v, i in zip(values, indices)]
    best_label, best_p = results[0]

    if best_p >= min_conf:
        st.success(f"Best guess: **{best_label}** ({best_p:.1%})")
    else:
        st.warning(
            f"Not sure. The top guess is **{best_label}** at only {best_p:.1%}, "
            f"below your minimum of {min_conf:.0%}. The object may not be one of the 1,000 labels this model knows."
        )

    st.subheader("Top guesses")
    for label, p in results:
        st.write(f"{label}: {p:.1%}")
        st.progress(min(max(p, 0.0), 1.0))
else:
    st.info("Upload a photo to begin.")

st.caption("The model only knows 1,000 labels and cannot say 'none of these'. Similar labels (for example several breeds of cat or dog) share the probability. Confidence is not accuracy.")