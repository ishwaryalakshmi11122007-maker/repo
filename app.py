from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow import keras


ARTIFACTS = Path("artifacts")


@st.cache_resource
def load_model_and_metadata() -> tuple[keras.Model, dict[str, object]]:
    model_path = ARTIFACTS / "plant_disease.keras"
    metadata_path = ARTIFACTS / "metadata.json"
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            "Model artifacts are missing. Train the model first with `python train.py ...`."
        )
    model = keras.models.load_model(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, metadata


st.set_page_config(page_title="Plant Disease Classifier")
st.title("Plant Disease Classifier")
st.write("Upload a clear leaf photo to see the model's top predictions.")
st.caption(
    "Predictions are not a diagnosis. The displayed softmax scores are uncalibrated "
    "and may be unreliable for field photos unlike the training images."
)

try:
    model, metadata = load_model_and_metadata()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

uploaded = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png", "webp"])
if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
    except (OSError, ValueError) as error:
        st.error(f"Could not read the uploaded image: {error}")
        st.stop()

    st.image(image, caption="Uploaded image", use_container_width=True)
    image_size = int(metadata["image_size"])
    resized = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    batch = np.asarray(resized, dtype=np.float32)[np.newaxis, ...]
    probabilities = model.predict(batch, verbose=0)[0]
    names = list(metadata["class_names"])
    top_indices = np.argsort(probabilities)[::-1][: min(3, len(names))]

    st.subheader(f"Top prediction: {names[int(top_indices[0])].replace('___', ' - ')}")
    st.write(f"Model score: {float(probabilities[top_indices[0]]):.1%}")
    st.write("Other top predictions:")
    for index in top_indices[1:]:
        st.write(f"- {names[int(index)].replace('___', ' - ')}: {float(probabilities[index]):.1%}")
