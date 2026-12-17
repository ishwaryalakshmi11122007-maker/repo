
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras


ARTIFACTS = Path("artifacts")


# -------------------- PAGE CONFIG --------------------

st.set_page_config(
    page_title="LeafCare | Plant Health",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# -------------------- MODEL LOADING --------------------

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


# -------------------- CUSTOM DESIGN --------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --forest: #193D2C;
        --forest-light: #28583E;
        --sage: #E8EFE7;
        --cream: #F7F8F4;
        --ink: #202C24;
        --muted: #718076;
        --line: #E1E7DF;
    }

    .stApp {
        background: var(--cream);
        color: var(--ink);
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stToolbar"] {
        visibility: hidden;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, p, div {
        font-family: 'DM Sans', sans-serif;
    }

    .brand-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.5rem 0 1.5rem 0;
    }

    .brand-name {
        font-family: 'Manrope', sans-serif;
        color: var(--forest);
        font-size: 1.15rem;
        font-weight: 800;
        letter-spacing: -0.5px;
    }

    .brand-tag {
        color: #758378;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 1.5px;
    }

    .hero {
        background: linear-gradient(115deg, #193D2C 0%, #28583E 100%);
        border-radius: 18px;
        padding: 2.6rem 2.8rem;
        color: white;
        margin-bottom: 2rem;
    }

    .hero-label {
        color: #C5D9C9;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 0.8rem;
    }

    .hero-title {
        color: #FFFFFF;
        font-family: 'Manrope', sans-serif;
        font-size: clamp(2rem, 4vw, 3rem);
        line-height: 1.15;
        font-weight: 800;
        letter-spacing: -1.5px;
        margin: 0 0 0.8rem 0;
    }

    .hero-copy {
        color: #E0EAE1;
        font-size: 1rem;
        line-height: 1.7;
        max-width: 580px;
        margin: 0;
    }

    .section-heading {
        color: var(--forest);
        font-family: 'Manrope', sans-serif;
        font-size: 1.3rem;
        font-weight: 800;
        letter-spacing: -0.4px;
        margin: 0 0 0.3rem 0;
    }

    .section-copy {
        color: var(--muted);
        font-size: 0.88rem;
        margin-bottom: 1.2rem;
    }

    .panel {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 1.35rem;
        min-height: 300px;
    }

    .panel-title {
        color: var(--forest);
        font-family: 'Manrope', sans-serif;
        font-size: 1rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
    }

    .panel-description {
        color: var(--muted);
        font-size: 0.82rem;
        margin-bottom: 1rem;
    }

    .upload-note {
        color: #829087;
        font-size: 0.76rem;
        text-align: center;
        margin-top: 0.6rem;
    }

    .empty-state {
        min-height: 210px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 1.5rem;
        border: 1px dashed #CAD6CA;
        border-radius: 12px;
        background: #FAFCF9;
    }

    .empty-icon {
        font-size: 2.2rem;
        margin-bottom: 0.8rem;
    }

    .empty-title {
        color: var(--forest);
        font-weight: 700;
        font-size: 0.95rem;
        margin-bottom: 0.35rem;
    }

    .empty-copy {
        color: var(--muted);
        font-size: 0.8rem;
        max-width: 230px;
        line-height: 1.6;
    }

    .result-label {
        color: #758378;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 1.3px;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
    }

    .result-name {
        color: var(--forest);
        font-family: 'Manrope', sans-serif;
        font-size: 1.5rem;
        font-weight: 800;
        line-height: 1.3;
        margin-bottom: 0.7rem;
    }

    .score-number {
        color: var(--forest);
        font-family: 'Manrope', sans-serif;
        font-size: 2rem;
        font-weight: 800;
    }

    .score-caption {
        color: var(--muted);
        font-size: 0.78rem;
        margin-bottom: 0.6rem;
    }

    .other-heading {
        color: var(--forest);
        font-weight: 700;
        font-size: 0.86rem;
        margin: 1.5rem 0 0.8rem 0;
    }

    .prediction-row {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        color: #536258;
        font-size: 0.82rem;
        padding: 0.65rem 0;
        border-bottom: 1px solid #EDF0EC;
    }

    .prediction-value {
        color: var(--forest);
        font-weight: 700;
        white-space: nowrap;
    }

    .notice {
        background: #F0F4EF;
        border-left: 3px solid #6C9271;
        border-radius: 5px;
        padding: 0.85rem 1rem;
        color: #5F7063;
        font-size: 0.78rem;
        line-height: 1.6;
        margin-top: 1.3rem;
    }

    .footer {
        border-top: 1px solid var(--line);
        margin-top: 2.5rem;
        padding-top: 1.2rem;
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        color: #829087;
        font-size: 0.74rem;
    }

    [data-testid="stFileUploader"] {
        background: #FAFCF9;
        border: 1px dashed #B9CBB9;
        border-radius: 12px;
        padding: 0.8rem;
    }

    [data-testid="stFileUploader"] section {
        background: transparent;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] {
        color: #536258;
    }

    [data-testid="stImage"] img {
        border-radius: 10px;
    }

    .stButton button {
        background: var(--forest);
        color: white;
        border: 1px solid var(--forest);
        border-radius: 8px;
    }

    .stButton button:hover {
        background: var(--forest-light);
        color: white;
        border-color: var(--forest-light);
    }

    @media (max-width: 700px) {
        .hero {
            padding: 1.8rem;
        }

        .brand-tag {
            font-size: 0.58rem;
        }

        .footer {
            flex-direction: column;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------- BRAND HEADER --------------------

st.markdown(
    """
    <div class="brand-row">
        <div class="brand-name">🌿 LeafCare</div>
        <div class="brand-tag">PLANT HEALTH INTELLIGENCE</div>
    </div>

    <div class="hero">
        <div class="hero-label">AI-assisted plant analysis</div>
        <div class="hero-title">A healthier plant<br>starts with understanding.</div>
        <p class="hero-copy">
            Upload a clear leaf image to explore possible plant diseases
            through an image classification model.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# -------------------- LOAD MODEL --------------------

try:
    model, metadata = load_model_and_metadata()
except (FileNotFoundError, OSError, ValueError) as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()


# -------------------- MAIN WORKSPACE --------------------

st.markdown(
    """
    <div class="section-heading">Leaf analysis workspace</div>
    <div class="section-copy">
        Upload a leaf photograph to generate a classification result.
    </div>
    """,
    unsafe_allow_html=True,
)

upload_col, result_col = st.columns([1, 1], gap="large")

with upload_col:
    st.markdown(
        """
        <div class="panel">
            <div class="panel-title">01 / Upload image</div>
            <div class="panel-description">
                Choose a clear photograph of a plant leaf.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Choose a leaf image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

    st.markdown(
        '<div class="upload-note">Supported formats: JPG · PNG · WEBP</div>',
        unsafe_allow_html=True,
    )

    image = None

    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert("RGB")
            st.image(
                image,
                caption="Uploaded leaf photograph",
                use_container_width=True,
            )
        except (OSError, ValueError):
            st.error("This image could not be opened. Please upload another image.")
            st.stop()
    else:
        st.markdown(
            """
            <div class="empty-state">
                <div class="empty-icon">📷</div>
                <div class="empty-title">Your image goes here</div>
                <div class="empty-copy">
                    Select a clear leaf photograph to begin the analysis.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# -------------------- PREDICTION --------------------

with result_col:
    st.markdown(
        """
        <div class="panel">
            <div class="panel-title">02 / Analysis results</div>
            <div class="panel-description">
                Your model-generated classification will appear here.
            </div>
        """,
        unsafe_allow_html=True,
    )

    if image is None:
        st.markdown(
            """
            <div class="empty-state">
                <div class="empty-icon">⌁</div>
                <div class="empty-title">Waiting for an image</div>
                <div class="empty-copy">
                    Upload a leaf photograph to view the predicted condition
                    and other possible classifications.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:
        try:
            image_size = int(metadata["image_size"])
            resized = image.resize(
                (image_size, image_size),
                Image.Resampling.BILINEAR,
            )
            batch = np.asarray(resized, dtype=np.float32)[np.newaxis, ...]

            probabilities = model.predict(batch, verbose=0)[0]
            names = list(metadata["class_names"])

            top_indices = np.argsort(probabilities)[::-1][
                : min(3, len(names))
            ]

            top_name = names[int(top_indices[0])].replace("___", " - ")
            top_name = top_name.replace("__", " ").replace("_", " ")
            top_score = float(probabilities[top_indices[0]])

            st.markdown(
                f"""
                <div class="result-label">Most likely classification</div>
                <div class="result-name">{html.escape(top_name)}</div>
                <div class="score-number">{top_score:.1%}</div>
                <div class="score-caption">Model score · Uncalibrated</div>
                """,
                unsafe_allow_html=True,
            )

            st.progress(min(max(top_score, 0.0), 1.0))

            st.markdown(
                '<div class="other-heading">Other possible classifications</div>',
                unsafe_allow_html=True,
            )

            for index in top_indices[1:]:
                name = names[int(index)].replace("___", " - ")
                name = name.replace("__", " ").replace("_", " ")
                score = float(probabilities[index])

                st.markdown(
                    f"""
                    <div class="prediction-row">
                        <span>{html.escape(name)}</span>
                        <span class="prediction-value">{score:.1%}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        except (ValueError, TypeError, KeyError, IndexError) as error:
            st.error(f"Unable to analyse this image: {error}")

    st.markdown("</div>", unsafe_allow_html=True)


# -------------------- DISCLAIMER AND FOOTER --------------------

st.markdown(
    """
    <div class="notice">
        <strong>Important:</strong> This tool provides educational,
        model-generated predictions, not a professional plant diagnosis.
        It was trained on selected PlantVillage image classes.
        Results on real-world field photographs may differ, and model
        scores should not be interpreted as calibrated certainty.
    </div>

    <div class="footer">
        <span>LEAFCARE · PLANT DISEASE CLASSIFICATION</span>
        <span>AI-assisted analysis · Educational use</span>
    </div>
    """,
    unsafe_allow_html=True,
)
