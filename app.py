
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras


ARTIFACTS = Path("artifacts")

DISEASE_GUIDE = {
    "Pepper__bell___Bacterial_spot": {
        "cause": "Bacterial infection commonly associated with Xanthomonas species.",
        "symptoms": "Small, dark or water-soaked leaf spots, sometimes surrounded by yellow areas.",
        "prevention": [
            "Use disease-free seeds and healthy transplants.",
            "Choose resistant pepper varieties where available.",
            "Avoid overhead watering and handling wet plants.",
            "Rotate crops and remove infected plant debris.",
            "Clean tools and equipment between plants.",
        ],
        "next": "Inspect nearby pepper plants and seek local agricultural advice if symptoms are spreading.",
    },
    "Pepper__bell___healthy": {
        "healthy": True,
        "cause": "No disease was identified among the supported classes in this image.",
        "symptoms": "The model classified the leaf as healthy. This does not rule out every possible plant problem.",
        "prevention": [
            "Water near the soil rather than over the leaves.",
            "Maintain suitable spacing and airflow.",
            "Inspect both sides of leaves regularly.",
            "Use healthy seeds and planting material.",
        ],
        "next": "Continue routine monitoring and good plant-care practices.",
    },
    "Potato___Early_blight": {
        "cause": "A fungal disease commonly caused by Alternaria solani.",
        "symptoms": "Brown leaf spots that may develop concentric rings, often beginning on older leaves.",
        "prevention": [
            "Use healthy seed potatoes.",
            "Rotate crops and avoid planting potatoes repeatedly in the same area.",
            "Remove infected leaves and crop debris.",
            "Maintain good spacing and airflow.",
            "Water at soil level to reduce leaf wetness.",
        ],
        "next": "Check older leaves and nearby potato plants for similar spots.",
    },
    "Potato___Late_blight": {
        "cause": "A destructive oomycete disease caused by Phytophthora infestans.",
        "symptoms": "Water-soaked-looking dark patches that can enlarge rapidly, especially in cool, humid weather.",
        "prevention": [
            "Plant certified, disease-free seed potatoes.",
            "Remove volunteer potato plants and infected crop debris.",
            "Provide good airflow and avoid prolonged leaf wetness.",
            "Avoid overhead irrigation where practical.",
            "Monitor crops carefully during cool, wet weather.",
        ],
        "next": "Rapidly spreading symptoms need prompt assessment by an agricultural specialist.",
    },
    "Potato___healthy": {
        "healthy": True,
        "cause": "No disease was identified among the supported classes in this image.",
        "symptoms": "The model classified the leaf as healthy, but other conditions may not be covered by the model.",
        "prevention": [
            "Use certified seed potatoes.",
            "Rotate crops where possible.",
            "Maintain appropriate watering and soil drainage.",
            "Inspect plants regularly for unusual changes.",
        ],
        "next": "Continue routine crop monitoring.",
    },
    "Tomato_Bacterial_spot": {
        "cause": "Bacterial infection commonly associated with Xanthomonas species.",
        "symptoms": "Small dark or water-soaked spots on leaves; lesions may also appear on stems and fruit.",
        "prevention": [
            "Use disease-free seeds and transplants.",
            "Choose resistant varieties where available.",
            "Avoid working among wet plants.",
            "Use drip irrigation instead of overhead watering where possible.",
            "Clean tools and remove infected crop debris.",
        ],
        "next": "Check nearby tomato and pepper plants, as bacterial spot can affect both crops.",
    },
    "Tomato_Early_blight": {
        "cause": "A fungal disease commonly associated with Alternaria species, including A. solani.",
        "symptoms": "Brown spots with concentric, target-like rings, often on older leaves.",
        "prevention": [
            "Rotate crops and remove infected plant debris.",
            "Water at soil level and avoid wetting foliage.",
            "Use mulch to reduce soil splash.",
            "Provide sufficient spacing and airflow.",
            "Remove severely affected lower leaves carefully.",
        ],
        "next": "Inspect lower leaves and monitor whether the spots are spreading.",
    },
    "Tomato_Late_blight": {
        "cause": "An oomycete disease caused by Phytophthora infestans.",
        "symptoms": "Irregular, water-soaked-looking dark lesions that can spread quickly; pale or whitish growth may appear under humid conditions.",
        "prevention": [
            "Use healthy transplants and resistant varieties where available.",
            "Avoid overhead irrigation where practical.",
            "Maintain good airflow and reduce prolonged leaf wetness.",
            "Remove volunteer tomato and potato plants.",
            "Monitor carefully during cool, wet weather.",
        ],
        "next": "Seek prompt agricultural assessment if symptoms spread rapidly. Late blight can affect both tomato and potato.",
    },
    "Tomato_Leaf_Mold": {
        "cause": "A fungal disease commonly associated with Passalora fulva.",
        "symptoms": "Pale yellow patches on upper leaf surfaces, sometimes with olive-green or brown fuzzy growth underneath.",
        "prevention": [
            "Improve ventilation around plants.",
            "Reduce excess humidity and prolonged leaf wetness.",
            "Avoid overcrowding plants.",
            "Remove infected leaves and crop debris.",
            "Choose resistant varieties where available.",
        ],
        "next": "Inspect the undersides of leaves and improve airflow around the plant.",
    },
    "Tomato_Septoria_leaf_spot": {
        "cause": "A fungal disease caused by Septoria lycopersici.",
        "symptoms": "Numerous small circular spots with pale or grey centres and darker margins, often on older leaves.",
        "prevention": [
            "Remove infected lower leaves and crop debris.",
            "Use mulch to reduce soil splash.",
            "Water at the base of plants.",
            "Maintain spacing and good airflow.",
            "Rotate crops and avoid handling wet foliage.",
        ],
        "next": "Monitor lower leaves and check whether spotting is moving upward.",
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "cause": "Feeding damage from spider mites, commonly the two-spotted spider mite (Tetranychus urticae).",
        "symptoms": "Fine pale speckling on leaves, yellowing or bronzing, and sometimes delicate webbing underneath.",
        "prevention": [
            "Inspect the undersides of leaves regularly.",
            "Monitor plants during hot, dry conditions.",
            "Remove heavily infested plant material carefully.",
            "Manage weeds around the growing area.",
            "Encourage natural predators and avoid unnecessary broad-spectrum insecticides.",
        ],
        "next": "Inspect leaf undersides closely for tiny moving mites or webbing before deciding on treatment.",
    },
    "Tomato__Target_Spot": {
        "cause": "A fungal disease commonly associated with Corynespora cassiicola.",
        "symptoms": "Brown circular leaf lesions that may develop concentric rings and yellow surrounding tissue.",
        "prevention": [
            "Use healthy transplants.",
            "Remove infected plant debris.",
            "Maintain spacing and airflow.",
            "Avoid prolonged leaf wetness and overhead watering.",
            "Rotate crops where practical.",
        ],
        "next": "Check other leaves and nearby plants for similar target-shaped lesions.",
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "cause": "Tomato yellow leaf curl disease is associated with begomoviruses transmitted by whiteflies.",
        "symptoms": "Upward-curling leaves, yellowing, smaller leaves and stunted plant growth.",
        "prevention": [
            "Use healthy transplants and resistant varieties where available.",
            "Monitor and manage whiteflies using locally recommended integrated pest management.",
            "Control weeds that may host the virus or its insect vectors.",
            "Use suitable insect-exclusion netting where practical.",
            "Remove confirmed infected plants to limit sources of infection.",
        ],
        "next": "Check for whiteflies and seek confirmation. There is no curative treatment for a virus-infected plant.",
    },
    "Tomato__Tomato_mosaic_virus": {
        "cause": "A viral disease caused by Tomato mosaic virus (ToMV), a tobamovirus.",
        "symptoms": "Mosaic-like light and dark green patterns, leaf distortion and sometimes stunted growth.",
        "prevention": [
            "Use virus-free seeds and healthy transplants.",
            "Clean tools and equipment before handling healthy plants.",
            "Wash hands after handling suspected infected plants.",
            "Remove confirmed infected plants carefully.",
            "Choose resistant varieties where available.",
        ],
        "next": "Avoid handling healthy plants immediately after suspected infected plants and seek confirmation.",
    },
    "Tomato_healthy": {
        "healthy": True,
        "cause": "No disease was identified among the supported classes in this image.",
        "symptoms": "The model classified the leaf as healthy. Other diseases, pests or nutrient problems may still be present.",
        "prevention": [
            "Maintain consistent watering.",
            "Provide adequate sunlight and airflow.",
            "Inspect both sides of leaves regularly.",
            "Use healthy planting material.",
            "Remove dead or decaying plant debris.",
        ],
        "next": "Continue normal plant care and monitor for changes.",
    },
}


def show_disease_guide(class_name: str) -> None:
    guide = DISEASE_GUIDE.get(class_name)

    st.divider()
    st.markdown("**03 / Plant health guide**")

    if guide is None:
        st.info("No additional information is available for this classification.")
        return

    if guide.get("healthy"):
        st.success("Healthy class predicted")
    else:
        st.info("Disease information for the predicted class")

    st.markdown("**Likely cause**")
    st.write(guide["cause"])

    st.markdown("**Common symptoms**")
    st.write(guide["symptoms"])

    st.markdown("**Prevention and care**")
    for item in guide["prevention"]:
        st.markdown(f"- {item}")

    st.markdown("**What to do next**")
    st.write(guide["next"])

    st.caption(
        "This guide is educational. The image prediction is not a confirmed diagnosis. "
        "Consult a local agricultural specialist before choosing a treatment."
    )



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
                show_disease_guide(names[int(top_indices[0])])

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
