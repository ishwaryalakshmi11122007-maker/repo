
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras


ARTIFACTS = Path("artifacts")


# -------------------- DISEASE INFORMATION --------------------

DISEASE_GUIDE = {
    "Pepper__bell___Bacterial_spot": {
        "cause": "Bacterial infection commonly associated with Xanthomonas species.",
        "symptoms": "Small, dark or water-soaked leaf spots, sometimes surrounded by yellow areas.",
        "prevention": [
            "Use disease-free seeds and healthy transplants.",
            "Choose resistant pepper varieties where available.",
            "Avoid overhead watering and handling wet plants.",
            "Rotate crops and remove infected plant debris.",
            "Clean tools between plants.",
        ],
        "next": "Inspect nearby pepper plants and seek local agricultural advice if symptoms are spreading.",
    },
    "Pepper__bell___healthy": {
        "healthy": True,
        "cause": "No disease was identified among the classes supported by this model.",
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
            "Rotate crops.",
            "Remove infected leaves and crop debris.",
            "Maintain good spacing and airflow.",
            "Water at soil level.",
        ],
        "next": "Check older leaves and nearby potato plants for similar spots.",
    },
    "Potato___Late_blight": {
        "cause": "An oomycete disease caused by Phytophthora infestans.",
        "symptoms": "Water-soaked-looking dark patches that can enlarge rapidly, especially in cool, humid weather.",
        "prevention": [
            "Plant certified, disease-free seed potatoes.",
            "Remove volunteer potato plants and infected debris.",
            "Provide good airflow.",
            "Avoid prolonged leaf wetness.",
            "Monitor crops during cool, wet weather.",
        ],
        "next": "Rapidly spreading symptoms need prompt assessment by an agricultural specialist.",
    },
    "Potato___healthy": {
        "healthy": True,
        "cause": "No disease was identified among the classes supported by this model.",
        "symptoms": "The model classified the leaf as healthy, but other conditions may not be covered.",
        "prevention": [
            "Use certified seed potatoes.",
            "Rotate crops where possible.",
            "Maintain appropriate watering and soil drainage.",
            "Inspect plants regularly.",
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
            "Use drip irrigation where possible.",
            "Clean tools and remove infected debris.",
        ],
        "next": "Check nearby tomato and pepper plants for similar symptoms.",
    },
    "Tomato_Early_blight": {
        "cause": "A fungal disease commonly associated with Alternaria species, including A. solani.",
        "symptoms": "Brown spots with concentric, target-like rings, often on older leaves.",
        "prevention": [
            "Rotate crops and remove infected plant debris.",
            "Water at soil level.",
            "Use mulch to reduce soil splash.",
            "Provide sufficient spacing and airflow.",
            "Remove severely affected lower leaves carefully.",
        ],
        "next": "Inspect lower leaves and monitor whether the spots are spreading.",
    },
    "Tomato_Late_blight": {
        "cause": "An oomycete disease caused by Phytophthora infestans.",
        "symptoms": "Irregular, water-soaked-looking dark lesions that can spread quickly; pale growth may appear under humid conditions.",
        "prevention": [
            "Use healthy transplants and resistant varieties where available.",
            "Avoid overhead irrigation where practical.",
            "Maintain good airflow.",
            "Reduce prolonged leaf wetness.",
            "Remove volunteer tomato and potato plants.",
        ],
        "next": "Seek prompt agricultural assessment if symptoms spread rapidly. Late blight can affect both tomato and potato.",
    },
    "Tomato_Leaf_Mold": {
        "cause": "A fungal disease commonly associated with Passalora fulva.",
        "symptoms": "Pale yellow patches on upper leaf surfaces, sometimes with olive-green or brown fuzzy growth underneath.",
        "prevention": [
            "Improve ventilation around plants.",
            "Reduce excess humidity.",
            "Avoid overcrowding.",
            "Remove infected leaves and crop debris.",
            "Choose resistant varieties where available.",
        ],
        "next": "Inspect the undersides of leaves and improve airflow.",
    },
    "Tomato_Septoria_leaf_spot": {
        "cause": "A fungal disease caused by Septoria lycopersici.",
        "symptoms": "Numerous small circular spots with pale or grey centres and darker margins, often on older leaves.",
        "prevention": [
            "Remove infected lower leaves and crop debris.",
            "Use mulch to reduce soil splash.",
            "Water at the base of plants.",
            "Maintain spacing and airflow.",
            "Avoid handling wet foliage.",
        ],
        "next": "Monitor lower leaves and check whether spotting is moving upward.",
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "cause": "Feeding damage from spider mites, commonly the two-spotted spider mite (Tetranychus urticae).",
        "symptoms": "Fine pale speckling, yellowing or bronzing, and sometimes delicate webbing underneath leaves.",
        "prevention": [
            "Inspect leaf undersides regularly.",
            "Monitor plants during hot, dry conditions.",
            "Remove heavily infested plant material.",
            "Manage weeds around the growing area.",
            "Encourage natural predators.",
        ],
        "next": "Inspect leaf undersides for tiny moving mites or webbing before deciding on treatment.",
    },
    "Tomato__Target_Spot": {
        "cause": "A fungal disease commonly associated with Corynespora cassiicola.",
        "symptoms": "Brown circular leaf lesions that may develop concentric rings and yellow surrounding tissue.",
        "prevention": [
            "Use healthy transplants.",
            "Remove infected plant debris.",
            "Maintain spacing and airflow.",
            "Avoid prolonged leaf wetness.",
            "Rotate crops where practical.",
        ],
        "next": "Check other leaves and nearby plants for similar target-shaped lesions.",
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "cause": "A viral disease associated with begomoviruses transmitted by whiteflies.",
        "symptoms": "Upward-curling leaves, yellowing, smaller leaves and stunted plant growth.",
        "prevention": [
            "Use healthy transplants and resistant varieties where available.",
            "Monitor whiteflies using locally recommended integrated pest management.",
            "Control weeds that may host the virus or its insect vectors.",
            "Use suitable insect-exclusion netting where practical.",
            "Remove confirmed infected plants.",
        ],
        "next": "Check for whiteflies and seek confirmation. There is no curative treatment for a virus-infected plant.",
    },
    "Tomato__Tomato_mosaic_virus": {
        "cause": "A viral disease caused by Tomato mosaic virus (ToMV).",
        "symptoms": "Mosaic-like light and dark green patterns, leaf distortion and sometimes stunted growth.",
        "prevention": [
            "Use virus-free seeds and healthy transplants.",
            "Clean tools before handling healthy plants.",
            "Wash hands after handling suspected infected plants.",
            "Remove confirmed infected plants carefully.",
            "Choose resistant varieties where available.",
        ],
        "next": "Avoid handling healthy plants immediately after suspected infected plants and seek confirmation.",
    },
    "Tomato_healthy": {
        "healthy": True,
        "cause": "No disease was identified among the classes supported by this model.",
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


# -------------------- MODEL --------------------

@st.cache_resource
def load_model_and_metadata():
    model_path = ARTIFACTS / "plant_disease.keras"
    metadata_path = ARTIFACTS / "metadata.json"

    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            "Model artifacts are missing. Check the artifacts folder."
        )

    model = keras.models.load_model(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    return model, metadata


def show_disease_guide(class_name: str) -> None:
    guide = DISEASE_GUIDE.get(class_name)

    st.divider()
    st.subheader("Understanding the result")

    if guide is None:
        st.info("No additional information is available for this classification.")
        return

    if guide.get("healthy"):
        st.success("Healthy class predicted")
    else:
        st.warning("Possible disease classification")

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
        "Educational information only. This prediction is not a confirmed "
        "diagnosis. Consult an agricultural specialist before choosing treatment."
    )


def format_class_name(class_name: str) -> str:
    return (
        class_name
        .replace("___", " - ")
        .replace("__", " ")
        .replace("_", " ")
    )


# -------------------- PAGE --------------------

st.set_page_config(
    page_title="LeafCare | Plant Analysis",
    page_icon="🌿",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    .stApp {
        background: #FAFAF7;
        color: #26352B;
        font-family: 'DM Sans', sans-serif;
    }

    .block-container {
        max-width: 1050px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif;
        color: #244431;
        letter-spacing: -0.5px;
    }

    .wordmark {
        font-family: 'Manrope', sans-serif;
        font-size: 1.05rem;
        font-weight: 800;
        color: #244431;
        letter-spacing: -0.3px;
    }

    .intro {
        margin-top: 2.2rem;
        margin-bottom: 2rem;
        max-width: 650px;
    }

    .eyebrow {
        color: #718174;
        text-transform: uppercase;
        letter-spacing: 1.8px;
        font-size: 0.7rem;
        font-weight: 700;
        margin-bottom: 0.7rem;
    }

    .intro h1 {
        font-size: clamp(2rem, 4vw, 2.8rem);
        line-height: 1.15;
        margin-bottom: 0.7rem;
    }

    .intro p {
        color: #69766C;
        font-size: 0.96rem;
        line-height: 1.7;
        max-width: 580px;
    }

    .subtle-line {
        border-top: 1px solid #E4E9E1;
        margin: 1.5rem 0;
    }

    .small-label {
        color: #758477;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 1.4px;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }

    .prediction-title {
        font-family: 'Manrope', sans-serif;
        color: #244431;
        font-size: 1.55rem;
        font-weight: 800;
        line-height: 1.3;
        margin-bottom: 0.5rem;
    }

    .score {
        font-family: 'Manrope', sans-serif;
        color: #244431;
        font-size: 2rem;
        font-weight: 800;
    }

    .muted {
        color: #7B877D;
        font-size: 0.8rem;
    }

    .other-row {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        padding: 0.75rem 0;
        border-bottom: 1px solid #E9EDE7;
        color: #4F5D52;
        font-size: 0.88rem;
    }

    .other-row span:last-child {
        color: #244431;
        font-weight: 700;
    }

    .footer-note {
        border-top: 1px solid #E4E9E1;
        margin-top: 3rem;
        padding-top: 1rem;
        color: #7B877D;
        font-size: 0.76rem;
        line-height: 1.6;
    }

    [data-testid="stFileUploader"] {
        background: #FFFFFF;
        border: 1px solid #E1E8DF;
        border-radius: 10px;
        padding: 0.8rem;
    }

    [data-testid="stImage"] img {
        border-radius: 9px;
    }

    @media (max-width: 700px) {
        .block-container {
            padding-top: 1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------- HEADER --------------------

st.markdown(
    '<div class="wordmark">🌿 LeafCare</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="intro">
        <div class="eyebrow">Plant health · Image analysis</div>
        <h1>Understand what your leaves are telling you.</h1>
        <p>
            Upload a photograph of a leaf to explore possible plant diseases
            using an image classification model trained on selected
            PlantVillage classes.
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


# -------------------- UPLOAD --------------------

st.markdown('<div class="small-label">01 / Select a leaf photograph</div>',
            unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Upload a JPG, JPEG, PNG or WEBP image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded is None:
    st.info("Choose an image to begin. For best results, use a clear photograph showing one leaf.")
else:
    try:
        image = Image.open(uploaded).convert("RGB")
    except (OSError, ValueError):
        st.error("This image could not be opened. Please choose another image.")
        st.stop()

    st.image(image, caption="Uploaded photograph", width=480)

    # -------------------- PREDICTION --------------------

    try:
        image_size = int(metadata["image_size"])

        resized = image.resize(
            (image_size, image_size),
            Image.Resampling.BILINEAR,
        )

        batch = np.asarray(resized, dtype=np.float32)[np.newaxis, ...]

        probabilities = model.predict(batch, verbose=0)[0]
        names = list(metadata["class_names"])

        if len(probabilities) != len(names):
            st.error(
                "The model output and metadata class list do not match. "
                "Please check the model artifacts."
            )
            st.stop()

        top_indices = np.argsort(probabilities)[::-1][:3]

        top_index = int(top_indices[0])
        top_class = names[top_index]
        top_score = float(probabilities[top_index])

        st.markdown('<div class="subtle-line"></div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="small-label">02 / Classification result</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="prediction-title">{html.escape(format_class_name(top_class))}</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="score">{top_score:.1%}</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="muted">Model score · Uncalibrated</div>',
            unsafe_allow_html=True,
        )

        st.progress(float(np.clip(top_score, 0.0, 1.0)))

        st.markdown("**Other possible classifications**")

        for index in top_indices[1:]:
            index = int(index)
            other_name = format_class_name(names[index])
            other_score = float(probabilities[index])

            st.markdown(
                f"""
                <div class="other-row">
                    <span>{html.escape(other_name)}</span>
                    <span>{other_score:.1%}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Show the guide once, outside the other-predictions loop.
        show_disease_guide(top_class)

    except (ValueError, TypeError, KeyError, IndexError) as error:
        st.error(f"Unable to analyse this image: {error}")


# -------------------- FOOTER --------------------

st.markdown(
    """
    <div class="footer-note">
        <strong>About this tool</strong><br>
        LeafCare provides educational, model-generated predictions.
        It is not a professional plant diagnosis. The model covers 15 selected
        classes across pepper, potato and tomato. Results on real-world field
        photographs may differ, and model scores are not calibrated certainty.
    </div>
    """,
    unsafe_allow_html=True,
)
