# Plant Disease Classifier

An image-based plant disease classification application powered by **MobileNetV2** and TensorFlow. It identifies leaf conditions across 15 classes covering bell pepper, potato, and tomato plants.

## Model Overview

| Property | Details |
|---|---|
| Architecture | MobileNetV2 |
| Approach | Transfer learning and fine-tuning |
| Dataset | PlantVillage |
| Input image size | 224 × 224 |
| Number of classes | 15 |
| Test accuracy | 94.89% |
| Test images | 4,128 |

The model was trained using a Kaggle GPU environment and exported for application integration.

## Supported Classes

**Bell Pepper**
- Bacterial Spot
- Healthy

**Potato**
- Early Blight
- Late Blight
- Healthy

**Tomato**
- Bacterial Spot
- Early Blight
- Late Blight
- Leaf Mold
- Septoria Leaf Spot
- Spider Mites
- Target Spot
- Yellow Leaf Curl Virus
- Mosaic Virus
- Healthy

## Project Structure

```text
repo/
├── app.py
├── artifacts/
│   ├── plant_disease.keras
│   └── metadata.json
├── data_utils.py
├── train.py
├── requirements.txt
├── tests/
└── README.md
```

## Running the Application

Use a compatible Python environment with TensorFlow installed.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload a JPG, JPEG, PNG, or WebP leaf image to receive the model's top three predictions.

## Model Evaluation

The model achieved **94.89% accuracy** on a held-out test set of 4,128 PlantVillage images.

This result measures performance on the specified dataset split. It does not guarantee equivalent performance on photographs taken in real agricultural environments.

## Limitations

- Supports only the 15 classes listed above.
- Does not identify every possible plant disease.
- Field photographs may differ significantly from the training images.
- Prediction scores are not calibrated probabilities.
- Results should not be treated as professional agricultural diagnosis.

## Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- NumPy
- Pillow
- Streamlit
- PlantVillage Dataset
