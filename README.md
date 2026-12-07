# Plant Disease Classifier

This project trains a multi-class leaf-image classifier and provides a small
Streamlit app for trying predictions.

## Dataset layout

Place images in class-named folders, for example:

```text
data/PlantVillage/color/
  Apple___Apple_scab/
    image-001.jpg
  Apple___healthy/
    image-002.jpg
  Tomato___Late_blight/
    image-003.jpg
```

Use the PlantVillage **color** images for the starter training run. The scanner
accepts JPG, PNG, BMP, and WebP files in each class folder (including nested
folders). Unreadable images are reported and skipped. Exact duplicate images
are grouped using a normalized pixel fingerprint so a duplicate cannot land in
both training and evaluation splits. An identical image assigned to two
different class folders stops training and must be fixed.

## Setup and train

Use Python 3.10 or 3.11 in a virtual environment. TensorFlow support varies by
OS; running on Kaggle or Linux with a compatible TensorFlow installation is
recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py --data-dir data/PlantVillage/color --output-dir artifacts
```

The script makes a deterministic, stratified 70/15/15 train/validation/test
split grouped by image content. It trains MobileNetV2 with ImageNet weights,
augmentation, class weighting, early stopping, and learning-rate reduction.
If ImageNet weights cannot be downloaded, pass `--no-pretrained` to train from
random initialization. The first run may take a long time; use a GPU runtime
for a full dataset.

The test set is held out from training and model selection. Outputs in
`artifacts/` include the best model, class names, metadata, test metrics,
per-class metrics, training history, and confusion matrix.

For a stronger generalization check, prepare an **independent field-photo
dataset** in the same class-folder format and evaluate it separately:

```powershell
python train.py --data-dir data/PlantVillage/color `
  --external-data-dir data/field-photos --output-dir artifacts
```

External class-folder names must exactly match training class names (rename or
map folders only when the labels are genuinely equivalent). The external set
must not reuse images from the training dataset. Its metrics and confusion
matrix are saved separately from the internal test metrics. If you do not have
verified field photos, do not claim field-level accuracy.

## Run the prediction app

After training:

```powershell
streamlit run app.py
```

Upload a JPG, PNG, or WebP leaf photo. The app displays the top three predicted
classes. Softmax scores are **not calibrated probabilities** and should not be
interpreted as diagnostic certainty.

## Validation and limitations

Run the local data/split tests with:

```powershell
python -m unittest discover -s tests -v
```

PlantVillage images are mostly centered leaves on controlled backgrounds. A
random held-out split from PlantVillage—even when duplicates are grouped—does
not prove performance on field photos. Before making real-world accuracy
claims, evaluate on a separate field-photo dataset with verified labels and
class mappings. Treat the app as an educational prototype, not agricultural
diagnostic advice.
