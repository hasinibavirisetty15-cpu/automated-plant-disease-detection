# Automated Plant Disease Detection Using Deep Learning and Cloud Deployment

A TensorFlow/Keras + EfficientNetB0 transfer-learning project for classifying PlantVillage leaf images. Includes deterministic data splitting, training augmentation, evaluation scripts, Grad-CAM, and a Streamlit interface.

> **Status:** The Kaggle archive was downloaded and inspected. The usable primary tree contains 20,638 images in 15 classes (the brief says ~54,000/38). A one-epoch EfficientNetB0 run and held-out evaluation completed. The reloaded checkpoint measured 64.77% accuracy; the training log showed 83.28%, a discrepancy that is documented in the report and makes performance provisional. The 17 MB local model file is in `models/` and is included in the ZIP backup.


## Project layout

```text
app.py                 Streamlit interface
src/data.py            Folder dataset loader and training augmentation
src/model.py           EfficientNetB0 transfer learning model
src/predict.py         Prediction and Grad-CAM
scripts/check_dataset.py  Image inventory
scripts/train.py       Training and best checkpoint
scripts/evaluate.py    Metrics, classification report, confusion matrix
data/                  Local dataset (ignored by Git)
models/                Local trained model and class names
outputs/               Generated reports and figures
docs/                  Learning guide and presentation script
```

## Setup

Python 3.12 was used for the completed run. Use a virtual environment. Install with `pip install -r requirements.txt`. TensorFlow installation can depend on OS and hardware; use the official TensorFlow installation instructions if the pinned package is not available for your platform.

Download the dataset from [Kaggle: emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease). Kaggle may require account sign-in and acceptance of dataset terms. Extract it so the directory passed to `--data` contains one folder per class, each containing images. Common layouts include `data/PlantVillage/<class>/*.jpg`; if extraction creates an extra wrapper folder, pass the inner class-folder directory.

Check the local files:

```bash
python scripts/check_dataset.py data/PlantVillage
```

Train (downloads ImageNet EfficientNet weights on first run):

```bash
python -m scripts.train --data data/PlantVillage --epochs 12 --batch-size 32 --seed 42 --architecture efficientnetb0
# Use --architecture baseline-cnn for the small from-scratch CNN
```

The best validation checkpoint is `models/best_model.keras`; class labels are `models/class_names.json`. Evaluate the deterministic 20% validation split:

```bash
python -m scripts.evaluate
```

Generated outputs are `outputs/metrics.json`, `outputs/classification_report.txt`, and `outputs/confusion_matrix.png`. These are produced only by actual evaluation.

Run locally:

```bash
streamlit run app.py
```

The app needs both model files. Predictions are preliminary and should be verified by an agricultural expert. No chemical treatment is prescribed.

## Cloud deployment

Push source to GitHub, ensure a trained model and `models/class_names.json` are available to the deployment environment, then create a Streamlit Community Cloud app pointing to `app.py` and `requirements.txt`. The trained 17 MB checkpoint is included by the current `.gitignore` rules and can be committed with the source. The dataset and backup ZIP are excluded from Git. Do not publish a live URL until Streamlit confirms deployment.

## Reproducibility and limits

Seed: 42. Image size: 224×224. Split: deterministic, class-stratified 80/20 training/validation from class folders. Augmentation is applied only to training data. The current evaluation split is a validation split, not an independent external test set. The performed run used only one epoch. The training log and reloaded checkpoint evaluation differ; see `docs/PROJECT_REPORT.md`. PlantVillage images are curated and may not represent field lighting, backgrounds, cultivars, or mixed symptoms. Confidence is not calibrated certainty.

See [docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md) for simple explanations and [docs/PRESENTATION_SCRIPT.md](docs/PRESENTATION_SCRIPT.md) for a 7–10 minute demonstration script. See `docs/PROJECT_REPORT.md` for the project report.
