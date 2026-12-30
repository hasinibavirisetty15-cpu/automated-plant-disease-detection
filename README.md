# Automated Plant Disease Detection Using Deep Learning and Cloud Deployment

A TensorFlow/Keras + EfficientNetB0 transfer-learning project for classifying PlantVillage leaf images. It includes data preparation, training, evaluation outputs, Grad-CAM, and a Streamlit interface.

> **Current status and limitations:** The dataset archive inspected for this project contained 20,638 images in 15 classes, while the brief describes approximately 54,000 images across 38 classes. A one-epoch EfficientNetB0 run and held-out validation evaluation were completed. The reloaded checkpoint measured 64.77% accuracy; the training log showed 83.28%, so results are provisional and the discrepancy is documented in the project report. Do not interpret these figures as a converged model's performance.

## Repository structure

The Python modules, Streamlit app, model checkpoint, and class labels are currently stored in the repository root:

- `app.py` — Streamlit image-upload interface
- `predict.py` — model loading, prediction, and Grad-CAM
- `model.py` — model definition
- `data.py` — data preparation utilities
- `train.py` — model training
- `evaluate.py` — evaluation utilities
- `check_dataset.py` — dataset inspection
- `best_model.keras` — trained model checkpoint
- `class_names.json` — class labels
- `metrics.json`, `classification_report.txt`, `confusion_matrix.png` — evaluation artifacts
- `PROJECT_REPORT.md` and `training_status.md` — project documentation

## Run the Streamlit app

1. Install Python 3.11 or 3.12.
2. Clone this repository and open its folder in a terminal.
3. Create and activate a virtual environment.
4. Install dependencies and launch the app:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app expects `best_model.keras` and `class_names.json` in the same directory as `app.py`. If either is missing, the app will show an error instead of attempting a prediction.

## Dataset

The project brief identifies the [PlantVillage dataset on Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease). Dataset access may require signing in to Kaggle and accepting its terms. The dataset itself is not included in this GitHub repository.

## Evaluation

The repository includes the recorded evaluation artifacts. The current run was limited to one epoch and its training-log accuracy differs from the reloaded-checkpoint evaluation. Treat the metrics as provisional; further training, reproducibility checks, and testing on independent field images are needed before practical use.

## Cloud deployment

To deploy with Streamlit Community Cloud, connect this repository, select the `main` branch, and set `app.py` as the main file. The deployment environment must install the packages in `requirements.txt` and have access to the two model files in the repository root. Check the deployment logs and test an image upload before sharing a live app URL.

## Responsible use

This is an educational screening prototype, not a diagnostic service. PlantVillage images are curated and may not represent real field conditions, lighting, backgrounds, or mixed symptoms. Model confidence is not calibrated certainty. Confirm suspected disease with a qualified agricultural expert and do not choose chemical treatments based only on this prediction.
