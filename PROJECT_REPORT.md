# Automated Plant Disease Detection Using Deep Learning and Cloud Deployment

## Abstract
This project implements leaf image classification with a baseline CNN and an EfficientNetB0 transfer-learning model. The real Kaggle archive was downloaded and inspected, and one full training epoch of EfficientNetB0 was run. The held-out evaluation script produced metrics, a class report, and a confusion matrix. A reloaded-checkpoint discrepancy is documented below; the reported evaluation is provisional.

## Introduction and problem statement
Plant disease can reduce crop yield. Manual inspection requires time and expertise. The project explores a browser-based preliminary screening tool that predicts a label from a leaf photograph. The prediction is educational and must be confirmed by an agricultural expert.

## Objectives
- Load labeled leaf images and apply consistent preprocessing.
- Train a compact transfer-learning classifier with reproducible settings.
- Measure accuracy, weighted precision, recall, and F1; save classification report and confusion matrix.
- Explain a prediction with Grad-CAM where supported.
- Provide an upload, preview, prediction, and general guidance interface.

## Dataset description
The requested source is Kaggle PlantVillage (`emmarex/plantdisease`). The brief describes approximately 54,000 images in 38 categories. Direct download succeeded. Inspecting the archive found 20,638 images in 15 class folders in the primary tree; the archive also contained a duplicate copy under a differently cased top-level path, which was excluded. This measured local inventory differs from the brief's approximate counts.

## Technologies
Python, TensorFlow/Keras, EfficientNetB0, Streamlit, NumPy, Pillow, scikit-learn, Matplotlib.

## System architecture
```text
Kaggle class folders → resize/batch → training-only augmentation → EfficientNetB0 + classifier
                                                  ↓
                                    best validation checkpoint
                                                  ↓
upload → RGB resize → softmax probabilities → label/confidence → optional Grad-CAM
```

## Preprocessing and augmentation
Images are decoded as RGB and resized to 224×224. The loader sorts the class folders, assigns integer labels, and uses a deterministic 80/20 split within each class. Training batches use random horizontal/vertical flips, rotation, zoom, and contrast; validation data is unaugmented. The EfficientNet application includes its expected input scaling behavior.

## Model and training methodology
The default model uses ImageNet-pretrained EfficientNetB0 without its original classifier, global average pooling, dropout, and a new softmax output sized to the 15 discovered classes. The baseline option is a small three-block CNN trained from scratch. The completed run trained the EfficientNet classifier head for one epoch using Adam at 0.001, sparse categorical cross-entropy, seed 42, batch size 32, and class-stratified 80/20 split. It used random flips, rotation, zoom, and contrast on training images only. The best checkpoint is saved separately. Further epochs and fine-tuning are still needed.

## Evaluation metrics and actual results
Metrics use the deterministic stratified validation split (4,127 images, all 15 categories). The evaluation script reloaded the saved checkpoint and measured: accuracy 64.77%, weighted precision 78.47%, weighted recall 64.77%, weighted F1 63.84%. The training history separately logged 83.28% validation accuracy and 0.6279 validation loss during the epoch. Re-evaluation of the saved checkpoint did not reproduce that accuracy. This discrepancy is unresolved, so use the reloaded-checkpoint evaluation as the reported result and treat it as provisional. The run was one epoch, not a converged model. See `outputs/metrics.json`, `outputs/classification_report.txt`, `outputs/confusion_matrix.png`, and `outputs/training_history.csv`.

![Confusion matrix](../outputs/confusion_matrix.png)

## System metrics
Prediction latency was not measured. Streamlit started successfully and rendered the app, but a browser-based upload attempt failed with a network error, so end-to-end upload responsiveness is not verified.

## Grad-CAM
Grad-CAM computes gradients of the predicted class score with respect to convolutional feature maps. It averages gradients into channel weights, combines the maps, and overlays a heatmap on the input. It offers a rough view of influential regions and does not validate the prediction.

## Application
The Streamlit app accepts JPG, PNG, or WebP, previews the image, loads the saved Keras model, shows the predicted class and confidence, plots top candidates, and displays Grad-CAM when available. The app loaded without script exceptions in Streamlit AppTest. Direct predictor testing returned a class, confidence, and 224×224 Grad-CAM overlay. A browser upload attempt in the local test browser ended with `AxiosError: Network Error`; an end-to-end browser upload was not verified. The general guidance avoids chemical prescriptions and advises expert confirmation.

A real dataset image was used for this Grad-CAM smoke check; it is an illustrative model output, not a diagnosis.

![Grad-CAM example](../outputs/gradcam_demo.png)

## Limitations
One epoch is not sufficient to establish robust performance. The evaluation is a validation split, not an independent test set, and the training-log versus reloaded-checkpoint metric discrepancy remains unresolved. The Kaggle archive contained 15 classes and 20,638 images, fewer than the brief’s stated 38 categories. The local browser upload attempt failed even though model inference and Grad-CAM worked directly. Field images may differ from PlantVillage. Confidence may be poorly calibrated, and Grad-CAM is not causal evidence. Treatment decisions require local expert advice.

## Future enhancements
Train and fine-tune with the complete dataset; add a separate test set and calibration; validate on field images across devices and regions; measure inference latency; host a model artifact and deploy to Streamlit Community Cloud; add localized agricultural extension resources.

## Conclusion
The project includes the complete code path, real training and evaluation artifacts, a trained EfficientNetB0 checkpoint, and a Streamlit interface. The one-epoch model is a working prototype, not a converged or field-validated diagnostic system. The all-class checkpoint evaluation is 64.77% accuracy, and the training/evaluation discrepancy should be resolved before making strong performance claims.

## References
- Hughes, D. P. and Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv:1511.08060.
- Kaggle. *PlantVillage Dataset*, emmarex/plantdisease. https://www.kaggle.com/datasets/emmarex/plantdisease
- Tan, M. and Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
