# Training and evaluation status

- Dataset: Kaggle `emmarex/plantdisease` archive downloaded and extracted locally. Primary tree: 20,638 images, 15 classes.
- Split: class-stratified deterministic 80/20, seed 42. Training: 16,511; validation: 4,127.
- Model: ImageNet-pretrained EfficientNetB0 with frozen backbone and new softmax head.
- Training: one full epoch, batch size 32. Training history: `outputs/training_history.csv`.
- Reloaded checkpoint metrics: accuracy 0.6477, weighted precision 0.7847, weighted recall 0.6477, weighted F1 0.6384.
- Keras in-run validation log: accuracy 0.8328, loss 0.6279. This does not match reloaded-checkpoint evaluation (accuracy 0.6477); the discrepancy remains unresolved. Use the reloaded evaluation as provisional and do not present the higher log as final.
- Direct model prediction and Grad-CAM were tested on a real dataset image. Streamlit rendered without script exceptions. Browser-based upload in the local test browser failed with `AxiosError: Network Error`, so UI upload is not confirmed.
- No independent test set, multi-epoch convergence, field validation, GitHub repository, or cloud deployment is included.
