"""Evaluate saved model on held-out validation split and save genuine metrics/plots."""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import make_datasets

def main():
    data="data/PlantVillage"; model_path=Path("models/best_model.keras"); labels_path=Path("models/class_names.json")
    if not model_path.exists(): raise FileNotFoundError("Train the model first; best_model.keras is missing.")
    _, ds, classes=make_datasets(data,32,42); model=tf.keras.models.load_model(model_path)
    y=np.concatenate([y.numpy() for _,y in ds]); probs=model.predict(ds,verbose=0); pred=probs.argmax(axis=1)
    pr,re,f1,_=precision_recall_fscore_support(y,pred,average="weighted",zero_division=0)
    labels=np.arange(len(classes))
    report=classification_report(y,pred,labels=labels,target_names=classes,zero_division=0)
    out=Path("outputs"); out.mkdir(exist_ok=True)
    np.savez_compressed(out/"validation_predictions.npz", y_true=y, y_pred=pred)
    metrics={"accuracy":float(accuracy_score(y,pred)),"precision_weighted":float(pr),"recall_weighted":float(re),"f1_weighted":float(f1),"samples":int(len(y)),"classes":len(classes),"split":"deterministic 20% validation subset"}
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8"); (out/"classification_report.txt").write_text(report,encoding="utf-8")
    ConfusionMatrixDisplay(confusion_matrix(y,pred,labels=labels),display_labels=classes).plot(include_values=False,xticks_rotation="vertical",cmap="Greens",colorbar=False); plt.tight_layout(); plt.savefig(out/"confusion_matrix.png",dpi=180); plt.close()
    print(json.dumps(metrics,indent=2)); print(report)
if __name__ == "__main__": main()
