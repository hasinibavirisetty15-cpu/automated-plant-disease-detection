"""Train EfficientNetB0 head with reproducible split and save best validation model."""
import argparse, json, random
from pathlib import Path
import numpy as np
import tensorflow as tf
from src.data import make_datasets
from src.model import build_model, build_baseline_cnn

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",default="data/PlantVillage"); p.add_argument("--epochs",type=int,default=12); p.add_argument("--batch-size",type=int,default=32); p.add_argument("--seed",type=int,default=42); p.add_argument("--architecture",choices=["efficientnetb0","baseline-cnn"],default="efficientnetb0"); args=p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); tf.random.set_seed(args.seed)
    train,val,classes=make_datasets(args.data,args.batch_size,args.seed)
    out=Path("models"); out.mkdir(exist_ok=True)
    (out/"class_names.json").write_text(json.dumps(classes,indent=2),encoding="utf-8")
    model=(build_model(len(classes)) if args.architecture=="efficientnetb0" else build_baseline_cnn(len(classes))); model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    callbacks=[tf.keras.callbacks.ModelCheckpoint(out/"best_model.keras",monitor="val_accuracy",save_best_only=True),tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=3,restore_best_weights=True),tf.keras.callbacks.CSVLogger("outputs/training_history.csv")]
    Path("outputs").mkdir(exist_ok=True)
    model.fit(train,validation_data=val,epochs=args.epochs,callbacks=callbacks)
    # EarlyStopping restores the best epoch's in-memory weights. Save those
    # weights directly so the deployment checkpoint matches training history.
    model.save(out/"best_model.keras")
    print(f"Best checkpoint saved to {out/'best_model.keras'}; run python -m scripts.evaluate")
if __name__ == "__main__": main()
