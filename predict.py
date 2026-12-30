"""Load trained Keras model and return predictions plus optional Grad-CAM."""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image

class Predictor:
    def __init__(self, model_path, labels_path):
        self.model = tf.keras.models.load_model(model_path)
        self.labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    def _batch(self, image):
        image = image.convert("RGB").resize((224,224))
        return np.expand_dims(np.asarray(image, dtype=np.float32), 0)
    def predict(self, image, top_k=3):
        probs = self.model.predict(self._batch(image), verbose=0)[0]
        order = np.argsort(probs)[::-1][:top_k]
        index = int(order[0]); label = self.labels[index]
        return {"class_index": index, "class_name": label, "display_name": label.replace("___", " — ").replace("_", " "), "confidence": float(probs[index]), "is_healthy": "healthy" in label.lower(), "top_predictions": {self.labels[int(i)].replace("___", " — ").replace("_", " "): float(probs[i]) for i in order}}
    def gradcam(self, image):
        """Compute a Grad-CAM overlay when the trained model has a 4D feature layer."""
        candidates = [l for l in self.model.layers if isinstance(l, tf.keras.Model)]
        if not candidates:
            return None
        backbone = candidates[0]
        conv_layers = [l for l in backbone.layers if isinstance(l, tf.keras.layers.Conv2D)]
        if not conv_layers:
            return None
        # Build the feature extractor in the backbone's own graph, then pass
        # its pooled representation through the trained classification head.
        feature_extractor = tf.keras.Model(backbone.inputs, [conv_layers[-1].output, backbone.output])
        pool, dropout, classifier = self.model.layers[-3:]
        batch = self._batch(image)
        with tf.GradientTape() as tape:
            fmap, encoded = feature_extractor(batch, training=False)
            pooled = pool(encoded)
            hidden = dropout(pooled, training=False)
            preds = classifier(hidden)
            idx = tf.argmax(preds[0])
            score = preds[:, idx]
        grads = tape.gradient(score, fmap)
        weights = tf.reduce_mean(grads, axis=(0,1,2))
        heat = tf.maximum(tf.reduce_sum(fmap[0] * weights, axis=-1), 0)
        heat /= tf.maximum(tf.reduce_max(heat), 1e-8)
        heat = tf.image.resize(heat[...,None], (224,224))[...,0].numpy()
        base = np.asarray(image.convert("RGB").resize((224,224)), dtype=np.float32)
        color = np.zeros_like(base); color[...,0] = heat*255; color[...,1] = heat*80
        return np.uint8(np.clip(base*0.58 + color*0.42, 0, 255))
