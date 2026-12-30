"""Dataset discovery and reproducible tf.data pipelines."""
from pathlib import Path
import numpy as np
import tensorflow as tf

IMAGE_SIZE = (224, 224)
AUTOTUNE = tf.data.AUTOTUNE

def make_datasets(data_dir: str, batch_size: int = 32, seed: int = 42):
    """Load class-subfolder data with a deterministic, within-class 80/20 split."""
    root = Path(data_dir)
    if not root.is_dir() or not any(p.is_dir() for p in root.iterdir()):
        raise FileNotFoundError(f"Expected class subfolders under {root}. See README.md for the dataset layout.")
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    rng = np.random.default_rng(seed)
    train_paths, train_labels, val_paths, val_labels = [], [], [], []
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for label, name in enumerate(classes):
        paths = np.array(sorted(str(p) for p in (root / name).rglob("*") if p.is_file() and p.suffix.lower() in extensions))
        if len(paths) < 2:
            raise ValueError(f"Class folder {name!r} needs at least two images.")
        rng.shuffle(paths)
        n_val = max(1, round(len(paths) * 0.2))
        val_paths.extend(paths[:n_val].tolist()); val_labels.extend([label] * n_val)
        train_paths.extend(paths[n_val:].tolist()); train_labels.extend([label] * (len(paths) - n_val))
    def decode(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        image = tf.image.resize(image, IMAGE_SIZE)
        return image, label
    train = tf.data.Dataset.from_tensor_slices((train_paths, train_labels)).shuffle(len(train_paths), seed=seed, reshuffle_each_iteration=True).map(decode, num_parallel_calls=AUTOTUNE).batch(batch_size)
    val = tf.data.Dataset.from_tensor_slices((val_paths, val_labels)).map(decode, num_parallel_calls=AUTOTUNE).batch(batch_size)
    augment = tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal_and_vertical"), tf.keras.layers.RandomRotation(0.08), tf.keras.layers.RandomZoom(0.12), tf.keras.layers.RandomContrast(0.1)], name="augmentation")
    train = train.map(lambda x,y:(augment(x,training=True),y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    val = val.prefetch(AUTOTUNE)
    return train, val, classes
