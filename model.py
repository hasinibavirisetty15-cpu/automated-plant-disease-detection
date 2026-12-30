"""EfficientNetB0 transfer learning model. Keras handles model preprocessing."""
import tensorflow as tf

def build_baseline_cnn(num_classes: int, image_size=(224, 224)):
    """Small from-scratch CNN baseline for comparisons or limited networks."""
    inputs = tf.keras.Input(shape=(*image_size, 3), name="leaf_rgb_0_255")
    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    return tf.keras.Model(inputs, tf.keras.layers.Dense(num_classes, activation="softmax")(x), name="plantvillage_baseline_cnn")

def build_model(num_classes: int, image_size=(224,224), fine_tune=False):
    backbone = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=(*image_size,3))
    backbone.trainable = fine_tune
    inputs = tf.keras.Input(shape=(*image_size,3), name="leaf_rgb_0_255")
    x = backbone(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)
    return tf.keras.Model(inputs, outputs, name="plantvillage_efficientnetb0")
