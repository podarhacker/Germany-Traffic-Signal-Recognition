"""Train CNN on GTSRB. Saves model.h5 + accuracy/loss plots."""
import os
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split

IMG = 32
NUM_CLASSES = 43
DATA = "data"
EPOCHS = 20
BATCH = 64


def load_train():
    """Load data/Train/<classid>/*.png into arrays."""
    X, y = [], []
    train_dir = os.path.join(DATA, "Train")
    for cid in range(NUM_CLASSES):
        cdir = os.path.join(train_dir, str(cid))
        if not os.path.isdir(cdir):
            continue
        for fn in os.listdir(cdir):
            try:
                img = Image.open(os.path.join(cdir, fn)).convert("RGB").resize((IMG, IMG))
                X.append(np.array(img))
                y.append(cid)
            except Exception:
                continue
    X = np.array(X, dtype="float32") / 255.0
    y = tf.keras.utils.to_categorical(y, NUM_CLASSES)
    return X, y


def build_model():
    m = models.Sequential([
        layers.Input((IMG, IMG, 3)),
        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])
    m.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return m


def plot(history):
    os.makedirs("plots", exist_ok=True)
    for metric, fname in [("accuracy", "accuracy.png"), ("loss", "loss.png")]:
        plt.figure()
        plt.plot(history.history[metric], label="train")
        plt.plot(history.history["val_" + metric], label="val")
        plt.xlabel("epoch"); plt.ylabel(metric); plt.legend(); plt.title(metric)
        plt.savefig(os.path.join("plots", fname), bbox_inches="tight")
        plt.close()


def main():
    print("loading data...")
    X, y = load_train()
    print("samples:", len(X))
    Xtr, Xval, ytr, yval = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y.argmax(1))

    # no horizontal/vertical flip: signs are orientation-specific
    aug = ImageDataGenerator(rotation_range=10, width_shift_range=0.1,
                             height_shift_range=0.1, zoom_range=0.15, shear_range=0.1)

    model = build_model()
    model.summary()
    history = model.fit(aug.flow(Xtr, ytr, batch_size=BATCH),
                        validation_data=(Xval, yval), epochs=EPOCHS)

    model.save("model.h5")
    plot(history)
    print("saved model.h5 + plots/")


if __name__ == "__main__":
    main()
