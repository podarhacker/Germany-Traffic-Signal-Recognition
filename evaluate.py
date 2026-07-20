"""Evaluate model.h5 on GTSRB test set. Saves confusion matrix + per-class report."""
import os
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

IMG = 32
DATA = "data"


def load_test():
    """GTSRB Test.csv has columns: ClassId, Path (relative to data/)."""
    df = pd.read_csv(os.path.join(DATA, "Test.csv"))
    X, y = [], []
    for _, row in df.iterrows():
        p = os.path.join(DATA, row["Path"])
        img = Image.open(p).convert("RGB").resize((IMG, IMG))
        X.append(np.array(img))
        y.append(int(row["ClassId"]))
    return np.array(X, dtype="float32") / 255.0, np.array(y)


def main():
    model = tf.keras.models.load_model("model.h5")
    Xte, yte = load_test()
    pred = model.predict(Xte).argmax(1)

    acc = (pred == yte).mean()
    print(f"test accuracy: {acc:.4f}")

    labels = pd.read_csv("labels.csv")["SignName"].tolist()
    report = classification_report(yte, pred, target_names=labels)
    print(report)

    os.makedirs("plots", exist_ok=True)
    with open(os.path.join("plots", "classification_report.txt"), "w") as f:
        f.write(f"test accuracy: {acc:.4f}\n\n{report}")

    cm = confusion_matrix(yte, pred)
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, cmap="Blues", cbar=True)
    plt.xlabel("predicted"); plt.ylabel("true"); plt.title(f"Confusion Matrix (acc={acc:.3f})")
    plt.savefig(os.path.join("plots", "confusion_matrix.png"), bbox_inches="tight")
    plt.close()
    print("saved plots/confusion_matrix.png + classification_report.txt")


if __name__ == "__main__":
    main()
