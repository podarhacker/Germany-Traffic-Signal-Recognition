"""Streamlit app: traffic sign prediction via image upload or live webcam."""
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf

IMG = 32


@st.cache_resource
def load():
    model = tf.keras.models.load_model("model.h5")
    labels = pd.read_csv("labels.csv")["SignName"].tolist()
    return model, labels


def predict(model, labels, pil_img):
    arr = np.array(pil_img.convert("RGB").resize((IMG, IMG)), dtype="float32") / 255.0
    probs = model.predict(arr[None, ...], verbose=0)[0]
    i = int(probs.argmax())
    return labels[i], float(probs[i])


model, labels = load()

st.title("Traffic Sign Recognition (GTSRB)")
mode = st.radio("Input", ["Upload image", "Webcam"])

if mode == "Upload image":
    f = st.file_uploader("Sign image", type=["png", "jpg", "jpeg", "ppm"])
    if f:
        img = Image.open(f)
        st.image(img, width=200)
        name, conf = predict(model, labels, img)
        st.success(f"**{name}** — {conf:.1%}")

else:
    # webcam frame capture (simple, no streaming deps)
    shot = st.camera_input("Point camera at a sign")
    if shot:
        img = Image.open(shot)
        name, conf = predict(model, labels, img)
        st.success(f"**{name}** — {conf:.1%}")
