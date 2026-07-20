# Traffic Signal Recognition (GTSRB)

CNN trained on GTSRB (43 classes, 97.1% test accuracy). Inference runs **fully in the browser** via TensorFlow.js — the Render server only serves static files, so RAM stays near zero (well under 500MB).

## Layout
```
web/
  index.html      browser app (tfjs, upload image -> prediction)
  labels.json     43 sign names
  model/          tfjs model.json + weight .bin files  <-- produced by convert step
server.py         static file server, binds Render $PORT
render.yaml       Render deploy config
train.ipynb       Colab: download GTSRB + train -> model.h5
convert_colab.py  Colab: model.h5 -> web/model (tfjs)
```

## 1. Train (Colab)
Run `train.ipynb` top to bottom. Produces `model.h5` (97% acc).

## 2. Convert to tfjs (Colab, one cell)
Paste `convert_colab.py` contents into a Colab cell after training. Downloads `web_model.zip`.
Unzip it into `web/model/` so you have `web/model/model.json` + `web/model/*.bin`.

## 3. Deploy on Render
1. Push this folder to a GitHub repo.
2. Render → New → Web Service → connect the repo.
3. Render reads `render.yaml`: runtime python, start `python server.py`, free plan.
4. Open the URL → upload a sign image → prediction + top-5, all client-side.

## Run locally
```bash
python server.py        # serves web/ on :8000
# open http://localhost:8000
```

Model input: 32x32 RGB, normalized /255, 43-class softmax.
