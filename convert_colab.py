# Run this ONE cell in Colab AFTER training (model.h5 present), then download web_model.zip
!pip -q install tensorflowjs
import tensorflowjs as tfjs, tensorflow as tf, shutil
m = tf.keras.models.load_model("model.h5")
tfjs.converters.save_keras_model(m, "web_model")   # -> web_model/model.json + *.bin
shutil.make_archive("web_model", "zip", "web_model")
from google.colab import files; files.download("web_model.zip")
