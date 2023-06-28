import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from glob import glob
from pathlib import Path
import logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("settlement_detector")

def mean_iou(y_true, y_pred):
    y_true = Flatten() (y_true)
    y_pred = Flatten() (y_pred)
    intersection = tf.reduce_sum(tf.multiply(y_true, y_pred))
    return (1.0 + intersection) / (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection + 1.0)

model = load_model("U-Net_WSF_2019", custom_objects={"mean_iou":mean_iou})
resources = glob("/app/resources/*/*_patches.npy")
for resource in resources:
    file = resource.split("_patches")
    if not Path(f"{file[0]}_mask.npy").exists():
        X = np.load(resource)
        log.info(f"file: {resource} loaded")
        X = X/10000
        predictions = model.predict(X)
        predictions = np.argmax(predictions,axis=3)
        predictions = predictions[...,np.newaxis]
        np.save(f"{resource[:-11]}mask.npy",predictions)
        log.info(f"file: {resource[:-11]}mask.npy saved")
