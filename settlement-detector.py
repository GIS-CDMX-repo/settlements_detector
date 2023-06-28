import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from glob import glob
from pathlib import Path
from datetime import datetime
import logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("settlement_detector")

threshold_date = datetime.fromisoformat("2022-02-01")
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
        metadata_split = file[0].split("_")
        date = metadata_split[2].split("T")[0]
        file_date = datetime.fromisoformat(f"{date[:4]}-{date[4:6]}-{date[6:]}")
        if file_date >= threshold_date:
            X = X-1000
            X = np.where(X>0,X,0)
            log.info("Image processing baseline 04.00")
        X = X/10000
        predictions = model.predict(X)
        predictions = np.argmax(predictions,axis=3)
        predictions = predictions[...,np.newaxis]
        np.save(f"{resource[:-11]}mask.npy",predictions)
        log.info(f"file: {resource[:-11]}mask.npy saved")
