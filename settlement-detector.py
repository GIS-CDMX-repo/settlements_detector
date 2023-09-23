import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from glob import glob
from pathlib import Path
import os
from datetime import datetime, timedelta
import logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("settlement_detector")

threshold_date = datetime.fromisoformat("2022-02-01")

def dates(file):
    file_date = file.split("/")[3].split("_")[2].split("T")[0]
    file_date = datetime.strptime(file_date,"%Y%m%d")
    end_date = datetime.strptime(os.environ.get("END_DATE"),"%Y-%m-%d")
    if end_date - timedelta(days=30) <= file_date <= end_date:
        return True
    return False

def mean_iou(y_true, y_pred):
    y_true = Flatten() (y_true)
    y_pred = Flatten() (y_pred)
    intersection = tf.reduce_sum(tf.multiply(y_true, y_pred))
    return (1.0 + intersection) / (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection + 1.0)

model = load_model("U-Net_WSF_2019", custom_objects={"mean_iou":mean_iou})
resources = glob("/app/resources/*/*_patches.npy")
resources = list(filter(dates,resources))
log.info(f"Files founded: {resources}")
for resource in resources:
    file = resource.split("_patches")
    X = np.load(resource)
    log.info(f"File: {resource} loaded")
    metadata_split = file[0].split("_")
    date = metadata_split[2].split("T")[0]
    file_date = datetime.fromisoformat(f"{date[:4]}-{date[4:6]}-{date[6:]}")
    if file_date >= threshold_date:
        X = X-1000
        X = np.where(X>0,X,0)
        log.info("Image processing baseline 04.00")
    X = X/10000
    predictions = model.predict(X)
    #predictions = np.argmax(predictions,axis=3)
    #predictions = predictions[...,np.newaxis]
    np.save(f"{resource[:-11]}mask.npy",predictions)
    log.info(f"File: {resource[:-11]}mask.npy saved")
    Path(resource).unlink()
    log.info(f"File: {resource} removed")
