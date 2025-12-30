import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.applications.resnet50 import preprocess_input

model = tf.keras.models.load_model("pneumonia_model.h5")

def predict_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))

    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)

    prediction = model.predict(img)[0][0]

    print("Raw probability:", prediction)

    if prediction > 0.5:
        return "PNEUMONIA"
    else:
        return "NORMAL"

print("Prediction:", predict_image("normal.jpeg"))
