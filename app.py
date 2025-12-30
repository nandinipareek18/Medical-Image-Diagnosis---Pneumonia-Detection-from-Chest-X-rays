import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input


st.set_page_config(page_title="Pneumonia Detection", layout="centered")

st.title("🩺 Pneumonia Detection from Chest X-Ray")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("pneumonia_model.h5")

model = load_model()

# ---------------- IMAGE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "Upload Chest X-ray Image",
    type=["jpg", "jpeg", "png"]
)

# ---------------- PREPROCESSING ----------------
def preprocess_image(img):
    img = cv2.resize(img, (224, 224))
    
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    return img

# ---------------- UI LOGIC ----------------
if uploaded_file is not None:
    # Read image ONCE
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Chest X-ray", use_column_width=True)

    # PIL → OpenCV (BGR)
    img_cv = np.array(image)
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)

    if st.button("🔍 Predict"):
        with st.spinner("Analyzing X-ray..."):
            img = preprocess_image(img_cv)
            prediction = model.predict(img)[0][0]

            # Show confidence
            st.write(f"### Confidence Score: `{prediction:.3f}`")

            # ---- MEDICAL SAFE THRESHOLDS ----
            if prediction >= 0.85:
                st.error("🟥 **PNEUMONIA DETECTED**")
            elif prediction <= 0.65:
                st.success("🟩 **NORMAL**")
            else:
                st.warning("🟨 **UNCERTAIN – Requires Doctor Review**")

            st.info(
                "⚠️ This system is a clinical decision support tool and "
                "should not be used as a standalone medical diagnosis."
            )
