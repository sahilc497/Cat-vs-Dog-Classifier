import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("dogs_vs_cats_model.keras")

model = load_model()

st.title("Dogs vs Cats Classifier")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess image
    image = image.resize((256, 256))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)

    # Prediction
    prediction = model.predict(image)[0][0]

    if prediction > 0.5:
        st.success(f"Prediction: 🐶 Dog ({prediction:.2f})")
    else:
        st.success(f"Prediction: 🐱 Cat ({1-prediction:.2f})")
