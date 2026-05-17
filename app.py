import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page Configuration
st.set_page_config(
    page_title="Potato Leaf Disease Detection",
    page_icon="🥔",
    layout="centered"
)

st.title("🥔 Potato Leaf Disease Detection")
st.write("Upload a potato leaf image to predict the disease.")

# Class Names
CLASS_NAMES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___Healthy"
]

IMG_SIZE = (224, 224)

# Load Model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("potato_disease_model.h5")
    return model

model = load_model()

# Upload Image
uploaded_file = st.file_uploader(
    "Upload Potato Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Display Image
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    # Preprocess Image
    img = image.resize(IMG_SIZE)

    img_array = np.array(img) / 255.0

    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)

    predicted_class = CLASS_NAMES[np.argmax(prediction)]

    confidence = np.max(prediction) * 100

    # Output
    st.subheader("Prediction Result")

    st.success(f"Prediction: {predicted_class}")

    st.info(f"Confidence: {confidence:.2f}%")

    # Probability Scores
    st.subheader("Prediction Probabilities")

    for i, class_name in enumerate(CLASS_NAMES):
        st.write(
            f"{class_name}: {prediction[0][i] * 100:.2f}%"
        )

# Buttons
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    if st.button("Upload Another Image"):
        st.rerun()

with col2:
    if st.button("Exit"):
        st.warning("You can close the browser tab.")