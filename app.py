import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model

# Load CNN model
model = load_model("model/churn_cnn.h5")

st.title("Patient Churn Prediction")
st.write("Enter patient features below:")

# Example: 20 features
features = []
for i in range(1, 21):val = st.number_input(f"Feature {i}", value=0.0)features.append(val)

if st.button("Predict"):x = np.array(features).reshape(1, 20, 1)  # CNN expects 3D input
    pred = model.predict(x)[0][0]
    if pred > 0.5:
        st.warning(f"Patient likely to churn ({pred:.2f})")
    else:
        st.success(f"Patient likely to stay ({pred:.2f})")