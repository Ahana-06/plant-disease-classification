import streamlit as st
from PIL import Image
from inference_sdk import InferenceHTTPClient

MODEL_ID = "plant-disease-classification-jlnyd/plant-disease-classification-sgryw-1-vit_small_patch16_dinov3.lvd1689m-t1"

st.title("Tomato Leaf Disease Classifier")

try:
    api_key = st.secrets["ROBOFLOW_API_KEY"]
except Exception:
    api_key = st.text_input("Roboflow API key", type="password")

file = st.file_uploader("Upload a tomato leaf image", type=["jpg", "jpeg", "png"])

if file and api_key:
    image = Image.open(file).convert("RGB")
    st.image(image, width=300)
    client = InferenceHTTPClient(api_url="https://serverless.roboflow.com", api_key=api_key)
    result = client.infer(image, model_id=MODEL_ID)
    best = max(result["predictions"], key=lambda p: p["confidence"])
    st.subheader(f"Prediction: {best['class']}")
    st.write(f"Confidence: {best['confidence']:.1%}")
