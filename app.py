import streamlit as st
from PIL import Image
from inference_sdk import InferenceHTTPClient

MODEL_ID = "plant-disease-classification-jlnyd/plant-disease-classification-sgryw-1-vit_small_patch16_dinov3.lvd1689m-t1"

INFO = {
    "Tomato_healthy": ("Healthy", "#1b7f3b", "#e6f4ea",
                       "No sign of early or late blight. Keep monitoring the plant."),
    "Tomato_Early_blight": ("Early blight", "#a15c00", "#fff3df",
                            "Consider removing affected leaves and asking a local agriculture expert about treatment."),
    "Tomato_Late_blight": ("Late blight", "#b3261e", "#fdeaea",
                           "Late blight can spread quickly. Isolate the plant and get expert advice soon."),
}

st.set_page_config(page_title="Tomato Leaf Doctor", page_icon="🍅", layout="centered")

st.markdown("""
<style>
.hero {background: linear-gradient(135deg, #14532d, #2e7d4f); color: white;
       padding: 2rem; border-radius: 18px; text-align: center; margin-bottom: 1.5rem;}
.hero h1 {color: white; margin: 0; padding: 0; font-size: 2.2rem;}
.hero p {margin: .5rem 0 0; opacity: .9;}
.result {padding: 1.4rem; border-radius: 16px; border: 2px solid;}
.result .name {font-size: 1.8rem; font-weight: 700; margin-bottom: .6rem;}
.bar {background: rgba(0,0,0,.08); border-radius: 99px; height: 10px; overflow: hidden;}
.bar div {height: 100%;}
.result p {color: #25332a; margin: .9rem 0 0;}
</style>
<div class="hero">
  <h1>🍅 Tomato Leaf Doctor</h1>
  <p>Upload a leaf photo to check for early or late blight</p>
</div>
""", unsafe_allow_html=True)

try:
    api_key = st.secrets["ROBOFLOW_API_KEY"]
except Exception:
    st.error("The app is not configured: add ROBOFLOW_API_KEY to Streamlit Secrets.")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = {}

source = st.radio("How do you want to add a leaf?", ["📁 Upload a photo", "📷 Use camera"], horizontal=True)
if source == "📁 Upload a photo":
    file = st.file_uploader("Upload a tomato leaf image", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Hold one leaf in front of a plain background")

if file:
    image = Image.open(file).convert("RGB")
    try:
        with st.spinner("Analysing the leaf..."):
            client = InferenceHTTPClient(api_url="https://serverless.roboflow.com", api_key=api_key)
            result = client.infer(image, model_id=MODEL_ID)
        best = max(result["predictions"], key=lambda p: p["confidence"])
    except Exception:
        st.error("Could not get a prediction. Check the API key and your Roboflow credits, then try again.")
        st.stop()

    name, colour, background, advice = INFO.get(
        best["class"], (best["class"], "#333333", "#eeeeee", ""))
    percent = best["confidence"] * 100

    left, right = st.columns(2, gap="medium")
    left.image(image, width="stretch")
    right.markdown(f"""
<div class="result" style="border-color:{colour}; background:{background};">
  <div class="name" style="color:{colour};">{name}</div>
  <div style="color:#25332a;">Confidence: <b>{percent:.1f}%</b></div>
  <div class="bar"><div style="width:{percent}%; background:{colour};"></div></div>
  <p>{advice}</p>
</div>
""", unsafe_allow_html=True)
    if file.file_id not in st.session_state.history:
        st.session_state.history[file.file_id] = (image.copy(), name, percent)
        if best["class"] == "Tomato_healthy":
            st.balloons()
    if percent < 70:
        st.warning("The model is not very sure. Try a clearer photo of a single leaf.")
else:
    st.info("Tip: use a clear photo of one tomato leaf on a plain background.")

if st.session_state.history:
    scans = list(st.session_state.history.values())
    healthy = sum(1 for scan in scans if scan[1] == "Healthy")
    st.subheader("🌿 Your scans")
    a, b, c = st.columns(3)
    a.metric("Leaves checked", len(scans))
    b.metric("Healthy", healthy)
    c.metric("With blight", len(scans) - healthy)
    for col, (img, label, score) in zip(st.columns(4), reversed(scans[-4:])):
        col.image(img, width="stretch")
        col.caption(f"{label} · {score:.0f}%")

st.subheader("📖 Know the diseases")
with st.expander("Early blight"):
    st.write("Caused by a fungus (Alternaria). Look for brown spots with rings like a target, "
             "usually on older, lower leaves first, often with yellowing around them.")
with st.expander("Late blight"):
    st.write("Caused by a water mould (Phytophthora infestans). Look for large, dark, water-soaked "
             "patches. It spreads fast in cool, wet weather.")

st.divider()
st.caption("A student project trained on PlantVillage images using Roboflow. "
           "It only knows healthy, early blight and late blight, and is not a professional diagnosis.")
