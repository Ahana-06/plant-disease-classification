# plant-disease-classification

Classifies tomato leaf images as healthy, early blight or late blight.

**Roboflow project:** https://app.roboflow.com/plant-disease-classification-jlnyd/plant-disease-classification-sgryw

## Dataset
- Source: PlantVillage (Kaggle)
- 456 original images: 156 healthy, 150 early blight, 150 late blight
- Split: 323 train, 88 validation, 45 test
- Resized to 224x224. Augmentation expanded the training set to 969 images

## Model
- DINOv3 (Small), trained on Roboflow
- Validation accuracy: 100%

## Demo
The model is demonstrated through Roboflow and a Streamlit frontend (`app.py`).

**Live app:** https://plant-disease-classification-eqrjjmamrlpyp5xgssatdx.streamlit.app

### Run the frontend
1. `pip install streamlit inference-sdk pillow` (Python 3.11 or newer)
2. `streamlit run app.py`
3. Enter a Roboflow private API key and upload a tomato leaf image.

### Frontend
![Frontend](frontend.png)

### Healthy
![Healthy](healthy.png)

### Early blight
![Early blight](early_blight.png)

### Late blight
![Late blight](late_blight.png)

## Limitations
PlantVillage photos are taken under controlled conditions, so accuracy on real field photos is likely to be lower. The model only knows these three tomato classes.
