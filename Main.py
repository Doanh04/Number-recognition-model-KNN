from fastapi import FastAPI, UploadFile, File
import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog
from fastapi.middleware.cors import CORSMiddleware
import io

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("model_knn.pkl")

@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    content = await image.read()
    image = Image.open(io.BytesIO(content)).convert("L")

    image = image.resize((28, 28))

    img_arr = np.array(image)/255

    feature = hog(
        img_arr,
        orientations=9,
        pixels_per_cell=(7, 7),
        cells_per_block=(2, 2),
        block_norm='L2-Hys'
    )

    pred = model.predict([feature])
    proba = model.predict_proba([feature])

    confidence = np.max(proba)
    return {
        "prediction": int(pred[0]),
         "confidence": np.max(proba)
    }