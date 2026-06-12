from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()
model = joblib.load("model.pkl")

class TextInput(BaseModel):
    text: str

@app.get("/")
def root():
    return {"status": "running"}

@app.post("/predict")
def predict(data: TextInput):
    prediction = model.predict([data.text])[0]
    return {
        "text": data.text,
        "sentiment": "positive" if prediction == 1 else "negative"
    }