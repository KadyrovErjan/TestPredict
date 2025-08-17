from fastapi import FastAPI
import uvicorn
import joblib
from pydantic import BaseModel

avocado_app = FastAPI()

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

class AvocadoSchema(BaseModel):
    firmness: float
    hue: float
    saturation: float
    brightness: float
    sound_db: float
    weight_g: float
    size_cm3: float
    color_category: str

@avocado_app.post('/predict/')
async def predict(avocado: AvocadoSchema):
    print(avocado)
    avocado_dict = avocado.dict()
    print(avocado_dict)

    new_color = avocado_dict.pop('color_category')

    color1_or_0 = [
        1 if new_color == 'dark green' else 0,
        1 if new_color == 'green' else 0,
        1 if new_color == 'purple' else 0,
    ]


    features = list(avocado_dict.values()) + color1_or_0
    print(features)

    scaled = scaler.transform([features])
    print(model.predict(scaled))
    print(model.predict(scaled)[0])
    pred = model.predict(scaled)[0]
    print(model.predict_proba(scaled))
    print(model.predict_proba(scaled)[0][1])

    prob = model.predict_proba(scaled)[0][1]

    return {"approved": pred, "probability": round(prob, 2)}


if __name__ == '__main__':
    uvicorn.run(avocado_app, host="127.0.0.1", port=8002)


