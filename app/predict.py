from pathlib import Path
import joblib
from sklearn.datasets import load_iris

MODEL_PATH = Path(__file__).resolve().parent.parent / "model.joblib"
SPECIES = [str(name) for name in load_iris().target_names]
model = joblib.load(MODEL_PATH)

def predict(features):
    if len(features) != 4:
        raise ValueError("Expected just 4 features")
    prediction = model.predict([list(features)])
    return SPECIES[int(prediction[0])]