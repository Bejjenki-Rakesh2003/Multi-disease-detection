import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

DISEASE_COLS = {
    'diabetes': ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'],
    'heart_disease': ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'],
    'parkinsons': ['MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE']
}

def load_disease_pipeline(disease):
    try:
        model = joblib.load(f'Models/{disease}_model.pkl')
        scaler = joblib.load(f'Models/{disease}_scaler.pkl')
        try:
            poly = joblib.load(f'Models/{disease}_poly.pkl')
            selector = joblib.load(f'Models/{disease}_selector.pkl')
            return 'full', model, scaler, poly, selector
        except:
            return 'simple', model, scaler
    except:
        print(f"Failed to load {disease} pipeline")
        return None

def preprocess_features(form_data, disease):
    cols = DISEASE_COLS.get(disease, [])
    # Load original cols if FE added
    cols_path = f'Models/{disease}_cols.json'
    if os.path.exists(cols_path):
        with open(cols_path, 'r') as f:
            cols = json.load(f)
    
    features_dict = {}
    for col in cols:
        key = col.lower().replace(' ', '_').replace('(', '').replace(')', '').replace(':', '')
        features_dict[col] = float(form_data.get(key, 0))
    
    features = pd.DataFrame([list(features_dict.values())], columns=cols)
    return features

def predict_disease(form_data, disease):
    pipeline = load_disease_pipeline(disease)
    if not pipeline:
        return {'prediction': 0, 'probability': 0.5}
    
    features = preprocess_features(form_data, disease)
    
    pipe_type, model, scaler = pipeline[:3]
    
    if pipe_type == 'full':
        poly, selector = pipeline[3:]
    features_poly = poly.transform(features)
    features_selected = selector.transform(features_poly)
    features_scaled = scaler.transform(features_selected)
    else:
        features_scaled = scaler.transform(features)
    
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0][1]
    
    return {'prediction': int(prediction), 'probability': float(probability)}
