import json

import joblib
import pandas as pd

DISEASE_COLS = {
    'diabetes': ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'],
    'heart_disease': ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'],
    'parkinsons': ['MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE']
}

DISEASE_ALIASES = {
    'diabetes': {
        'Pregnancies': ['Pregnancies', 'pregnancies'],
        'Glucose': ['Glucose', 'glucose'],
        'BloodPressure': ['BloodPressure', 'blood_pressure'],
        'SkinThickness': ['SkinThickness', 'skin_thickness'],
        'Insulin': ['Insulin', 'insulin'],
        'BMI': ['BMI', 'bmi'],
        'DiabetesPedigreeFunction': ['DiabetesPedigreeFunction', 'diabetes_pedigreefunction', 'diabetes_pedigree'],
        'Age': ['Age', 'age'],
    },
    'heart_disease': {
        'age': ['age'],
        'sex': ['sex'],
        'cp': ['cp'],
        'trestbps': ['trestbps'],
        'chol': ['chol'],
        'fbs': ['fbs'],
        'restecg': ['restecg'],
        'thalach': ['thalach'],
        'exang': ['exang'],
        'oldpeak': ['oldpeak'],
        'slope': ['slope'],
        'ca': ['ca'],
        'thal': ['thal'],
    },
    'parkinsons': {
        'MDVP:Fo(Hz)': ['fo', 'mdvp_fo', 'MDVP:Fo(Hz)'],
        'MDVP:Fhi(Hz)': ['fhi', 'mdvp_fhi', 'MDVP:Fhi(Hz)'],
        'MDVP:Flo(Hz)': ['flo', 'mdvp_flo', 'MDVP:Flo(Hz)'],
        'MDVP:Jitter(%)': ['Jitter_percent', 'jitter_percent', 'mdvp_jitter_percent', 'MDVP:Jitter(%)'],
        'MDVP:Jitter(Abs)': ['Jitter_Abs', 'jitter_abs', 'mdvp_jitter_abs', 'MDVP:Jitter(Abs)'],
        'MDVP:RAP': ['RAP', 'rap', 'mdvp_rap', 'MDVP:RAP'],
        'MDVP:PPQ': ['PPQ', 'ppq', 'mdvp_ppq', 'MDVP:PPQ'],
        'Jitter:DDP': ['DDP', 'ddp', 'jitter_ddp', 'Jitter:DDP'],
        'MDVP:Shimmer': ['Shimmer', 'shimmer', 'mdvp_shimmer', 'MDVP:Shimmer'],
        'MDVP:Shimmer(dB)': ['Shimmer_dB', 'shimmer_db', 'mdvp_shimmer_db', 'MDVP:Shimmer(dB)'],
        'Shimmer:APQ3': ['APQ3', 'apq3', 'shimmer_apq3', 'Shimmer:APQ3'],
        'Shimmer:APQ5': ['APQ5', 'apq5', 'shimmer_apq5', 'Shimmer:APQ5'],
        'MDVP:APQ': ['APQ', 'apq', 'mdvp_apq', 'MDVP:APQ'],
        'Shimmer:DDA': ['DDA', 'dda', 'shimmer_dda', 'Shimmer:DDA'],
        'NHR': ['NHR', 'nhr'],
        'HNR': ['HNR', 'hnr'],
        'RPDE': ['RPDE', 'rpde'],
        'DFA': ['DFA', 'dfa'],
        'spread1': ['spread1'],
        'spread2': ['spread2'],
        'D2': ['D2', 'd2'],
        'PPE': ['PPE', 'ppe'],
    },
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


def _normalize_key(value):
    return ''.join(ch for ch in str(value).lower() if ch.isalnum())


def _get_form_value(form_data, aliases, default=0):
    normalized_form = {_normalize_key(k): v for k, v in form_data.items()}
    for alias in aliases:
        if alias in form_data:
            return form_data[alias]
        norm = _normalize_key(alias)
        if norm in normalized_form:
            return normalized_form[norm]
    return default


def _build_features(form_data, disease):
    raw_cols = DISEASE_COLS[disease]
    aliases = DISEASE_ALIASES[disease]
    values = {col: float(_get_form_value(form_data, aliases[col], 0)) for col in raw_cols}
    return pd.DataFrame([values], columns=raw_cols)

def preprocess_features(form_data, disease):
    features = _build_features(form_data, disease)
    return features

def predict_disease(form_data, disease):
    pipeline = load_disease_pipeline(disease)
    if not pipeline:
        return {'prediction': 0, 'probability': 0.5}

    _, model, scaler = pipeline[:3]
    features = preprocess_features(form_data, disease)
    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0][1]
    
    return {'prediction': int(prediction), 'probability': float(probability)}
