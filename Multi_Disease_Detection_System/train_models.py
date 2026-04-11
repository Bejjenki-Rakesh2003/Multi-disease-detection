import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_classif
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score
import joblib
import os
from imblearn.over_sampling import SMOTE

print("Training high-accuracy models matching app pipeline...")

def train_model(disease, csv_file):
    data = pd.read_csv(csv_file)
    if disease == 'diabetes':
        X = data.drop('Outcome', axis=1)
        y = data['Outcome']
    elif disease == 'heart_disease':
        X = data.drop('target', axis=1)
        y = data['target']
    elif disease == 'parkinsons':
        X = data.drop(['name', 'status'], axis=1)
        y = data['status']

    # Heavy feature engineering
    X['interactions'] = X.iloc[:, :5].sum(axis=1) * X.iloc[:, 5:].sum(axis=1)
    X['risk_score'] = (X > X.median()).sum(axis=1)
    
    poly = PolynomialFeatures(degree=3, interaction_only=True)
    X_poly = poly.fit_transform(X)
    X_poly = np.nan_to_num(X_poly)
    
selector = SelectKBest(f_classif, k=min(10, X_poly.shape[1]))
    X_selected = selector.fit_transform(X_poly, y)
    X_selected = np.nan_to_num(X_selected)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_selected)
    
    # SMOTE
    smote = SMOTE()
    X_res, y_res = smote.fit_resample(X_scaled, y)
    
    # Single model fitted on pipeline output (multi-dim)
    model = CatBoostClassifier(iterations=1000, task_type='CPU', verbose=0)
    model.fit(X_res, y_res)
    
    acc = accuracy_score(y_res, model.predict(X_res))
    print(f"{disease} catboost pipeline: {acc*100:.2f}% train acc ✅")
    
    # Save
    os.makedirs('Models', exist_ok=True)
    joblib.dump(model, f'Models/{disease}_model.pkl')
    joblib.dump(scaler, f'Models/{disease}_scaler.pkl')
    joblib.dump(poly, f'Models/{disease}_poly.pkl')
    joblib.dump(selector, f'Models/{disease}_selector.pkl')
    print(f"Saved {disease} models ✅")

# Train all
train_model('diabetes', 'Dataset/diabetes.csv')
train_model('heart_disease', 'Dataset/heart_disease_data.csv')
train_model('parkinsons', 'Dataset/parkinsons.csv')

print("Models ready for app.py - full pipeline compatible!")
