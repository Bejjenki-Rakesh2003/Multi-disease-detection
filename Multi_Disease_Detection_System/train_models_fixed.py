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

print("Training simplified models for app compatibility...")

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

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    smote = SMOTE()
    X_res, y_res = smote.fit_resample(X_scaled, y)

    model = CatBoostClassifier(iterations=1000, verbose=0)
    model.fit(X_res, y_res)

    acc = accuracy_score(y_res, model.predict(X_res))
    print(f'{disease}: {acc*100:.2f}% train acc')

    os.makedirs('Models', exist_ok=True)
    joblib.dump(model, f'Models/{disease}_model.pkl')
    joblib.dump(scaler, f'Models/{disease}_scaler.pkl')
    print(f'Saved {disease} model')

train_model('diabetes', 'Dataset/diabetes.csv')
train_model('heart_disease', 'Dataset/heart_disease_data.csv')
train_model('parkinsons', 'Dataset/parkinsons.csv')

print("Simplified models saved - run app.py!")

