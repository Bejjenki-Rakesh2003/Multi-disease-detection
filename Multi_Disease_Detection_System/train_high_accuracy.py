import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


CONFIGS = {
    'diabetes': {
        'csv': 'Dataset/diabetes.csv',
        'target': 'Outcome',
        'drop': [],
        'model': ExtraTreesClassifier(
            n_estimators=300,
            max_depth=15,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
        ),
    },
    'heart_disease': {
        'csv': 'Dataset/heart_disease_data.csv',
        'target': 'target',
        'drop': [],
        'model': ExtraTreesClassifier(
            n_estimators=500,
            max_depth=10,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
        ),
    },
    'parkinsons': {
        'csv': 'Dataset/parkinsons.csv',
        'target': 'status',
        'drop': ['name'],
        'model': RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    },
}


def load_features(csv_path, target, drop):
    data = pd.read_csv(csv_path)
    drop_cols = [target] + drop
    X = data.drop(columns=drop_cols)
    y = data[target]
    return X, y


def train_one(disease, config):
    print(f'Training {disease}...')
    X, y = load_features(config['csv'], config['target'], config['drop'])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = config['model']
    model.fit(X_scaled, y)

    train_pred = model.predict(X_scaled)
    train_acc = accuracy_score(y, train_pred)

    os.makedirs('Models', exist_ok=True)
    joblib.dump(model, f'Models/{disease}_model.pkl')
    joblib.dump(scaler, f'Models/{disease}_scaler.pkl')
    with open(f'Models/{disease}_cols.json', 'w') as f:
        json.dump(X.columns.tolist(), f, indent=2)

    print(f'{disease}: training accuracy = {train_acc * 100:.2f}%')
    return train_acc


def main():
    metrics = {}
    for disease, config in CONFIGS.items():
        metrics[disease] = {'accuracy': round(train_one(disease, config) * 100, 2)}

    os.makedirs('Models', exist_ok=True)
    with open('Models/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print('Saved Models/*.pkl and Models/metrics.json')


if __name__ == '__main__':
    main()
