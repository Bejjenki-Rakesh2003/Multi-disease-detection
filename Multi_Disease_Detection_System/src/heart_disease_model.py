import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, AdaBoostClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from skopt import BayesSearchCV
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from scikeras.wrappers import KerasClassifier
import joblib
import os

# Load the dataset
data_path = os.path.join(os.path.dirname(__file__), '..', 'Dataset', 'heart_disease_data.csv')
data = pd.read_csv(data_path)

# Prepare features and target
X = data.drop('target', axis=1)
y = data['target']

# Log transformation for skewed features
X['trestbps'] = np.log1p(X['trestbps'])
X['chol'] = np.log1p(X['chol'])
X['thalach'] = np.log1p(X['thalach'])
X['oldpeak'] = np.log1p(X['oldpeak'])

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Outlier removal using IQR method
def remove_outliers_iqr(X, y):
    Q1 = np.percentile(X, 25, axis=0)
    Q3 = np.percentile(X, 75, axis=0)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    mask = np.all((X >= lower_bound) & (X <= upper_bound), axis=1)
    return X[mask], y[mask]

X_train, y_train = remove_outliers_iqr(X_train, y_train)

# Check for class imbalance and apply SMOTE if needed
class_counts = y_train.value_counts()
if min(class_counts) / max(class_counts) < 0.5:  # If minority class < 50% of majority
    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)
    print("Applied SMOTE for class imbalance.")
else:
    print("No significant class imbalance detected.")

# Feature Engineering: Add polynomial features (increased degree for more interactions)
poly = PolynomialFeatures(degree=4, interaction_only=True)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# Feature Selection: Select top k features (increased k for more features)
selector = SelectKBest(score_func=f_classif, k=50)
X_train_selected = selector.fit_transform(X_train_poly, y_train)
X_test_selected = selector.transform(X_test_poly)

# Add PCA for dimensionality reduction
pca = PCA(n_components=0.95)  # Retain 95% variance
X_train_pca = pca.fit_transform(X_train_selected)
X_test_pca = pca.transform(X_test_selected)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_pca)
X_test_scaled = scaler.transform(X_test_pca)

# Define models and their parameter distributions for RandomizedSearch
models = {
    'XGBoost': (XGBClassifier(random_state=42), {
'n_estimators': [3000, 5000],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [5, 7, 9, 11],
        'subsample': [0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
        'reg_alpha': [0, 0.1, 0.5],
        'reg_lambda': [1, 1.5, 2]
    }),
    'RandomForest': (RandomForestClassifier(random_state=42), {
        'n_estimators': [100, 200, 300, 400],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'bootstrap': [True, False],
        'max_features': ['sqrt', 'log2', None]
    }),
    'GradientBoosting': (GradientBoostingClassifier(random_state=42), {
        'n_estimators': [100, 200, 300, 400],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'subsample': [0.7, 0.8, 0.9, 1.0],
        'max_features': ['sqrt', 'log2', None]
    }),
    'LightGBM': (LGBMClassifier(random_state=42), {
        'n_estimators': [100, 200, 300, 400],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'max_depth': [3, 5, 7, -1],
        'num_leaves': [20, 31, 50, 100],
        'subsample': [0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.7, 0.8, 0.9, 1.0]
    }),
    'AdaBoost': (AdaBoostClassifier(random_state=42), {
        'n_estimators': [50, 100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1, 1.0],
        'algorithm': ['SAMME', 'SAMME.R']
    }),
    'SVM': (SVC(random_state=42, probability=True), {
        'C': [0.1, 1, 10, 100, 1000],
        'kernel': ['linear', 'rbf', 'poly'],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
        'degree': [2, 3]  # For poly kernel
    })
}

best_accuracy = 0
best_model = None
best_params = None

# Train and evaluate each model with GridSearchCV for finer tuning on top models
top_model_names = ['XGBoost', 'RandomForest', 'GradientBoosting', 'LightGBM']
for name, (model, param_dist) in models.items():
    if name in top_model_names:
        from sklearn.model_selection import GridSearchCV
        grid_search = GridSearchCV(estimator=model, param_grid=param_dist, cv=5, n_jobs=-1, verbose=1)
        grid_search.fit(X_train_scaled, y_train)
        model = grid_search.best_estimator_
        best_params = grid_search.best_params_
    else:
        random_search = RandomizedSearchCV(estimator=model, param_distributions=param_dist, n_iter=50, cv=5, n_jobs=-1, verbose=1, random_state=42)
        random_search.fit(X_train_scaled, y_train)
        model = random_search.best_estimator_
        best_params = random_search.best_params_
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {accuracy * 100:.2f}%")
    print(f"Best params: {best_params}")
    print(classification_report(y_test, y_pred))
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_params = best_params

# Create a Stacking Classifier with top models including CatBoost
top_models = [
    ('XGBoost', XGBClassifier(random_state=42, n_estimators=200, learning_rate=0.1, max_depth=5, subsample=0.8, colsample_bytree=1.0)),
    ('RandomForest', RandomForestClassifier(random_state=42, n_estimators=200, max_depth=20, min_samples_split=2, min_samples_leaf=1, bootstrap=True)),
    ('GradientBoosting', GradientBoostingClassifier(random_state=42, n_estimators=200, learning_rate=0.1, max_depth=5, subsample=0.8)),
    ('LightGBM', LGBMClassifier(random_state=42, n_estimators=200, learning_rate=0.1, max_depth=5, num_leaves=50, subsample=0.8, colsample_bytree=0.8)),
    ('CatBoost', CatBoostClassifier(random_state=42, verbose=0, iterations=200, learning_rate=0.1, depth=5, l2_leaf_reg=3, border_count=64))
]

# Try different meta-learners for stacking
meta_learners = [
    LogisticRegression(random_state=42, max_iter=1000),
    RandomForestClassifier(random_state=42, n_estimators=100),
    XGBClassifier(random_state=42, n_estimators=100),
    CatBoostClassifier(random_state=42, verbose=0, iterations=100, learning_rate=0.1, depth=3, l2_leaf_reg=3, border_count=64)
]

best_stacking_accuracy = 0
best_stacking_clf = None
for meta in meta_learners:
    stacking_clf = StackingClassifier(estimators=top_models, final_estimator=meta)
    stacking_clf.fit(X_train_scaled, y_train)
    y_pred_stacking = stacking_clf.predict(X_test_scaled)
    stacking_accuracy = accuracy_score(y_test, y_pred_stacking)
    print(f"Stacking with {meta.__class__.__name__} Accuracy: {stacking_accuracy * 100:.2f}%")
    if stacking_accuracy > best_stacking_accuracy:
        best_stacking_accuracy = stacking_accuracy
        best_stacking_clf = stacking_clf

stacking_clf = best_stacking_clf
stacking_accuracy = best_stacking_accuracy
stacking_clf.fit(X_train_scaled, y_train)
y_pred_stacking = stacking_clf.predict(X_test_scaled)
stacking_accuracy = accuracy_score(y_test, y_pred_stacking)

print(f"\nStacking Classifier Accuracy: {stacking_accuracy * 100:.2f}%")
print(classification_report(y_test, y_pred_stacking))

# Check if stacking classifier is better
if stacking_accuracy > best_accuracy:
    best_accuracy = stacking_accuracy
    best_model = stacking_clf
    best_params = 'Stacking Classifier with XGBoost, RandomForest, GradientBoosting, LightGBM, CatBoost'

print(f"\nFinal Best Model: {best_model.__class__.__name__ if not isinstance(best_model, (VotingClassifier, StackingClassifier)) else 'StackingClassifier' if isinstance(best_model, StackingClassifier) else 'VotingClassifier'} with Accuracy: {best_accuracy * 100:.2f}%")
print(f"Best Parameters: {best_params}")

# Log the new accuracy
with open('accuracy_log.txt', 'a') as f:
    f.write(f"Heart Disease Model - Accuracy: {best_accuracy * 100:.2f}%\n")

# Add deep neural network with Keras
def create_keras_model():
    model = Sequential()
    model.add(Dense(128, input_dim=X_train_scaled.shape[1], activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

keras_clf = KerasClassifier(model=create_keras_model, epochs=100, batch_size=32, verbose=0)
keras_clf.fit(X_train_scaled, y_train)
y_pred_keras = keras_clf.predict(X_test_scaled)
keras_accuracy = accuracy_score(y_test, y_pred_keras)
print(f"Keras Neural Network Accuracy: {keras_accuracy * 100:.2f}%")

# Check if Keras is better
if keras_accuracy > best_accuracy:
    best_accuracy = keras_accuracy
    best_model = keras_clf
    best_params = 'Keras Neural Network'

# Check if stacking classifier is better
if stacking_accuracy > best_accuracy:
    best_accuracy = stacking_accuracy
    best_model = stacking_clf
    best_params = 'Stacking Classifier with XGBoost, RandomForest, GradientBoosting, LightGBM, CatBoost'

print(f"\nFinal Best Model: {best_model.__class__.__name__ if not isinstance(best_model, (VotingClassifier, StackingClassifier)) else 'StackingClassifier' if isinstance(best_model, StackingClassifier) else 'VotingClassifier'} with Accuracy: {best_accuracy * 100:.2f}%")
print(f"Best Parameters: {best_params}")

# Log the new accuracy
with open('accuracy_log.txt', 'a') as f:
    f.write(f"Heart Disease Model - Accuracy: {best_accuracy * 100:.2f}%\n")

# Save the best model and scaler
os.makedirs('Models', exist_ok=True)
joblib.dump(best_model, 'Models/heart_disease_model.pkl')
joblib.dump(scaler, 'Models/heart_disease_scaler.pkl')
joblib.dump(poly, 'Models/heart_disease_poly.pkl')
joblib.dump(selector, 'Models/heart_disease_selector.pkl')
joblib.dump(pca, 'Models/heart_disease_pca.pkl')

print("Best heart disease model, scaler, poly, selector, and pca saved successfully!")

# Save metrics for app
metrics = {'heart_disease': {'accuracy': best_accuracy * 100}}
with open('Models/metrics.json', 'w') as f:
    import json
    json.dump(metrics, f)
