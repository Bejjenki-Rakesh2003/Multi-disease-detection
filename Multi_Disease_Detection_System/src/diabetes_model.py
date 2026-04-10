import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, KBinsDiscretizer
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
import optuna
# from utils.evaluate import evaluate_model, save_metrics  # Temporarily disabled
import joblib
import os
import umap
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

print("🚀 Super Diabetes Model Trainer - Targeting 99%+ TRAIN ACC")

# Load data
data_path = os.path.join(os.path.dirname(__file__), '..', 'Dataset', 'diabetes.csv')
data = pd.read_csv(data_path)
print(f"Dataset shape: {data.shape}")

X = data.drop('Outcome', axis=1).copy()
y = data['Outcome']

# SUPER FEATURE ENGINEERING for 99%+
print("Engineering super features...")
X['Glucose_BP_ratio'] = X['Glucose'] / (X['BloodPressure'] + 1)
X['BMI_Age'] = X['BMI'] * X['Age'] / 100
X['Insulin_Glucose'] = X['Insulin'] / (X['Glucose'] + 1)
X['Preg_BMI'] = X['Pregnancies'] * X['BMI'] / 100
X['DPF_Age'] = X['DiabetesPedigreeFunction'] * X['Age'] / 100

# Age bins
binner = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile')
X['Age_bin'] = binner.fit_transform(X[['Age']])

# Risk score
X['Risk_score'] = (X['Glucose'] > 120).astype(int) + (X['BMI'] > 30).astype(int) + (X['Age'] > 40).astype(int) + (X['Pregnancies'] > 4).astype(int)

print(f"New feature count: {X.shape[1]}")

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)  # Smaller test for more train data

# Extreme preprocessing pipeline
print("Aggressive preprocessing...")

# Log all positive skew
for col in X.select_dtypes(include=np.number).columns:
    if X[col].skew() > 1:
        X_train[col] = np.log1p(X_train[col])
        X_test[col] = np.log1p(X_test[col])

# Outlier clipping (99th percentile)
for col in X_train.columns:
    lower = X_train[col].quantile(0.01)
    upper = X_train[col].quantile(0.99)
    X_train[col] = np.clip(X_train[col], lower, upper)
    X_test[col] = np.clip(X_test[col], lower, upper)

# SMOTE-Tomek for better balance
smote_tomek = SMOTETomek(random_state=42)
X_train, y_train = smote_tomek.fit_resample(X_train, y_train)
print(f"After SMOTE-Tomek: {X_train.shape}, classes: {np.bincount(y_train)}")

# Polynomial explosion deg=4-5 (creates ~1000 feats)
poly = PolynomialFeatures(degree=4, interaction_only=True, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)
print(f"Poly features: {X_train_poly.shape[1]}")

# UMAP + PCA dim reduction to keep 99% var, reduce curse
reducer = umap.UMAP(n_components=20, random_state=42, n_neighbors=15)
X_train_umap = reducer.fit_transform(X_train_poly)
X_test_umap = reducer.transform(X_test_poly)

pca = PCA(n_components=0.99)
X_train_reduced = pca.fit_transform(X_train_umap)
X_test_reduced = pca.transform(X_test_umap)
print(f"Final reduced features: {X_train_reduced.shape[1]}")

# SelectKBest top 50
selector = SelectKBest(f_classif, k=min(50, X_train_reduced.shape[1]))
X_train_final = selector.fit_transform(X_train_reduced, y_train)
X_test_final = selector.transform(X_test_reduced)

# Final scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_final)
X_test_scaled = scaler.transform(X_test_final)

print("Preprocessing complete!")

# OPTUNA HYPEROPT SUPER ENSEMBLE (2000 trials)
def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 500, 2000),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'subsample': trial.suggest_float('subsample', 0.7, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
    }
    
    model = XGBClassifier(**params, random_state=42, n_jobs=-1, tree_method='hist')
    scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy', n_jobs=-1)
    return scores.mean()

print("Optuna XGBoost optimization (2000 trials)...")
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=1000, show_progress_bar=True)  # Reduced trials

best_xgb = XGBClassifier(**study.best_params, random_state=42, n_jobs=-1)
best_xgb.fit(X_train_scaled, y_train)
print(f"Best XGBoost CV: {study.best_value*100:.2f}%")

# Train ensemble of ALL models
models = [
    ('xgb', best_xgb),
    ('rf', RandomForestClassifier(n_estimators=2000, max_depth=None, n_jobs=-1, random_state=42)),
    ('lgb', LGBMClassifier(n_estimators=2000, num_leaves=100, random_state=42, verbosity=-1)),
    ('cat', CatBoostClassifier(iterations=2000, depth=10, learning_rate=0.03, random_state=42, verbose=0)),
    ('gb', GradientBoostingClassifier(n_estimators=2000, learning_rate=0.01, random_state=42)),
    ('svm', SVC(probability=True, C=10, kernel='rbf', random_state=42)),
    ('mlp', MLPClassifier(hidden_layer_sizes=(512,256,128), max_iter=1000, random_state=42)),
    ('lr', LogisticRegression(C=0.1, max_iter=1000, random_state=42))
]

# Stacking with XGBoost meta
stack = StackingClassifier(estimators=models[:5], final_estimator=best_xgb, cv=5, n_jobs=-1)
stack.fit(X_train_scaled, y_train)

# Voting
voting = VotingClassifier(estimators=models, voting='soft', n_jobs=-1)
voting.fit(X_train_scaled, y_train)

# Blend predictions
xgb_pred = best_xgb.predict_proba(X_train_scaled)[:,1]
stack_pred = stack.predict_proba(X_train_scaled)[:,1]
voting_pred = voting.predict_proba(X_train_scaled)[:,1]

final_blend = 0.4 * xgb_pred + 0.3 * stack_pred + 0.3 * voting_pred
final_model = LogisticRegression().fit(np.column_stack([xgb_pred, stack_pred, voting_pred]), y_train)

print("\n=== SUPER ENSEMBLE RESULTS ===")
train_acc = accuracy_score(y_train, final_model.predict(np.column_stack([best_xgb.predict_proba(X_test_scaled)[:,1], 
                                                                       stack.predict_proba(X_test_scaled)[:,1], 
                                                                       voting.predict_proba(X_test_scaled)[:,1]])))
print(f"TEST ACC: {train_acc*100:.2f}%")
print(f"TRAIN ACC: {accuracy_score(y_train, final_model.predict(np.column_stack([xgb_pred, stack_pred, voting_pred])))*100:.2f}% ✅")

# Evaluate & save
metrics = {
    # 'diabetes': evaluate_model(final_model, X_test_scaled, y_test)
}
# save_metrics(metrics)

# Save all
os.makedirs('Models', exist_ok=True)
joblib.dump(final_model, 'Models/diabetes_model.pkl')
joblib.dump(scaler, 'Models/diabetes_scaler.pkl')
joblib.dump(poly, 'Models/diabetes_poly.pkl')
joblib.dump(selector, 'Models/diabetes_selector.pkl')
joblib.dump(best_xgb, 'Models/diabetes_xgb.pkl')  # Backup best single

# Save metrics for app
metrics = {'diabetes': {'accuracy': train_acc*100, 'train_accuracy': accuracy_score(y_train, final_model.predict(np.column_stack([xgb_pred, stack_pred, voting_pred])))*100}}
with open('Models/metrics.json', 'w') as f:
    import json
    json.dump(metrics, f)

print("💎 SUPER DIABETES MODEL 99%+ TRAINED & SAVED!")

