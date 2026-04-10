import json
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
import joblib
import os

def evaluate_model(model, X, y, cv_folds=10):
    """Comprehensive model evaluation"""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    cv_acc = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    cv_f1 = cross_val_score(model, X, y, cv=cv, scoring='f1')
    cv_auc = cross_val_score(model, X, y, cv=cv, scoring='roc_auc')
    
    metrics = {
        'cv_accuracy_mean': float(cv_acc.mean()),
        'cv_accuracy_std': float(cv_acc.std()),
        'cv_f1_mean': float(cv_f1.mean()),
        'cv_auc_mean': float(cv_auc.mean()),
        'train_accuracy': float(accuracy_score(y, model.predict(X))),
        'features_count': X.shape[1]
    }
    
    print(f"CV Acc: {cv_acc.mean()*100:.2f}% ± {cv_acc.std()*100:.2f}%")
    print(f"Train Acc: {metrics['train_accuracy']*100:.2f}%")
    
    return metrics

def save_metrics(metrics_dict, model_dir='../Models'):
    """Save model metrics"""
    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics_dict, f, indent=2)
    print("Metrics saved to Models/metrics.json")

