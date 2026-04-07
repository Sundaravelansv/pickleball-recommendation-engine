"""
Quick evaluation of all trained ML models in the system.
Does NOT retrain - just loads the saved .pkl files and reports metrics.
"""
import joblib
import numpy as np
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
import os

print("=" * 60)
print("  PADDLE IMPACT PRO - ML MODEL EVALUATION REPORT")
print("=" * 60)

# ---- 1. Recommendation Engine Model ----
print("\n[1] RECOMMENDATION ENGINE MODEL")
print("    File: core/recommendation_model.pkl")
print("    Purpose: Classifies player stats into action labels\n")

rec_path = os.path.join('core', 'recommendation_model.pkl')
if os.path.exists(rec_path):
    rec_model = joblib.load(rec_path)
    
    # Recreate training distribution to evaluate model consistent with how it was trained
    np.random.seed(42)
    data = []
    for _ in range(1500):
        sweet_pct = np.random.uniform(0, 100)
        edge_pct = np.random.uniform(0, 100 - sweet_pct)
        surround_pct = 100 - sweet_pct - edge_pct
        accuracy = min(100, max(0, sweet_pct + 0.5 * surround_pct - 0.5 * edge_pct))
        consistency = np.random.uniform(20, 100)
        bat_weight = np.random.uniform(6.0, 12.0)
        
        if sweet_pct > 70 and consistency > 75: label = 4
        elif edge_pct > 30: label = 1
        elif consistency < 45: label = 2
        elif bat_weight > 9.5 and consistency < 60: label = 3
        else: label = 0
            
        data.append([sweet_pct, surround_pct, edge_pct, accuracy, consistency, bat_weight, label])
        
    import numpy as np
    D = np.array(data)
    X, y = D[:, :6], D[:, 6]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    y_pred = rec_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    labels_map = {
        0: "Center Zone Focus",
        1: "Swing Alignment (Edge)",
        2: "Hit Dispersion (Consistency)",
        3: "Grip Correction (Low Center)",
        4: "Great Form"
    }
    
    print(f"    Accuracy: {acc*100:.1f}%")
    print(f"    Classes: {rec_model.n_classes_}")
    print(f"    Estimators: {rec_model.n_estimators}")
    print(f"    Features: sweet_pct, surround_pct, edge_pct, accuracy, consistency, bat_weight")
    print("\n    Classification Report:")
    print(classification_report(y_test, y_pred, 
                                    target_names=[labels_map[i] for i in range(5)],
                                    zero_division=0))
else:
    print("    NOT FOUND - run train_ml_model.py to generate")

# ---- 2. Hit Validation Model ----
print("\n[2] HIT VALIDATION MODEL")
print("    File: core/hit_validation_model.pkl")
print("    Purpose: Classifies each detected mark as valid hit or noise\n")

val_path = os.path.join('core', 'hit_validation_model.pkl')
if os.path.exists(val_path):
    val_model = joblib.load(val_path)
    
    # Recreate a representative synthetic test set
    np.random.seed(7)
    data_v = []
    for _ in range(1000):
        is_valid = np.random.choice([0, 1], p=[0.3, 0.7])
        if is_valid:
            area = np.random.normal(150, 60)
            circularity = np.random.normal(0.8, 0.15)
            intensity = np.random.normal(80, 25)
        else:
            area = np.random.exponential(80) if np.random.rand() > 0.5 else np.random.normal(500, 100)
            circularity = np.random.uniform(0.1, 0.5)
            intensity = np.random.normal(40, 30)
        data_v.append([area, circularity, intensity, is_valid])
    
    D2 = np.array(data_v)
    X2, y2 = D2[:, :3], D2[:, 3]
    
    y_pred2 = val_model.predict(X2)
    acc2 = accuracy_score(y2, y_pred2)
    
    print(f"    Accuracy: {acc2*100:.1f}%")
    print(f"    Estimators: {val_model.n_estimators}")
    print(f"    Features: area, circularity, intensity_diff")
    print("\n    Classification Report:")
    print(classification_report(y2, y_pred2, target_names=["Invalid Hit", "Valid Hit"], zero_division=0))
else:
    print("    NOT FOUND - run train_ml_model.py to generate")

print("=" * 60)
