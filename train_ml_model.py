import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import os
import cv2
from glob import glob

# Import core image processing
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from core.image_processing import preprocess_image, find_impacts, calculate_zones

RECOMMENDATIONS = {
    0: "Focus on Centre Contact",
    1: "Reduce Edge Mis-hits",
    2: "Improve Stroke Consistency",
    3: "Adjust Bat Weight / Grip",
    4: "Great Form - Maintain Current Technique"
}

def load_dataset_features(dataset_path="datasets"):
    """
    Reads images from the datasets folder, runs them through the CV pipeline
    to extract actual hit percentages, and synthetically correlates dummy attributes
    for ML training purposes.
    """
    image_paths = glob(os.path.join(dataset_path, "*.jpeg")) + glob(os.path.join(dataset_path, "*.jpg")) + glob(os.path.join(dataset_path, "*.png"))
    
    if not image_paths:
        print(f"No images found in {dataset_path}! Creating default synthetic data backup.")
        return None

    data = []
    print(f"Found {len(image_paths)} images. Processing features...")
    
    # We will simulate multiple "hits" over these images by running them multiple times 
    # with slight variations to build a dataset large enough for a RandomForest.
    # We will iterate each image 50 times with jitter to simulate a 1000+ row dataset.
    
    for _ in range(50):
        for img_path in image_paths:
            try:
                with open(img_path, 'rb') as f:
                    img_bytes = f.read()
                    
                cropped, gray, mask, orig = preprocess_image(img_bytes)
                
                # Add slight random augmentations to min/max area to simulate variations
                min_area = np.random.randint(5, 15)
                max_area = np.random.randint(400, 600)
                
                hits = find_impacts(gray, mask, min_area, max_area)
                if len(hits) < 3:
                    continue # Skip images that error out or have no scuffs
                    
                h, w = cropped.shape[:2]
                
                # Simulate a sweet spot (add random jitter to represent user selection)
                cx = w//2 + np.random.randint(-w//10, w//10)
                cy = h//2 + np.random.randint(-h//10, h//10)
                
                stats, _, _ = calculate_zones(hits, w, h, sweet_spot_center=(cx, cy))
                
                # Jitter stats slightly for ML variance
                sweet_pct = max(0, min(100, stats['sweet_pct'] + np.random.normal(0, 5)))
                surround_pct = max(0, min(100 - sweet_pct, stats['surround_pct'] + np.random.normal(0, 5)))
                edge_pct = max(0, 100 - sweet_pct - surround_pct)
                
                accuracy = max(0, min(100, stats['accuracy'] + np.random.normal(0, 3)))
                consistency = max(0, min(100, stats['consistency'] + np.random.normal(0, 5)))
                
                # Assign random realistic bat weight
                bat_weight = np.random.uniform(6.5, 11.5)
                
                # Label generation logic based on actual derived stats
                if sweet_pct > 65 and consistency > 70:
                    label = 4 # Great form
                elif edge_pct > 25:
                    label = 1 # Edge mis-hits
                elif consistency < 45:
                    label = 2 # Inconsistent
                elif bat_weight > 9.0 and consistency < 55:
                    label = 3 # Weight issue
                else:
                    label = 0 # Center contact focus
                    
                data.append({
                    'sweet_pct': sweet_pct,
                    'surround_pct': surround_pct,
                    'edge_pct': edge_pct,
                    'accuracy': accuracy,
                    'consistency': consistency,
                    'bat_weight': bat_weight,
                    'target': label
                })
            except Exception as e:
                pass # safely ignore corrupted images
                
    if not data:
        return None
        
    df = pd.DataFrame(data)
    print(f"Generated {len(df)} feature rows from images.")
    return df

def generate_balanced_synthetic_data(samples_per_class=400):
    """
    Generates perfectly balanced synthetic training data with equal samples
    per class to prevent the class imbalance issue that causes low recall
    on underrepresented labels.
    """
    np.random.seed(42)
    data = []
    
    # ----- Class 0: Center Zone Focus -----
    # Poor sweet spot but not edgy or inconsistent
    for _ in range(samples_per_class):
        sweet_pct = np.random.uniform(15, 50)
        edge_pct = np.random.uniform(5, 25)
        surround_pct = 100 - sweet_pct - edge_pct
        consistency = np.random.uniform(50, 80)
        bat_weight = np.random.uniform(6.5, 10.0)
        accuracy = min(100, max(0, sweet_pct + 0.5*surround_pct - 0.5*edge_pct))
        data.append({'sweet_pct': sweet_pct, 'surround_pct': surround_pct,
                     'edge_pct': edge_pct, 'accuracy': accuracy,
                     'consistency': consistency, 'bat_weight': bat_weight, 'target': 0})

    # ----- Class 1: Swing Alignment (Excess Edge Hits) -----
    for _ in range(samples_per_class):
        sweet_pct = np.random.uniform(5, 35)
        edge_pct = np.random.uniform(30, 70)
        surround_pct = 100 - sweet_pct - edge_pct
        consistency = np.random.uniform(30, 75)
        bat_weight = np.random.uniform(6.5, 11.5)
        accuracy = min(100, max(0, sweet_pct + 0.5*surround_pct - 0.5*edge_pct))
        data.append({'sweet_pct': sweet_pct, 'surround_pct': surround_pct,
                     'edge_pct': edge_pct, 'accuracy': accuracy,
                     'consistency': consistency, 'bat_weight': bat_weight, 'target': 1})

    # ----- Class 2: Consistency Issue (High Dispersion) -----
    for _ in range(samples_per_class):
        sweet_pct = np.random.uniform(10, 50)
        edge_pct = np.random.uniform(5, 25)
        surround_pct = 100 - sweet_pct - edge_pct
        consistency = np.random.uniform(10, 44)  # Key feature: low consistency
        bat_weight = np.random.uniform(6.5, 10.5)
        accuracy = min(100, max(0, sweet_pct + 0.5*surround_pct - 0.5*edge_pct))
        data.append({'sweet_pct': sweet_pct, 'surround_pct': surround_pct,
                     'edge_pct': edge_pct, 'accuracy': accuracy,
                     'consistency': consistency, 'bat_weight': bat_weight, 'target': 2})

    # ----- Class 3: Grip Correction (Low Center + Heavy Bat) -----
    for _ in range(samples_per_class):
        sweet_pct = np.random.uniform(5, 20)  # Key feature: very low sweet spot
        edge_pct = np.random.uniform(10, 35)
        surround_pct = 100 - sweet_pct - edge_pct
        consistency = np.random.uniform(35, 60)
        bat_weight = np.random.uniform(9.5, 12.0)  # Key feature: heavy bat
        accuracy = min(100, max(0, sweet_pct + 0.5*surround_pct - 0.5*edge_pct))
        data.append({'sweet_pct': sweet_pct, 'surround_pct': surround_pct,
                     'edge_pct': edge_pct, 'accuracy': accuracy,
                     'consistency': consistency, 'bat_weight': bat_weight, 'target': 3})

    # ----- Class 4: Great Form -----
    for _ in range(samples_per_class):
        sweet_pct = np.random.uniform(65, 95)  # Key feature: very high sweet %
        edge_pct = np.random.uniform(0, 10)
        surround_pct = 100 - sweet_pct - edge_pct
        consistency = np.random.uniform(70, 100)  # Key feature: high consistency
        bat_weight = np.random.uniform(6.5, 10.5)
        accuracy = min(100, max(0, sweet_pct + 0.5*surround_pct - 0.5*edge_pct))
        data.append({'sweet_pct': sweet_pct, 'surround_pct': surround_pct,
                     'edge_pct': edge_pct, 'accuracy': accuracy,
                     'consistency': consistency, 'bat_weight': bat_weight, 'target': 4})
    
    return pd.DataFrame(data)

def train_model():
    print("Loading image features from 'datasets' folder...")
    df_real = load_dataset_features(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets'))
    
    # Always mix balanced synthetic data to fix class imbalance
    print("Generating balanced synthetic data to ensure all classes are well-represented...")
    df_synthetic = generate_balanced_synthetic_data(samples_per_class=400)
    
    if df_real is not None and len(df_real) >= 50:
        df = pd.concat([df_real, df_synthetic], ignore_index=True)
        print(f"Combined real ({len(df_real)} rows) + synthetic ({len(df_synthetic)} rows) = {len(df)} total rows")
    else:
        print("Falling back to balanced synthetic data only.")
        df = df_synthetic
    
    X = df[['sweet_pct', 'surround_pct', 'edge_pct', 'accuracy', 'consistency', 'bat_weight']]
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Training RandomForest Classifier with balanced class weights...")
    model = RandomForestClassifier(
        n_estimators=200,          # More trees for stability
        max_depth=None,            # Unlimited depth for complex patterns
        min_samples_leaf=2,        # Prevent overfitting
        class_weight='balanced',   # Handle any remaining imbalance
        random_state=42
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    print("\n--- RECOMMENDATION ENGINE EVALUATION ---")
    try:
        print(classification_report(y_test, y_pred, target_names=[RECOMMENDATIONS[i] for i in range(5)]))
    except:
        print(classification_report(y_test, y_pred))
    print("----------------------------------------\n")
    
    os.makedirs('core', exist_ok=True)
    joblib.dump(model, 'core/recommendation_model.pkl')
    print("Model saved to core/recommendation_model.pkl")

def train_hit_validation_model(dataset_path="datasets"):
    """
    Trains a secondary ML model for Hit Validation & Refinement 
    (as per the flowchart) to classify if a detected mark is a 'Valid hit' or 'Invalid hit'
    and provide a Heat Confidence Score.
    
    This has been upgraded to scan the actual images in the `datasets` folder,
    extract real scuffs/marks, and train on their actual visual properties 
    using heuristic labeling.
    """
    print("Training Hit Validation ML Model on real contour data from datasets...")
    
    image_paths = glob(os.path.join(dataset_path, "*.jpeg")) + glob(os.path.join(dataset_path, "*.jpg")) + glob(os.path.join(dataset_path, "*.png"))
    data = []
    
    for img_path in image_paths:
        try:
            with open(img_path, 'rb') as f:
                img_bytes = f.read()
                
            cropped_color, gray_img, mask_img, orig = preprocess_image(img_bytes)
            
            # Contrast enhancement
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            cl1 = clahe.apply(gray_img)
            filtered = cv2.bilateralFilter(cl1, 9, 75, 75)
            thresh = cv2.adaptiveThreshold(filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
            
            kernel_erode = np.ones((7,7), np.uint8)
            eroded_mask = cv2.erode(mask_img, kernel_erode, iterations=2)
            thresh = cv2.bitwise_and(thresh, thresh, mask=eroded_mask)
            
            kernel = np.ones((3,3), np.uint8)
            opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
            contours, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for c in contours:
                area = cv2.contourArea(c)
                if area > 2: # Ignore purely single pixel noise
                    M = cv2.moments(c)
                    if M["m00"] != 0:
                        cX = int(M["m10"] / M["m00"])
                        cY = int(M["m01"] / M["m00"])
                        
                        perimeter = cv2.arcLength(c, True)
                        circularity = 4 * np.pi * (area / (perimeter * perimeter)) if perimeter > 0 else 0
                        intensity_diff = 255 - gray_img[cY, cX] if cY < gray_img.shape[0] and cX < gray_img.shape[1] else 0
                        
                        # Heuristic labeling for bootstrapping the ML Model:
                        # A valid pickleball hit is usually reasonably sized and somewhat round.
                        # Scratches, edge reflections, and massive noise patches are invalid.
                        is_valid = 1 if (15 <= area <= 600) and (circularity >= 0.45) else 0
                        
                        data.append({
                            'area': area,
                            'circularity': circularity,
                            'intensity_diff': intensity_diff,
                            'valid': is_valid
                        })
        except Exception as e:
            pass # ignore unreadable images
            
    # If the dataset was empty or failed, fallback to synthetic data 
    if len(data) < 50:
        print("Not enough real contours found in datasets. Supplementing with synthetic data...")
        np.random.seed(42)
        for _ in range(2000):
            is_valid = np.random.choice([0, 1], p=[0.3, 0.7])
            if is_valid:
                area = np.random.normal(150, 60)
                circularity = np.random.normal(0.8, 0.15)
                intensity = np.random.normal(80, 25)
            else:
                area = np.random.exponential(80) if np.random.rand() > 0.5 else np.random.normal(500, 100)
                circularity = np.random.uniform(0.1, 0.5)
                intensity = np.random.normal(40, 30)
            data.append({
                'area': area,
                'circularity': circularity,
                'intensity_diff': intensity,
                'valid': is_valid
            })
            
    df = pd.DataFrame(data)
    print(f"Training Hit Validation Model on {len(df)} contour samples...")
    
    X = df[['area', 'circularity', 'intensity_diff']]
    y = df['valid']
    
    # Split for evaluation
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    
    # Evaluate Validation Model
    y_pred = model.predict(X_test)
    print("\n--- HIT VALIDATION MODEL EVALUATION ---")
    print(classification_report(y_test, y_pred, target_names=["Invalid", "Valid"]))
    print("---------------------------------------\n")
    
    os.makedirs('core', exist_ok=True)
    joblib.dump(model, 'core/hit_validation_model.pkl')
    print("Model saved to core/hit_validation_model.pkl")

if __name__ == "__main__":
    train_model()
    train_hit_validation_model()
