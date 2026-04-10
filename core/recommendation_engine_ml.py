import joblib
import os
import numpy as np

# Lazy-loaded model (loaded on first call, not at import time)
_rf_model = None
_ML_AVAILABLE = None
_MODEL_PATH = os.path.join(os.path.dirname(__file__), 'recommendation_model.pkl')

def _get_model():
    """Load the RandomForest model on first use."""
    global _rf_model, _ML_AVAILABLE
    if _ML_AVAILABLE is not None:
        return _rf_model, _ML_AVAILABLE
    try:
        _rf_model = joblib.load(_MODEL_PATH)
        _ML_AVAILABLE = True
    except Exception as e:
        _rf_model = None
        _ML_AVAILABLE = False
    return _rf_model, _ML_AVAILABLE

# Mapping from train labels to actual copy text (aligned with Flowchart terminologies)
RECOMMENDATION_DETAILS = {
    0: {
        "title": "Center Zone Focus",
        "action": "Use visual cues on the ball, keep eye contact longer before the swing.",
        "priority": "HIGH"
    },
    1: {
        "title": "Swing Alignment Suggestion - Excess Edge Hits",
        "action": "Shorten your backswing and ensure your body is positioned closer to the ball.",
        "priority": "HIGH"
    },
    2: {
        "title": "Improve Hit Dispersion (Consistency)",
        "action": "Practice repetitive wall drills. Your impact points are clustered but scattered.",
        "priority": "MEDIUM"
    },
    3: {
        "title": "Grip Correction Advice - Low Center Hit %",
        "action": "Your paddle might be too heavy or grip is slipping, causing late swings.",
        "priority": "MEDIUM"
    },
    4: {
        "title": "Great Form - Maintain Current Player Specific Hit Pattern",
        "action": "Sweet Spot Concentration Score is excellent. Focus on tactical play now.",
        "priority": "LOW"
    }
}

def build_recommendations(stats, bat_weight=8.0):
    """
    Hybrid recommendation generator. Uses ML if available, else rule-based.
    Stats dict: sweet_pct, surround_pct, edge_pct, accuracy, consistency
    """
    # Load model lazily on first call
    rf_model, ML_AVAILABLE = _get_model()

    # 1. Base ML model recommendation
    rec_results = []
    
    if ML_AVAILABLE and rf_model is not None:
        X_input = np.array([[
            stats.get('sweet_pct', 0),
            stats.get('surround_pct', 0),
            stats.get('edge_pct', 0),
            stats.get('accuracy', 0),
            stats.get('consistency', 0),
            bat_weight
        ]])
        
        pred_class = rf_model.predict(X_input)[0]
        # Get prediction probabilities for confidence
        probs = rf_model.predict_proba(X_input)[0]
        confidence = probs[pred_class] * 100
        
        # --- ML Based Label Refinement ---
        # Adjust prediction boundaries based on soft boundaries between zones
        if pred_class == 0 and confidence < 55.0 and stats.get('edge_pct', 0) > 15:
            # Shift label if the ML is uncertain but the rule-based soft boundary suggests edge issues
            pred_class = 1 
            confidence += 15.0 # Boost confidence after refining
            
        main_rec = RECOMMENDATION_DETAILS[pred_class].copy()
        main_rec["source"] = f"ML Based Personalized Recommendation ({confidence:.1f}% confidence)"
        rec_results.append(main_rec)
        
    else:
        # Fallback Rule-based Zonal Mapping
        if stats.get('edge_pct', 0) > 30:
            rec_results.append({
                "title": "Swing Alignment Suggestion - Excess Edge Hits",
                "action": "Focus on earlier preparation.",
                "priority": "HIGH",
                "source": "Rule Based Recommendation"
            })
        elif stats.get('sweet_pct', 0) > 60:
            rec_results.append({
                "title": "Great Form",
                "action": "Keep doing what you are doing.",
                "priority": "LOW",
                "source": "Rule Based Recommendation"
            })
        else:
            rec_results.append({
                "title": "Center Zone Focus",
                "action": "Watch the ball onto the paddle.",
                "priority": "MEDIUM",
                "source": "Rule Based Recommendation"
            })
            
    # Always add two extra rule-based secondary tips based on thresholds
    if stats.get('consistency', 0) < 50:
        rec_results.append({
            "title": "Consistency Alert (Hit Dispersion)",
            "action": "Your hits are highly scattered. Do targeted dinking drills to build muscle memory.",
            "priority": "MEDIUM",
            "source": "Rule Based Recommendation"
        })
        
    if stats.get('sweet_pct', 0) < 20:
        rec_results.append({
            "title": "Grip Correction Advice - Low Center Hit %",
            "action": "Make sure you are tracking the ball to your paddle face. Stop moving your head.",
            "priority": "HIGH",
            "source": "Rule Based Recommendation"
        })
        
    return rec_results[:3] # Return top 3 recommendations
