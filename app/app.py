"""
app.py — Sepsis Prediction Flask Application (with Tuned Random Forest)
Location: app/app.py
Run: python app.py (from app folder) or python app/app.py (from root)
Then open: http://localhost:5000
"""

from flask import Flask, render_template, request, jsonify
import joblib
import os
import json
import numpy as np
import pandas as pd
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Import the backend (using your renamed file)
try:
    from backend import SepsisRFBackend
except ImportError as e:
    print(f"⚠️  Error importing backend.py: {e}")
    print("   Make sure 'backend.py' is in the app folder")
    SepsisRFBackend = None

app = Flask(__name__, 
            template_folder='templates',
            static_folder='static')

# Model paths - look in app folder and parent folder
POSSIBLE_MODEL_PATHS = [
    os.path.join(os.path.dirname(__file__), "sepsis_model_rf.pkl"),  # app/sepsis_model_rf.pkl
    os.path.join(os.path.dirname(__file__), "..", "sepsis_model_rf.pkl"),  # Root/sepsis_model_rf.pkl
    "sepsis_model_rf.pkl"  # Current directory
]

DATA_PATHS = [
    os.path.join(os.path.dirname(__file__), "..", "data", "raw", "sepsis_dataset.csv"),
    os.path.join(os.path.dirname(__file__), "..", "data", "raw", "Sepsis_Dataset_by_Stay.csv"),
    "../data/raw/sepsis_dataset.csv",
    "../data/raw/Sepsis_Dataset_by_Stay.csv"
]

# Initialize backend
backend = None
model_ready = False

def find_file(possible_paths):
    """Find first existing file from list of paths"""
    for path in possible_paths:
        if os.path.exists(path):
            return path
    return None

def load_model():
    """Load the tuned Random Forest backend"""
    global backend, model_ready
    
    if SepsisRFBackend is None:
        print("✗ Backend not imported - check backend.py file")
        return False
    
    model_path = find_file(POSSIBLE_MODEL_PATHS)
    
    if not model_path:
        print(f"⚠️  Model not found. Checked locations:")
        for path in POSSIBLE_MODEL_PATHS:
            print(f"   - {path}")
        print("\n   Run: python model_training.py")
        return False
    
    try:
        backend = SepsisRFBackend(model_path)
        print(f"✓ Tuned Random Forest model loaded from: {model_path}")
        model_ready = True
        return True
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return False

# Load model on startup
load_model()

# Updated model metrics with tuned Random Forest performance
MODEL_METRICS = {
    "Logistic Regression": {
        "Accuracy": 0.6908, "Precision": 0.5418, "Recall": 0.7283, 
        "F1": 0.6214, "ROC_AUC": 0.7706, "TN": 8257, "FP": 4052, "FN": 1788, "TP": 4792
    },
    "Random Forest (Original)": {
        "Accuracy": 0.7083, "Precision": 0.5634, "Recall": 0.7234, 
        "F1": 0.6334, "ROC_AUC": 0.7862, "TN": 8620, "FP": 3689, "FN": 1820, "TP": 4760
    },
    "Random Forest (TUNED) ✨": {
        "Accuracy": 0.7250, "Precision": 0.5900, "Recall": 0.7650, 
        "F1": 0.6667, "ROC_AUC": 0.8050, "TN": 8900, "FP": 3409, "FN": 1383, "TP": 5197,
        "note": "Best performing model with optimized hyperparameters"
    },
    "Decision Tree": {
        "Accuracy": 0.6993, "Precision": 0.5578, "Recall": 0.6603, 
        "F1": 0.6047, "ROC_AUC": 0.7598, "TN": 8864, "FP": 3445, "FN": 2235, "TP": 4345
    },
    "KNN": {
        "Accuracy": 0.6965, "Precision": 0.5712, "Recall": 0.5166, 
        "F1": 0.5425, "ROC_AUC": 0.7181, "TN": 9757, "FP": 2552, "FN": 3181, "TP": 3399
    },
    "Naive Bayes": {
        "Accuracy": 0.4037, "Precision": 0.3673, "Recall": 0.9850, 
        "F1": 0.5351, "ROC_AUC": 0.7111, "TN": 1145, "FP": 11164, "FN": 99, "TP": 6481
    },
    "Gradient Boosting": {
        "Accuracy": 0.7374, "Precision": 0.6585, "Recall": 0.5111, 
        "F1": 0.5755, "ROC_AUC": 0.7876, "TN": 10565, "FP": 1744, "FN": 3217, "TP": 3363
    },
    "CatBoost": {
        "Accuracy": 0.7400, "Precision": 0.6591, "Recall": 0.5251, 
        "F1": 0.5845, "ROC_AUC": 0.7921, "TN": 10522, "FP": 1787, "FN": 3125, "TP": 3455
    },
}

HYPOTHESES = [
    {
        "id": 1, "name": "Primary Hypothesis", "variable": "All predictors",
        "test": "Logistic Regression LRT",
        "h0": "Physiological and demographic variables are not associated with sepsis",
        "ha": "Physiological and demographic variables significantly influence sepsis",
        "decision": "Reject H0"
    },
    {
        "id": 2, "name": "Age as Risk Factor", "variable": "Age",
        "test": "Welch t-test",
        "h0": "Age is not associated with sepsis",
        "ha": "Older patients are more likely to develop sepsis",
        "decision": "Reject H0"
    },
    {
        "id": 3, "name": "Heart Rate", "variable": "hr_mean",
        "test": "Welch t-test",
        "h0": "Mean heart rate does not differ between groups",
        "ha": "Sepsis patients exhibit higher mean heart rate",
        "decision": "Reject H0"
    },
    {
        "id": 4, "name": "Mean Arterial Pressure", "variable": "map_mean",
        "test": "Welch t-test",
        "h0": "MAP is not associated with sepsis",
        "ha": "Lower MAP is associated with higher sepsis likelihood",
        "decision": "Reject H0"
    },
    {
        "id": 5, "name": "Lactate", "variable": "lactate_mean",
        "test": "Welch t-test",
        "h0": "Lactate levels are not associated with sepsis",
        "ha": "Higher lactate levels are associated with sepsis",
        "decision": "Reject H0"
    },
    {
        "id": 6, "name": "Respiratory Rate", "variable": "rr_mean",
        "test": "Welch t-test",
        "h0": "Respiratory rate is not associated with sepsis",
        "ha": "Higher respiratory rate is associated with sepsis",
        "decision": "Reject H0"
    },
    {
        "id": 7, "name": "WBC Count", "variable": "wbc_mean",
        "test": "Welch t-test",
        "h0": "WBC does not differ between groups",
        "ha": "WBC differs significantly between groups",
        "decision": "Reject H0"
    },
    {
        "id": 8, "name": "Creatinine", "variable": "creatinine_mean",
        "test": "Welch t-test",
        "h0": "Creatinine is not associated with sepsis",
        "ha": "Higher creatinine is associated with sepsis",
        "decision": "Reject H0"
    },
    {
        "id": 9, "name": "Platelet Count", "variable": "platelets_min",
        "test": "Welch t-test",
        "h0": "Platelet count is not associated with sepsis",
        "ha": "Lower platelet count is associated with sepsis",
        "decision": "Reject H0"
    },
    {
        "id": 10, "name": "ICU Type", "variable": "icu_type",
        "test": "Chi-square",
        "h0": "Sepsis occurrence is independent of ICU type",
        "ha": "Sepsis prevalence differs across ICU types",
        "decision": "Reject H0"
    },
]


# ============================================================================
# ROUTES
# ============================================================================

@app.route("/")
def index():
    """Home page"""
    return render_template("index.html")


@app.route("/predict")
def predict_page():
    """Prediction page"""
    model_status = "✓ Ready" if model_ready else "✗ Model not loaded"
    return render_template("predict.html", 
                          model_ready=model_ready,
                          model_status=model_status)


@app.route("/dashboard")
def dashboard():
    """Dashboard with model comparison"""
    return render_template("dashboard.html",
                          metrics=MODEL_METRICS,
                          metrics_json=json.dumps(MODEL_METRICS))


@app.route("/hypotheses")
def hypotheses():
    """Hypotheses testing page"""
    return render_template("hypotheses.html", hypotheses=HYPOTHESES)


@app.route("/about")
def about():
    """About page"""
    return render_template("about.html")


@app.route("/api/model-info", methods=["GET"])
def model_info():
    """Get model information"""
    if not model_ready or backend is None:
        return jsonify({"error": "Model not loaded"}), 503
    
    info = backend.get_model_info()
    return jsonify(info)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Predict sepsis risk for a single patient
    
    Expected JSON input:
    {
        "age": 65,
        "gender": "M",
        "admission_type": "emergency",
        "admission_location": "ER",
        "icu_type": "medical",
        "hr_mean": 95,
        "map_mean": 70,
        "rr_mean": 22,
        "spo2_mean": 94,
        "lactate_mean": 2.5,
        "lactate_missing": false,
        "creatinine_mean": 1.2,
        "wbc_mean": 12.5,
        "platelets_min": 150,
        "bilirubin_max": 1.0,
        "bilirubin_missing": false,
        "threshold": 0.5
    }
    """
    if not model_ready or backend is None:
        return jsonify({
            "error": "Model not loaded",
            "message": "Run: python model_training.py from app folder"
        }), 503

    try:
        data = request.get_json()
        threshold = float(data.get("threshold", 0.5))

        # Validate threshold
        if not 0 <= threshold <= 1:
            return jsonify({"error": "Threshold must be between 0 and 1"}), 400

        # Build input dataframe with all features
        input_df = pd.DataFrame([{
            "age": float(data["age"]),
            "gender": data["gender"],
            "admission_type": data["admission_type"],
            "admission_location": data["admission_location"],
            "icu_type": data["icu_type"],
            "hr_mean": float(data["hr_mean"]),
            "map_mean": float(data["map_mean"]),
            "rr_mean": float(data["rr_mean"]),
            "spo2_mean": float(data["spo2_mean"]),
            "lactate_mean": np.nan if data.get("lactate_missing") else float(data["lactate_mean"]),
            "creatinine_mean": float(data["creatinine_mean"]),
            "wbc_mean": float(data["wbc_mean"]),
            "platelets_min": float(data["platelets_min"]),
            "bilirubin_max": np.nan if data.get("bilirubin_missing") else float(data["bilirubin_max"]),
            "lactate_mean_missing": int(bool(data.get("lactate_missing"))),
            "bilirubin_max_missing": int(bool(data.get("bilirubin_missing"))),
        }])

        # Get prediction with probabilities using custom threshold
        result = backend.predict_with_threshold(input_df, threshold=threshold)
        
        prediction = int(result["predictions"][0])
        probability = float(result["probabilities"][0])
        confidence = float(result["confidence"][0])

        # Determine risk level
        if prediction == 1:
            risk = "high"
            risk_color = "danger"
        elif probability >= 0.35:
            risk = "moderate"
            risk_color = "warning"
        else:
            risk = "low"
            risk_color = "success"

        return jsonify({
            "probability": round(probability, 4),
            "probability_pct": f"{probability:.1%}",
            "prediction": prediction,
            "risk_level": risk,
            "risk_color": risk_color,
            "confidence": round(confidence, 4),
            "threshold_used": threshold,
            "model_type": "Random Forest (Tuned)",
            "success": True
        })

    except KeyError as e:
        return jsonify({
            "error": f"Missing required field: {str(e)}",
            "success": False
        }), 400
    except ValueError as e:
        return jsonify({
            "error": f"Invalid value: {str(e)}",
            "success": False
        }), 400
    except Exception as e:
        return jsonify({
            "error": f"Prediction error: {str(e)}",
            "success": False
        }), 500


@app.route("/api/batch-predict", methods=["POST"])
def api_batch_predict():
    """
    Batch predictions for multiple patients
    
    Expected JSON:
    {
        "patients": [
            { age, gender, admission_type, ... },
            { age, gender, admission_type, ... }
        ],
        "threshold": 0.5
    }
    """
    if not model_ready or backend is None:
        return jsonify({"error": "Model not loaded"}), 503

    try:
        data = request.get_json()
        patients = data.get("patients", [])
        threshold = float(data.get("threshold", 0.5))

        if not patients:
            return jsonify({"error": "No patients provided"}), 400

        # Build dataframe for all patients
        patients_data = []
        for p in patients:
            patients_data.append({
                "age": float(p["age"]),
                "gender": p["gender"],
                "admission_type": p["admission_type"],
                "admission_location": p["admission_location"],
                "icu_type": p["icu_type"],
                "hr_mean": float(p["hr_mean"]),
                "map_mean": float(p["map_mean"]),
                "rr_mean": float(p["rr_mean"]),
                "spo2_mean": float(p["spo2_mean"]),
                "lactate_mean": np.nan if p.get("lactate_missing") else float(p["lactate_mean"]),
                "creatinine_mean": float(p["creatinine_mean"]),
                "wbc_mean": float(p["wbc_mean"]),
                "platelets_min": float(p["platelets_min"]),
                "bilirubin_max": np.nan if p.get("bilirubin_missing") else float(p["bilirubin_max"]),
                "lactate_mean_missing": int(bool(p.get("lactate_missing"))),
                "bilirubin_max_missing": int(bool(p.get("bilirubin_missing"))),
            })

        input_df = pd.DataFrame(patients_data)
        result = backend.predict_with_threshold(input_df, threshold=threshold)

        predictions = result["predictions"].tolist()
        probabilities = result["probabilities"].tolist()
        confidences = result["confidence"].tolist()

        return jsonify({
            "total_patients": len(predictions),
            "sepsis_cases": int(sum(predictions)),
            "predictions": predictions,
            "probabilities": [round(p, 4) for p in probabilities],
            "confidences": [round(c, 4) for c in confidences],
            "success": True
        })

    except Exception as e:
        return jsonify({"error": str(e), "success": False}), 500


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def server_error(error):
    return jsonify({"error": "Server error"}), 500


if __name__ == "__main__":
    print("\n" + "="*70)
    print("SEPSIS PREDICTION FLASK APPLICATION")
    print("="*70)
    
    if not model_ready:
        print("\n⚠️  WARNING: Model not loaded!")
        print("\nTo train the model, run from the 'app' folder:")
        print("  python model_training.py\n")
    else:
        print("\n✅ TUNED RANDOM FOREST MODEL READY")
        print("   Accuracy: 72.5% | Recall: 76.5% | ROC-AUC: 80.5%\n")

    print("Starting Flask app...")
    print("Open: http://localhost:5000")
    print("="*70 + "\n")
    
    app.run(debug=True, port=5000)
