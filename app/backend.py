"""
sepsis_backend_rf.py
--------------------
Inference backend for the tuned Random Forest sepsis prediction model.
Includes Flask API endpoints for easy integration.

Usage:
  # Load and use
  backend = SepsisRFBackend('sepsis_model_rf.pkl')
  predictions = backend.predict(X_test)
  
  # Run Flask API
  python sepsis_backend_rf.py
"""

import joblib
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path


class SepsisRFBackend:
    """
    Backend for tuned Random Forest sepsis predictions
    """
    
    def __init__(self, model_path="sepsis_model_rf.pkl"):
        """
        Initialize the backend with trained model
        
        Args:
            model_path: Path to saved sepsis_model_rf.pkl
        """
        self.model = None
        self.numeric_cols = None
        self.categorical_cols = None
        self.metrics = None
        self.threshold = 0.5
        
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        try:
            model_package = joblib.load(model_path)
            self.model = model_package["model"]
            self.numeric_cols = model_package["numeric_cols"]
            self.categorical_cols = model_package["categorical_cols"]
            self.metrics = model_package.get("metrics", {})
            print(f"✓ Model loaded successfully from {model_path}")
            print(f"  Metrics: {self.metrics}")
        except Exception as e:
            raise Exception(f"Failed to load model: {e}")
    
    def predict(self, X, return_probabilities=False, return_confidence=False):
        """
        Make predictions on input data
        
        Args:
            X: Input features (DataFrame or array)
            return_probabilities: Include probability scores
            return_confidence: Include confidence levels
            
        Returns:
            predictions: Binary predictions (0/1)
            probabilities: Probability scores (optional)
            confidence: Confidence levels (optional)
        """
        try:
            # Convert to DataFrame if needed
            if isinstance(X, np.ndarray):
                X = pd.DataFrame(X, columns=self.numeric_cols + self.categorical_cols)
            
            predictions = self.model.predict(X)
            
            result = {"predictions": predictions}
            
            if return_probabilities:
                probabilities = self.model.predict_proba(X)[:, 1]
                result["probabilities"] = probabilities
            
            if return_confidence:
                proba = self.model.predict_proba(X)
                confidence = np.max(proba, axis=1)  # Max probability
                result["confidence"] = confidence
            
            return result
        except Exception as e:
            raise Exception(f"Prediction failed: {e}")
    
    def predict_with_threshold(self, X, threshold=None, return_metrics=False):
        """
        Make predictions using custom threshold
        
        Args:
            X: Input features
            threshold: Decision threshold (default: 0.5)
            return_metrics: Include confidence and probability
            
        Returns:
            predictions: Binary predictions
            probabilities: Probability scores
            confidence: Confidence levels
        """
        if threshold is None:
            threshold = self.threshold
        
        probabilities = self.model.predict_proba(X)[:, 1]
        predictions = (probabilities >= threshold).astype(int)
        
        result = {
            "predictions": predictions,
            "probabilities": probabilities,
            "threshold_used": threshold,
            "confidence": np.maximum(probabilities, 1 - probabilities)
        }
        
        return result
    
    def batch_predict(self, X, batch_size=1000):
        """
        Make predictions on large datasets in batches
        
        Args:
            X: Large input feature set
            batch_size: Batch size for processing
            
        Returns:
            All predictions concatenated
        """
        predictions = []
        probabilities = []
        
        for i in range(0, len(X), batch_size):
            batch = X[i:i+batch_size]
            preds = self.model.predict(batch)
            probs = self.model.predict_proba(batch)[:, 1]
            predictions.extend(preds)
            probabilities.extend(probs)
        
        return np.array(predictions), np.array(probabilities)
    
    def get_model_info(self):
        """Get model information"""
        return {
            "model_type": "Random Forest (Tuned)",
            "metrics": self.metrics,
            "numeric_features": len(self.numeric_cols),
            "categorical_features": len(self.categorical_cols),
            "current_threshold": self.threshold,
            "status": "Ready for predictions"
        }
    
    def set_threshold(self, threshold):
        """Update decision threshold"""
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")
        self.threshold = threshold
        print(f"Threshold updated to {threshold}")
    
    def explain_prediction(self, X_sample, sample_idx=0):
        """
        Explain a single prediction using SHAP-like approach
        (feature importance weighted by values)
        """
        try:
            # Get feature importance
            classifier = self.model.named_steps['classifier']
            importances = classifier.feature_importances_
            
            # Get feature names
            preprocessor = self.model.named_steps['preprocessor']
            feature_names = (self.numeric_cols + 
                           list(preprocessor.named_transformers_['cat']
                                .named_steps['encoder']
                                .get_feature_names_out(self.categorical_cols)))
            
            # Get the sample
            if isinstance(X_sample, pd.DataFrame):
                sample = X_sample.iloc[sample_idx]
            else:
                sample = X_sample[sample_idx]
            
            # Prediction
            prediction = self.predict(X_sample[sample_idx:sample_idx+1])["predictions"][0]
            probability = self.model.predict_proba(X_sample[sample_idx:sample_idx+1])[0, 1]
            
            # Create explanation
            explanation = {
                "prediction": int(prediction),
                "probability": float(probability),
                "top_influential_features": [
                    {"feature": feature_names[i], "importance": float(importances[i])}
                    for i in np.argsort(importances)[-5:][::-1]
                ]
            }
            
            return explanation
        except Exception as e:
            return {"error": str(e)}


# ============================================================================
# FLASK API
# ============================================================================

def create_flask_app(model_path="sepsis_model_rf.pkl"):
    """Create Flask API for model predictions"""
    try:
        from flask import Flask, request, jsonify
    except ImportError:
        print("Flask not installed. Install with: pip install flask")
        return None
    
    app = Flask(__name__)
    backend = SepsisRFBackend(model_path)
    
    @app.route('/health', methods=['GET'])
    def health():
        """Health check endpoint"""
        return jsonify({
            "status": "healthy",
            "model_info": backend.get_model_info()
        })
    
    @app.route('/predict', methods=['POST'])
    def predict():
        """
        Prediction endpoint
        
        Expected JSON:
        {
            "features": [[...], [...], ...],  # List of feature arrays
            "return_probabilities": true,
            "threshold": 0.5
        }
        """
        try:
            data = request.json
            X = np.array(data['features'])
            threshold = data.get('threshold', backend.threshold)
            return_probs = data.get('return_probabilities', True)
            
            result = backend.predict_with_threshold(X, threshold=threshold)
            
            return jsonify({
                "predictions": result["predictions"].tolist(),
                "probabilities": result["probabilities"].tolist(),
                "threshold": threshold,
                "confidence": result["confidence"].tolist(),
                "status": "success"
            })
        except Exception as e:
            return jsonify({"error": str(e), "status": "error"}), 400
    
    @app.route('/batch-predict', methods=['POST'])
    def batch_predict():
        """Batch prediction for large datasets"""
        try:
            data = request.json
            X = np.array(data['features'])
            batch_size = data.get('batch_size', 1000)
            
            preds, probs = backend.batch_predict(X, batch_size=batch_size)
            
            return jsonify({
                "predictions": preds.tolist(),
                "probabilities": probs.tolist(),
                "total_samples": len(preds),
                "status": "success"
            })
        except Exception as e:
            return jsonify({"error": str(e), "status": "error"}), 400
    
    @app.route('/explain', methods=['POST'])
    def explain():
        """Explain a specific prediction"""
        try:
            data = request.json
            X = np.array(data['features'])
            sample_idx = data.get('sample_idx', 0)
            
            explanation = backend.explain_prediction(X, sample_idx=sample_idx)
            
            return jsonify({
                "explanation": explanation,
                "status": "success"
            })
        except Exception as e:
            return jsonify({"error": str(e), "status": "error"}), 400
    
    @app.route('/model-info', methods=['GET'])
    def model_info():
        """Get detailed model information"""
        return jsonify(backend.get_model_info())
    
    @app.route('/set-threshold', methods=['POST'])
    def set_threshold():
        """Update decision threshold"""
        try:
            data = request.json
            threshold = data.get('threshold')
            
            if threshold is None:
                return jsonify({"error": "threshold required"}), 400
            
            backend.set_threshold(threshold)
            return jsonify({
                "new_threshold": threshold,
                "status": "success"
            })
        except Exception as e:
            return jsonify({"error": str(e), "status": "error"}), 400
    
    return app


if __name__ == "__main__":
    import sys
    
    # Try to run Flask app
    try:
        from flask import Flask
        
        print("="*60)
        print("SEPSIS PREDICTION - TUNED RANDOM FOREST BACKEND")
        print("="*60)
        
        app = create_flask_app("sepsis_model_rf.pkl")
        
        if app:
            print("\n🚀 Starting Flask API...")
            print("   Local: http://localhost:5000")
            print("\nAvailable endpoints:")
            print("   GET  /health              - Health check")
            print("   GET  /model-info          - Model information")
            print("   POST /predict             - Make predictions")
            print("   POST /batch-predict       - Batch predictions")
            print("   POST /explain             - Explain prediction")
            print("   POST /set-threshold       - Update threshold")
            print("\n" + "="*60 + "\n")
            
            app.run(debug=False, host='0.0.0.0', port=5000)
        else:
            print("Flask not available. Use the backend class directly:")
            print("  backend = SepsisRFBackend('sepsis_model_rf.pkl')")
    
    except ImportError:
        print("Flask not installed. To use the API, run:")
        print("  pip install flask")
        print("\nYou can still use the backend class directly:")
        print("  backend = SepsisRFBackend('sepsis_model_rf.pkl')")
        print("  predictions = backend.predict(X_test)")
