"""
Machine Learning Backend for Sepsis Prediction
Production-ready script to load and use the tuned models
"""

import joblib
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

class MLBackend:
    """
    Wrapper class for ML models with preprocessing pipeline
    """
    
    def __init__(self, model_path_rf=None, model_path_et=None):
        """
        Initialize the ML backend with trained models
        
        Args:
            model_path_rf: Path to saved Random Forest model
            model_path_et: Path to saved Extra Trees model
        """
        self.best_rf = None
        self.best_et = None
        self.threshold = 0.3  # Optimized threshold for high recall
        
        # Load models if paths provided
        if model_path_rf:
            try:
                self.best_rf = joblib.load(model_path_rf)
                print("✓ Random Forest model loaded")
            except Exception as e:
                print(f"✗ Failed to load RF model: {e}")
        
        if model_path_et:
            try:
                self.best_et = joblib.load(model_path_et)
                print("✓ Extra Trees model loaded")
            except Exception as e:
                print(f"✗ Failed to load ET model: {e}")
    
    def predict_rf(self, X, return_probabilities=False):
        """
        Make predictions using Random Forest model
        
        Args:
            X: Input features (DataFrame or array)
            return_probabilities: If True, return probability scores
            
        Returns:
            predictions: Binary predictions (0/1)
            probabilities: Prediction probabilities (if requested)
        """
        if self.best_rf is None:
            raise ValueError("Random Forest model not loaded")
        
        predictions = self.best_rf.predict(X)
        
        if return_probabilities:
            probabilities = self.best_rf.predict_proba(X)[:, 1]
            return predictions, probabilities
        
        return predictions
    
    def predict_et(self, X, threshold=None, return_probabilities=False):
        """
        Make predictions using Extra Trees model with optimized threshold
        
        Args:
            X: Input features (DataFrame or array)
            threshold: Decision threshold (default: 0.3 for high recall)
            return_probabilities: If True, return probability scores
            
        Returns:
            predictions: Binary predictions (0/1)
            probabilities: Prediction probabilities (if requested)
        """
        if self.best_et is None:
            raise ValueError("Extra Trees model not loaded")
        
        if threshold is None:
            threshold = self.threshold
        
        probabilities = self.best_et.predict_proba(X)[:, 1]
        predictions = (probabilities >= threshold).astype(int)
        
        if return_probabilities:
            return predictions, probabilities
        
        return predictions
    
    def predict_ensemble(self, X, threshold=None, return_probabilities=False):
        """
        Make predictions using ensemble of both models (average)
        
        Args:
            X: Input features (DataFrame or array)
            threshold: Decision threshold
            return_probabilities: If True, return probability scores
            
        Returns:
            predictions: Binary predictions (0/1)
            probabilities: Averaged prediction probabilities
        """
        if self.best_rf is None or self.best_et is None:
            raise ValueError("Both models must be loaded for ensemble predictions")
        
        if threshold is None:
            threshold = self.threshold
        
        # Get probabilities from both models
        rf_prob = self.best_rf.predict_proba(X)[:, 1]
        et_prob = self.best_et.predict_proba(X)[:, 1]
        
        # Average the probabilities
        ensemble_prob = (rf_prob + et_prob) / 2
        predictions = (ensemble_prob >= threshold).astype(int)
        
        if return_probabilities:
            return predictions, ensemble_prob
        
        return predictions
    
    def set_threshold(self, threshold):
        """Update the decision threshold"""
        self.threshold = threshold
        print(f"Threshold updated to {threshold}")
    
    def get_model_info(self):
        """Get information about loaded models"""
        info = {
            "random_forest_loaded": self.best_rf is not None,
            "extra_trees_loaded": self.best_et is not None,
            "current_threshold": self.threshold
        }
        return info


# Example Flask app integration
def create_flask_app(rf_model_path, et_model_path):
    """
    Create a Flask app with ML predictions endpoint
    """
    from flask import Flask, request, jsonify
    
    app = Flask(__name__)
    backend = MLBackend(rf_model_path, et_model_path)
    
    @app.route('/predict', methods=['POST'])
    def predict():
        """
        Prediction endpoint
        
        Expected JSON input:
        {
            "model": "et",  // "rf", "et", or "ensemble"
            "features": [[...], [...], ...]
        }
        """
        try:
            data = request.json
            X = np.array(data['features'])
            model_type = data.get('model', 'et')
            
            if model_type == 'rf':
                preds, probs = backend.predict_rf(X, return_probabilities=True)
            elif model_type == 'et':
                preds, probs = backend.predict_et(X, return_probabilities=True)
            elif model_type == 'ensemble':
                preds, probs = backend.predict_ensemble(X, return_probabilities=True)
            else:
                return jsonify({"error": "Invalid model type"}), 400
            
            return jsonify({
                "predictions": preds.tolist(),
                "probabilities": probs.tolist(),
                "model": model_type
            })
        
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    
    @app.route('/info', methods=['GET'])
    def info():
        """Get model information"""
        return jsonify(backend.get_model_info())
    
    return app


if __name__ == "__main__":
    # Example usage
    print("ML Backend loaded and ready to use!")
    print("\nExample:")
    print("  backend = MLBackend('best_random_forest.pkl', 'best_extra_trees.pkl')")
    print("  predictions = backend.predict_et(X_test)")
    print("  predictions, probs = backend.predict_ensemble(X_test, return_probabilities=True)")
