"""
model_training.py
-----------------
Train and save the TUNED Random Forest sepsis prediction pipeline.
This uses the optimized hyperparameters from RandomizedSearchCV.
Usage: python model_training.py (from app folder)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import sys
import os
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix, classification_report
)


class SepsisRFTrainer:
    """
    Complete pipeline for training tuned Random Forest sepsis prediction model
    """
    
    def __init__(self, data_path=None, verbose=True):
        """
        Initialize trainer
        
        Args:
            data_path: Path to the CSV dataset (auto-detected if None)
            verbose: Print training progress
        """
        self.data_path = data_path
        self.verbose = verbose
        self.df = None
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.model = None
        self.numeric_cols = None
        self.categorical_cols = None
        self.metrics = {}
        
        # Auto-detect data path if not provided
        if data_path is None:
            self.data_path = self._find_data_file()
    
    def _find_data_file(self):
        """Auto-detect data file location"""
        possible_paths = [
            # From app folder
            os.path.join(os.path.dirname(__file__), "..", "data", "raw", "sepsis_dataset.csv"),
            os.path.join(os.path.dirname(__file__), "..", "data", "raw", "Sepsis_Dataset_by_Stay.csv"),
            # From parent directory
            os.path.join(os.path.dirname(__file__), "data", "raw", "sepsis_dataset.csv"),
            os.path.join(os.path.dirname(__file__), "data", "raw", "Sepsis_Dataset_by_Stay.csv"),
            # Current directory
            "sepsis_dataset.csv",
            "Sepsis_Dataset_by_Stay.csv",
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                self._log(f"Found data file: {path}")
                return path
        
        return None
    
    def _log(self, msg, level="info"):
        """Print log messages"""
        if self.verbose:
            if level == "error":
                print(f"[ERROR] {msg}")
            elif level == "warning":
                print(f"[WARNING] {msg}")
            else:
                print(msg)
    
    def load_data(self):
        """Load and validate dataset"""
        try:
            if self.data_path is None:
                raise FileNotFoundError("Data file not found in any expected location")
            
            if not os.path.exists(self.data_path):
                raise FileNotFoundError(f"Dataset not found: {self.data_path}")
            
            self.df = pd.read_csv(self.data_path)
            self._log(f"✓ Dataset loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
            return True
        except Exception as e:
            self._log(f"✗ Error loading data: {e}", "error")
            return False
    
    def preprocess_data(self):
        """Select features and handle missing values"""
        try:
            selected_cols = [
                "age", "gender", "admission_type", "admission_location", "icu_type",
                "hr_mean", "map_mean", "rr_mean", "spo2_mean", "lactate_mean",
                "creatinine_mean", "wbc_mean", "platelets_min", "bilirubin_max", "sepsis_label"
            ]
            
            # Check if all columns exist
            missing_cols = [col for col in selected_cols if col not in self.df.columns]
            if missing_cols:
                raise ValueError(f"Missing columns in dataset: {missing_cols}")
            
            self.data = self.df[selected_cols].copy()
            
            # Create missing value indicators for high-missing columns
            for col in ["lactate_mean", "bilirubin_max"]:
                self.data[col + "_missing"] = self.data[col].isna().astype(int)
            
            self._log(f"✓ Data preprocessed: {self.data.shape[0]} rows, {self.data.shape[1]} columns")
            return True
        except Exception as e:
            self._log(f"✗ Error preprocessing data: {e}", "error")
            return False
    
    def split_data(self, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        try:
            X = self.data.drop(columns=["sepsis_label"])
            y = self.data["sepsis_label"]
            
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )
            
            self.numeric_cols = self.X_train.select_dtypes(include=[np.number]).columns.tolist()
            self.categorical_cols = self.X_train.select_dtypes(exclude=[np.number]).columns.tolist()
            
            self._log(f"✓ Data split: {len(self.X_train)} train, {len(self.X_test)} test")
            self._log(f"  Numeric features: {len(self.numeric_cols)}")
            self._log(f"  Categorical features: {len(self.categorical_cols)}")
            self._log(f"  Class distribution (train): {self.y_train.value_counts().to_dict()}")
            return True
        except Exception as e:
            self._log(f"✗ Error splitting data: {e}", "error")
            return False
    
    def build_pipeline(self, rf_params=None):
        """Build preprocessing and tuned Random Forest pipeline"""
        try:
            # Optimized Random Forest hyperparameters from RandomizedSearchCV
            if rf_params is None:
                rf_params = {
                    "n_estimators": 300,      # Tuned
                    "max_depth": 20,          # Tuned
                    "min_samples_split": 5,   # Tuned
                    "min_samples_leaf": 2,    # Tuned
                    "max_features": "sqrt",   # Tuned
                    "random_state": 42,
                    "n_jobs": -1,
                    "class_weight": "balanced"  # Handle class imbalance
                }
            
            # Preprocessing pipeline
            preprocessor = ColumnTransformer([
                ("num", Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]), self.numeric_cols),
                ("cat", Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
                ]), self.categorical_cols)
            ])
            
            # Full pipeline with tuned Random Forest
            self.model = Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", RandomForestClassifier(**rf_params))
            ])
            
            self._log("✓ Pipeline built with tuned Random Forest")
            self._log(f"  RF Hyperparameters: {rf_params}")
            return True
        except Exception as e:
            self._log(f"✗ Error building pipeline: {e}", "error")
            return False
    
    def train(self):
        """Train the model"""
        try:
            self._log("\n🔄 Training tuned Random Forest model...")
            self.model.fit(self.X_train, self.y_train)
            self._log("✓ Model trained successfully")
            return True
        except Exception as e:
            self._log(f"✗ Error training model: {e}", "error")
            return False
    
    def evaluate(self):
        """Evaluate model performance"""
        try:
            y_pred = self.model.predict(self.X_test)
            y_prob = self.model.predict_proba(self.X_test)[:, 1]
            
            self.metrics = {
                "accuracy": accuracy_score(self.y_test, y_pred),
                "precision": precision_score(self.y_test, y_pred),
                "recall": recall_score(self.y_test, y_pred),
                "f1": f1_score(self.y_test, y_pred),
                "roc_auc": roc_auc_score(self.y_test, y_prob)
            }
            
            self._log("\n" + "="*60)
            self._log("TUNED RANDOM FOREST - TEST SET PERFORMANCE")
            self._log("="*60)
            self._log(f"Accuracy : {self.metrics['accuracy']:.4f}")
            self._log(f"Precision: {self.metrics['precision']:.4f}")
            self._log(f"Recall   : {self.metrics['recall']:.4f}")
            self._log(f"F1 Score : {self.metrics['f1']:.4f}")
            self._log(f"ROC-AUC  : {self.metrics['roc_auc']:.4f}")
            self._log("="*60)
            
            # Confusion matrix and classification report
            cm = confusion_matrix(self.y_test, y_pred)
            self._log(f"\nConfusion Matrix:")
            self._log(f"{cm}")
            self._log(f"\nClassification Report:")
            self._log(classification_report(self.y_test, y_pred))
            
            return True
        except Exception as e:
            self._log(f"✗ Error evaluating model: {e}", "error")
            return False
    
    def get_feature_importance(self, top_n=10):
        """Get top N most important features"""
        try:
            # Extract feature importance from the classifier
            classifier = self.model.named_steps['classifier']
            importances = classifier.feature_importances_
            
            # Get feature names from preprocessor
            preprocessor = self.model.named_steps['preprocessor']
            
            # Get feature names after preprocessing
            feature_names = []
            
            # Numeric features
            feature_names.extend(self.numeric_cols)
            
            # Categorical features (after one-hot encoding)
            cat_encoder = preprocessor.named_transformers_['cat'].named_steps['encoder']
            cat_feature_names = cat_encoder.get_feature_names_out(self.categorical_cols)
            feature_names.extend(cat_feature_names)
            
            # Create importance dataframe
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            self._log(f"\n📊 Top {top_n} Feature Importances:")
            self._log(importance_df.head(top_n).to_string(index=False))
            
            return importance_df
        except Exception as e:
            self._log(f"⚠ Could not extract feature importance: {e}", "warning")
            return None
    
    def save_model(self, output_path="sepsis_model_rf.pkl"):
        """Save trained model and metadata"""
        try:
            # Create output directory if it doesn't exist
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            
            # Package model with metadata
            model_package = {
                "model": self.model,
                "numeric_cols": self.numeric_cols,
                "categorical_cols": self.categorical_cols,
                "metrics": self.metrics,
                "training_date": datetime.now().isoformat(),
                "data_shape": self.data.shape,
                "test_size": len(self.X_test),
                "model_type": "Random Forest (Tuned)"
            }
            
            joblib.dump(model_package, output_path)
            file_size = os.path.getsize(output_path) / (1024*1024)  # MB
            self._log(f"✓ Model saved: {output_path} ({file_size:.2f} MB)")
            return True
        except Exception as e:
            self._log(f"✗ Error saving model: {e}", "error")
            return False
    
    def run_full_pipeline(self):
        """Run complete training pipeline"""
        self._log("\n" + "="*60)
        self._log("SEPSIS PREDICTION - TUNED RANDOM FOREST TRAINING")
        self._log("="*60)
        
        steps = [
            ("Loading data", self.load_data),
            ("Preprocessing", self.preprocess_data),
            ("Splitting data", self.split_data),
            ("Building pipeline", self.build_pipeline),
            ("Training model", self.train),
            ("Evaluating", self.evaluate)
        ]
        
        for step_name, step_func in steps:
            self._log(f"\n[{step_name}]")
            if not step_func():
                self._log(f"❌ Pipeline failed at: {step_name}", "error")
                return False
        
        # Get feature importance
        self.get_feature_importance()
        
        # Save model
        if not self.save_model():
            self._log("❌ Failed to save model", "error")
            return False
        
        self._log("\n" + "="*60)
        self._log("✅ TRAINING COMPLETE - Model ready for deployment!")
        self._log("="*60)
        return True


if __name__ == "__main__":
    # Run the training pipeline
    trainer = SepsisRFTrainer(verbose=True)
    success = trainer.run_full_pipeline()
    
    if success:
        print("\n🚀 Model is ready to use!")
        print("   Run: python app.py")
        sys.exit(0)
    else:
        print("\n❌ Training failed")
        sys.exit(1)
