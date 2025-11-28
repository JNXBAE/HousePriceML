"""
Model Export Module
Handles model saving, loading, and prediction endpoints
"""

import joblib
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import os
import io


class ModelExporter:
    """Handles model export and persistence"""
    
    def __init__(self, export_dir: str = "exported_models"):
        self.export_dir = export_dir
        self.exported_models = {}
        
    def _ensure_export_dir(self):
        """Create export directory if it doesn't exist"""
        if not os.path.exists(self.export_dir):
            os.makedirs(self.export_dir)
    
    def export_model(
        self,
        model: Pipeline,
        model_name: str,
        metrics: Optional[Dict[str, float]] = None,
        feature_names: Optional[List[str]] = None
    ) -> str:
        """
        Export a trained model to disk
        
        Returns:
            Path to the exported model file
        """
        self._ensure_export_dir()
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{model_name}_{timestamp}.joblib"
        filepath = os.path.join(self.export_dir, filename)
        
        export_data = {
            'model': model,
            'model_name': model_name,
            'export_timestamp': timestamp,
            'metrics': metrics or {},
            'feature_names': feature_names or []
        }
        
        joblib.dump(export_data, filepath)
        self.exported_models[model_name] = filepath
        
        return filepath
    
    def export_model_to_bytes(
        self,
        model: Pipeline,
        model_name: str,
        metrics: Optional[Dict[str, float]] = None,
        feature_names: Optional[List[str]] = None
    ) -> bytes:
        """
        Export a trained model to bytes (for download)
        
        Returns:
            Model serialized as bytes
        """
        export_data = {
            'model': model,
            'model_name': model_name,
            'export_timestamp': datetime.now().strftime("%Y%m%d_%H%M%S"),
            'metrics': metrics or {},
            'feature_names': feature_names or []
        }
        
        buffer = io.BytesIO()
        joblib.dump(export_data, buffer)
        buffer.seek(0)
        
        return buffer.getvalue()
    
    def load_model(self, filepath: str) -> Tuple[Pipeline, Dict[str, Any]]:
        """
        Load a previously exported model
        
        Returns:
            Tuple of (model, metadata)
        """
        export_data = joblib.load(filepath)
        
        model = export_data['model']
        metadata = {
            'model_name': export_data['model_name'],
            'export_timestamp': export_data['export_timestamp'],
            'metrics': export_data['metrics'],
            'feature_names': export_data['feature_names']
        }
        
        return model, metadata
    
    def export_all_models(
        self,
        models: Dict[str, Pipeline],
        metrics: Optional[Dict[str, Dict[str, float]]] = None,
        feature_names: Optional[List[str]] = None
    ) -> Dict[str, str]:
        """
        Export all models to disk
        
        Returns:
            Dictionary of model_name -> filepath
        """
        filepaths = {}
        
        for model_name, model in models.items():
            model_metrics = metrics.get(model_name) if metrics else None
            filepath = self.export_model(model, model_name, model_metrics, feature_names)
            filepaths[model_name] = filepath
        
        return filepaths
    
    def list_exported_models(self) -> List[Dict[str, Any]]:
        """List all exported models"""
        self._ensure_export_dir()
        
        models = []
        for filename in os.listdir(self.export_dir):
            if filename.endswith('.joblib'):
                filepath = os.path.join(self.export_dir, filename)
                try:
                    _, metadata = self.load_model(filepath)
                    models.append({
                        'filename': filename,
                        'filepath': filepath,
                        **metadata
                    })
                except:
                    pass
        
        return models


class PredictionService:
    """Service for making predictions with trained models"""
    
    def __init__(self):
        self.loaded_models = {}
        self.feature_names = []
        
    def load_model(self, model: Pipeline, model_name: str, feature_names: List[str] = None):
        """Load a model for predictions"""
        self.loaded_models[model_name] = model
        if feature_names:
            self.feature_names = feature_names
    
    def predict(
        self,
        model_name: str,
        input_data: pd.DataFrame
    ) -> np.ndarray:
        """
        Make predictions using a loaded model
        
        Args:
            model_name: Name of the model to use
            input_data: DataFrame with features
            
        Returns:
            Array of predictions
        """
        if model_name not in self.loaded_models:
            raise ValueError(f"Model '{model_name}' not loaded")
        
        model = self.loaded_models[model_name]
        return model.predict(input_data)
    
    def predict_all(
        self,
        input_data: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        """
        Make predictions using all loaded models
        
        Returns:
            Dictionary of model_name -> predictions
        """
        return {
            name: model.predict(input_data)
            for name, model in self.loaded_models.items()
        }
    
    def predict_single(
        self,
        model_name: str,
        input_dict: Dict[str, Any]
    ) -> float:
        """
        Make a single prediction from dictionary input
        
        Args:
            model_name: Name of the model
            input_dict: Dictionary of feature values
            
        Returns:
            Single prediction value
        """
        input_df = pd.DataFrame([input_dict])
        predictions = self.predict(model_name, input_df)
        return float(predictions[0])
    
    def get_prediction_with_confidence(
        self,
        input_data: pd.DataFrame,
        confidence_method: str = 'std'
    ) -> Dict[str, Any]:
        """
        Get predictions with confidence intervals using multiple models
        
        Args:
            input_data: Input features
            confidence_method: 'std' for standard deviation based
            
        Returns:
            Dictionary with mean prediction and confidence interval
        """
        all_predictions = self.predict_all(input_data)
        
        if len(all_predictions) == 0:
            raise ValueError("No models loaded")
        
        predictions_array = np.array(list(all_predictions.values()))
        
        mean_pred = np.mean(predictions_array, axis=0)
        std_pred = np.std(predictions_array, axis=0)
        
        return {
            'mean_prediction': mean_pred,
            'std': std_pred,
            'lower_bound': mean_pred - 2 * std_pred,
            'upper_bound': mean_pred + 2 * std_pred,
            'individual_predictions': all_predictions
        }


class PermutationImportance:
    """Calculate permutation-based feature importance"""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.importance_results = {}
        
    def calculate_importance(
        self,
        model: Pipeline,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: List[str],
        n_repeats: int = 10
    ) -> pd.DataFrame:
        """
        Calculate permutation importance for features
        
        Args:
            model: Trained model/pipeline
            X_test: Test features
            y_test: Test target
            feature_names: Names of features
            n_repeats: Number of permutation repeats
            
        Returns:
            DataFrame with feature importances
        """
        from sklearn.inspection import permutation_importance
        
        result = permutation_importance(
            model, X_test, y_test,
            n_repeats=n_repeats,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        importance_df = pd.DataFrame({
            'Feature': feature_names[:len(result.importances_mean)] if len(feature_names) >= len(result.importances_mean) else [f'feature_{i}' for i in range(len(result.importances_mean))],
            'Importance_Mean': result.importances_mean,
            'Importance_Std': result.importances_std
        })
        
        importance_df = importance_df.sort_values('Importance_Mean', ascending=False)
        
        return importance_df
    
    def calculate_all_models_importance(
        self,
        models: Dict[str, Pipeline],
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: List[str],
        n_repeats: int = 10,
        progress_callback: Optional[callable] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Calculate permutation importance for all models
        """
        results = {}
        
        for i, (model_name, model) in enumerate(models.items()):
            if progress_callback:
                progress_callback(f"Calculating importance for {model_name}...", (i + 1) / len(models))
            
            importance_df = self.calculate_importance(
                model, X_test, y_test, feature_names, n_repeats
            )
            importance_df['Model'] = model_name
            results[model_name] = importance_df
            self.importance_results[model_name] = importance_df
        
        return results
    
    def get_aggregated_importance(self) -> pd.DataFrame:
        """
        Get aggregated importance across all models
        """
        if not self.importance_results:
            return pd.DataFrame()
        
        all_dfs = []
        for model_name, df in self.importance_results.items():
            df_copy = df.copy()
            all_dfs.append(df_copy)
        
        combined = pd.concat(all_dfs, ignore_index=True)
        
        aggregated = combined.groupby('Feature').agg({
            'Importance_Mean': ['mean', 'std'],
            'Importance_Std': 'mean'
        }).round(4)
        
        aggregated.columns = ['Avg_Importance', 'Importance_Variance', 'Avg_Std']
        aggregated = aggregated.reset_index()
        aggregated = aggregated.sort_values('Avg_Importance', ascending=False)
        
        return aggregated
