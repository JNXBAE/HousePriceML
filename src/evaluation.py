"""
Model Evaluation Module
Computes metrics and compares model performance
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from typing import Dict, Any, List, Tuple, Optional


class ModelEvaluator:
    """Evaluates and compares ML model performance"""
    
    def __init__(self):
        self.evaluation_results = {}
        self.predictions = {}
        
    def calculate_metrics(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate regression metrics
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary with RMSE, MAE, R², and MAPE
        """
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        mask = y_true != 0
        if mask.sum() > 0:
            mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        else:
            mape = np.nan
        
        return {
            'RMSE': round(rmse, 2),
            'MAE': round(mae, 2),
            'R²': round(r2, 4),
            'MAPE (%)': round(mape, 2)
        }
    
    def evaluate_model(
        self, 
        model: Pipeline, 
        X_test: np.ndarray, 
        y_test: np.ndarray,
        model_name: str
    ) -> Dict[str, Any]:
        """
        Evaluate a single model on test data
        
        Args:
            model: Trained pipeline/model
            X_test: Test features
            y_test: Test target
            model_name: Name of the model
            
        Returns:
            Dictionary with predictions and metrics
        """
        y_pred = model.predict(X_test)
        metrics = self.calculate_metrics(y_test, y_pred)
        
        self.predictions[model_name] = y_pred
        self.evaluation_results[model_name] = {
            'metrics': metrics,
            'y_true': y_test,
            'y_pred': y_pred
        }
        
        return {
            'model_name': model_name,
            'metrics': metrics,
            'predictions': y_pred
        }
    
    def evaluate_all_models(
        self, 
        models: Dict[str, Pipeline], 
        X_test: np.ndarray, 
        y_test: np.ndarray
    ) -> pd.DataFrame:
        """
        Evaluate all models and create comparison table
        
        Args:
            models: Dictionary of model name -> trained pipeline
            X_test: Test features
            y_test: Test target
            
        Returns:
            DataFrame with comparison metrics
        """
        results = []
        
        for model_name, model in models.items():
            eval_result = self.evaluate_model(model, X_test, y_test, model_name)
            results.append({
                'Model': model_name,
                **eval_result['metrics']
            })
        
        comparison_df = pd.DataFrame(results)
        
        comparison_df['Rank'] = comparison_df['RMSE'].rank().astype(int)
        comparison_df = comparison_df.sort_values('Rank')
        
        return comparison_df
    
    def get_best_model(
        self, 
        comparison_df: pd.DataFrame, 
        metric: str = 'RMSE'
    ) -> Tuple[str, Dict[str, float]]:
        """
        Identify the best performing model
        
        Args:
            comparison_df: DataFrame with model comparisons
            metric: Metric to use for comparison (default RMSE - lower is better)
            
        Returns:
            Tuple of (best_model_name, metrics_dict)
        """
        if metric in ['RMSE', 'MAE', 'MAPE (%)']:
            best_idx = comparison_df[metric].idxmin()
        else:
            best_idx = comparison_df[metric].idxmax()
        
        best_row = comparison_df.loc[best_idx]
        best_model = best_row['Model']
        metrics = {col: best_row[col] for col in comparison_df.columns if col not in ['Model', 'Rank']}
        
        return best_model, metrics
    
    def get_residuals(self, model_name: str) -> Optional[np.ndarray]:
        """Calculate residuals for a model"""
        if model_name not in self.evaluation_results:
            return None
        
        result = self.evaluation_results[model_name]
        return result['y_true'] - result['y_pred']
    
    def get_residual_analysis(self, model_name: str) -> Dict[str, float]:
        """Get residual statistics for a model"""
        residuals = self.get_residuals(model_name)
        if residuals is None:
            return {}
        
        return {
            'mean': round(np.mean(residuals), 2),
            'std': round(np.std(residuals), 2),
            'min': round(np.min(residuals), 2),
            'max': round(np.max(residuals), 2),
            'median': round(np.median(residuals), 2)
        }
    
    def create_detailed_comparison(self) -> Dict[str, Any]:
        """Create detailed comparison of all evaluated models"""
        if not self.evaluation_results:
            return {}
        
        comparison = {}
        
        for model_name, results in self.evaluation_results.items():
            residuals = self.get_residuals(model_name)
            
            comparison[model_name] = {
                'metrics': results['metrics'],
                'residual_analysis': self.get_residual_analysis(model_name),
                'prediction_stats': {
                    'mean': round(np.mean(results['y_pred']), 2),
                    'std': round(np.std(results['y_pred']), 2),
                    'min': round(np.min(results['y_pred']), 2),
                    'max': round(np.max(results['y_pred']), 2)
                }
            }
        
        return comparison
    
    def get_feature_importance(
        self, 
        model: Pipeline, 
        feature_names: List[str],
        model_name: str
    ) -> pd.DataFrame:
        """
        Extract feature importance from model
        
        Args:
            model: Trained pipeline
            feature_names: List of feature names
            model_name: Name of the model
            
        Returns:
            DataFrame with feature importances
        """
        try:
            if hasattr(model, 'named_steps'):
                estimator = model.named_steps['model']
            else:
                estimator = model
            
            if hasattr(estimator, 'feature_importances_'):
                importances = estimator.feature_importances_
            else:
                return pd.DataFrame()
            
            try:
                preprocessor = model.named_steps['preprocessor']
                transformed_names = preprocessor.get_feature_names_out().tolist()
            except:
                if len(feature_names) == len(importances):
                    transformed_names = feature_names
                else:
                    transformed_names = [f'feature_{i}' for i in range(len(importances))]
            
            importance_df = pd.DataFrame({
                'Feature': transformed_names[:len(importances)],
                'Importance': importances
            })
            
            importance_df = importance_df.sort_values('Importance', ascending=False)
            importance_df['Model'] = model_name
            
            return importance_df
            
        except Exception as e:
            print(f"Error extracting feature importance for {model_name}: {e}")
            return pd.DataFrame()
