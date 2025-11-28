"""
Ensemble Methods Module
Combines predictions from multiple models for improved performance
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, RegressorMixin
from typing import Dict, List, Optional, Any


class EnsembleRegressor(BaseEstimator, RegressorMixin):
    """Ensemble regressor combining multiple models"""
    
    def __init__(self, models: Dict[str, Pipeline], weights: Optional[Dict[str, float]] = None):
        self.models = models
        self.weights = weights or {name: 1.0 for name in models}
        self._normalize_weights()
    
    def _normalize_weights(self):
        """Normalize weights to sum to 1"""
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items()}
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate weighted average predictions"""
        predictions = []
        
        for model_name, model in self.models.items():
            pred = model.predict(X)
            weight = self.weights.get(model_name, 1.0 / len(self.models))
            predictions.append(pred * weight)
        
        return np.sum(predictions, axis=0)
    
    def predict_individual(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """Get predictions from each individual model"""
        return {name: model.predict(X) for name, model in self.models.items()}


class EnsembleMethods:
    """Factory class for different ensemble strategies"""
    
    METHODS = ['average', 'weighted', 'stacking_avg', 'best_model']
    
    def __init__(self):
        self.ensemble_model = None
        self.method = None
        
    def create_average_ensemble(
        self, 
        models: Dict[str, Pipeline]
    ) -> EnsembleRegressor:
        """
        Create simple average ensemble
        All models contribute equally
        """
        weights = {name: 1.0 for name in models}
        self.ensemble_model = EnsembleRegressor(models, weights)
        self.method = 'average'
        return self.ensemble_model
    
    def create_weighted_ensemble(
        self, 
        models: Dict[str, Pipeline],
        performance_scores: Dict[str, float]
    ) -> EnsembleRegressor:
        """
        Create performance-weighted ensemble
        Models with lower RMSE get higher weights
        """
        max_score = max(performance_scores.values())
        weights = {
            name: (max_score + 1 - score) 
            for name, score in performance_scores.items()
        }
        
        self.ensemble_model = EnsembleRegressor(models, weights)
        self.method = 'weighted'
        return self.ensemble_model
    
    def create_stacking_average_ensemble(
        self, 
        models: Dict[str, Pipeline],
        X_val: np.ndarray,
        y_val: np.ndarray
    ) -> EnsembleRegressor:
        """
        Create stacking ensemble using validation performance
        Weight based on inverse of validation RMSE
        """
        from sklearn.metrics import mean_squared_error
        
        performance = {}
        for name, model in models.items():
            pred = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, pred))
            performance[name] = rmse
        
        return self.create_weighted_ensemble(models, performance)
    
    def get_ensemble_predictions(
        self,
        X: np.ndarray
    ) -> np.ndarray:
        """Get predictions from the ensemble model"""
        if self.ensemble_model is None:
            raise ValueError("No ensemble model created")
        return self.ensemble_model.predict(X)
    
    def get_individual_predictions(
        self,
        X: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Get predictions from each model in the ensemble"""
        if self.ensemble_model is None:
            raise ValueError("No ensemble model created")
        return self.ensemble_model.predict_individual(X)
    
    def compare_ensemble_vs_individual(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> pd.DataFrame:
        """Compare ensemble performance against individual models"""
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        if self.ensemble_model is None:
            raise ValueError("No ensemble model created")
        
        results = []
        
        ensemble_pred = self.ensemble_model.predict(X_test)
        results.append({
            'Model': f'Ensemble ({self.method})',
            'RMSE': round(np.sqrt(mean_squared_error(y_test, ensemble_pred)), 2),
            'MAE': round(mean_absolute_error(y_test, ensemble_pred), 2),
            'R²': round(r2_score(y_test, ensemble_pred), 4)
        })
        
        individual_preds = self.ensemble_model.predict_individual(X_test)
        for model_name, pred in individual_preds.items():
            results.append({
                'Model': model_name,
                'RMSE': round(np.sqrt(mean_squared_error(y_test, pred)), 2),
                'MAE': round(mean_absolute_error(y_test, pred), 2),
                'R²': round(r2_score(y_test, pred), 4)
            })
        
        df = pd.DataFrame(results)
        df['Rank'] = df['RMSE'].rank().astype(int)
        return df.sort_values('Rank')
    
    def get_weights(self) -> Dict[str, float]:
        """Get current ensemble weights"""
        if self.ensemble_model is None:
            return {}
        return self.ensemble_model.weights


class CrossValidator:
    """K-Fold cross-validation for robust performance estimation"""
    
    def __init__(self, n_splits: int = 5, random_state: int = 42):
        self.n_splits = n_splits
        self.random_state = random_state
        self.cv_results = {}
        
    def cross_validate_model(
        self,
        pipeline: Pipeline,
        X: np.ndarray,
        y: np.ndarray,
        model_name: str
    ) -> Dict[str, Any]:
        """
        Perform K-fold cross-validation on a single model
        """
        from sklearn.model_selection import cross_val_score, KFold
        
        kfold = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        
        rmse_scores = -cross_val_score(
            pipeline, X, y, 
            cv=kfold, 
            scoring='neg_root_mean_squared_error',
            n_jobs=-1
        )
        
        mae_scores = -cross_val_score(
            pipeline, X, y,
            cv=kfold,
            scoring='neg_mean_absolute_error',
            n_jobs=-1
        )
        
        r2_scores = cross_val_score(
            pipeline, X, y,
            cv=kfold,
            scoring='r2',
            n_jobs=-1
        )
        
        results = {
            'rmse_scores': rmse_scores,
            'rmse_mean': np.mean(rmse_scores),
            'rmse_std': np.std(rmse_scores),
            'mae_scores': mae_scores,
            'mae_mean': np.mean(mae_scores),
            'mae_std': np.std(mae_scores),
            'r2_scores': r2_scores,
            'r2_mean': np.mean(r2_scores),
            'r2_std': np.std(r2_scores)
        }
        
        self.cv_results[model_name] = results
        return results
    
    def cross_validate_all_models(
        self,
        pipelines: Dict[str, Pipeline],
        X: np.ndarray,
        y: np.ndarray,
        progress_callback: Optional[callable] = None
    ) -> pd.DataFrame:
        """
        Perform K-fold cross-validation on all models
        """
        results_list = []
        
        for i, (model_name, pipeline) in enumerate(pipelines.items()):
            if progress_callback:
                progress_callback(f"Cross-validating {model_name}...", (i + 1) / len(pipelines))
            
            results = self.cross_validate_model(pipeline, X, y, model_name)
            
            results_list.append({
                'Model': model_name,
                'RMSE (mean)': round(results['rmse_mean'], 2),
                'RMSE (std)': round(results['rmse_std'], 2),
                'MAE (mean)': round(results['mae_mean'], 2),
                'MAE (std)': round(results['mae_std'], 2),
                'R² (mean)': round(results['r2_mean'], 4),
                'R² (std)': round(results['r2_std'], 4)
            })
        
        df = pd.DataFrame(results_list)
        df['Rank'] = df['RMSE (mean)'].rank().astype(int)
        return df.sort_values('Rank')
    
    def get_fold_scores(self, model_name: str) -> Dict[str, np.ndarray]:
        """Get scores for each fold for a specific model"""
        if model_name not in self.cv_results:
            return {}
        
        results = self.cv_results[model_name]
        return {
            'RMSE': results['rmse_scores'],
            'MAE': results['mae_scores'],
            'R²': results['r2_scores']
        }
