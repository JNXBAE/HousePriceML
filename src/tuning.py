"""
Hyperparameter Tuning Module
Implements RandomizedSearchCV for XGBoost, LightGBM, and CatBoost
"""

import numpy as np
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from scipy.stats import uniform, randint
from typing import Dict, Any, Optional, Tuple
import warnings


class HyperparameterTuner:
    """Handles hyperparameter tuning for gradient boosting models"""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.best_params = {}
        self.cv_results = {}
        self.best_estimators = {}
        
    def get_xgboost_param_distributions(self) -> Dict[str, Any]:
        """Get parameter distributions for XGBoost tuning"""
        return {
            'model__n_estimators': randint(50, 300),
            'model__max_depth': randint(3, 10),
            'model__learning_rate': uniform(0.01, 0.29),
            'model__subsample': uniform(0.6, 0.4),
            'model__colsample_bytree': uniform(0.6, 0.4),
            'model__min_child_weight': randint(1, 10),
            'model__reg_alpha': uniform(0, 1),
            'model__reg_lambda': uniform(0, 2)
        }
    
    def get_lightgbm_param_distributions(self) -> Dict[str, Any]:
        """Get parameter distributions for LightGBM tuning"""
        return {
            'model__n_estimators': randint(50, 300),
            'model__max_depth': randint(3, 15),
            'model__learning_rate': uniform(0.01, 0.29),
            'model__num_leaves': randint(20, 100),
            'model__subsample': uniform(0.6, 0.4),
            'model__colsample_bytree': uniform(0.6, 0.4),
            'model__min_child_samples': randint(5, 50),
            'model__reg_alpha': uniform(0, 1),
            'model__reg_lambda': uniform(0, 1)
        }
    
    def get_catboost_param_distributions(self) -> Dict[str, Any]:
        """Get parameter distributions for CatBoost tuning"""
        return {
            'model__iterations': randint(50, 300),
            'model__depth': randint(4, 10),
            'model__learning_rate': uniform(0.01, 0.29),
            'model__l2_leaf_reg': uniform(1, 9)
        }
    
    def tune_model(
        self, 
        pipeline: Pipeline, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        model_name: str,
        n_iter: int = 20,
        cv: int = 3,
        scoring: str = 'neg_root_mean_squared_error',
        n_jobs: int = -1
    ) -> Tuple[Pipeline, Dict[str, Any], float]:
        """
        Tune hyperparameters using RandomizedSearchCV
        
        Args:
            pipeline: sklearn Pipeline with preprocessor and model
            X_train: Training features
            y_train: Training target
            model_name: Name of the model ('XGBoost', 'LightGBM', 'CatBoost')
            n_iter: Number of parameter settings sampled
            cv: Number of cross-validation folds
            scoring: Scoring metric for optimization
            n_jobs: Number of parallel jobs
            
        Returns:
            Tuple of (best_pipeline, best_params, best_score)
        """
        if model_name == 'XGBoost':
            param_distributions = self.get_xgboost_param_distributions()
        elif model_name == 'LightGBM':
            param_distributions = self.get_lightgbm_param_distributions()
        elif model_name == 'CatBoost':
            param_distributions = self.get_catboost_param_distributions()
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            random_search = RandomizedSearchCV(
                pipeline,
                param_distributions=param_distributions,
                n_iter=n_iter,
                cv=cv,
                scoring=scoring,
                random_state=self.random_state,
                n_jobs=n_jobs,
                verbose=0,
                return_train_score=True
            )
            
            random_search.fit(X_train, y_train)
        
        self.best_params[model_name] = random_search.best_params_
        self.best_estimators[model_name] = random_search.best_estimator_
        self.cv_results[model_name] = {
            'best_score': -random_search.best_score_,
            'cv_results': random_search.cv_results_
        }
        
        return random_search.best_estimator_, random_search.best_params_, -random_search.best_score_
    
    def tune_all_models(
        self, 
        pipelines: Dict[str, Pipeline],
        X_train: np.ndarray,
        y_train: np.ndarray,
        n_iter: int = 20,
        cv: int = 3,
        progress_callback: Optional[callable] = None
    ) -> Dict[str, Dict[str, Any]]:
        """
        Tune all models and return results
        
        Args:
            pipelines: Dictionary of model name -> pipeline
            X_train: Training features
            y_train: Training target
            n_iter: Number of iterations for RandomizedSearchCV
            cv: Number of CV folds
            progress_callback: Optional callback function for progress updates
            
        Returns:
            Dictionary with tuning results for each model
        """
        results = {}
        
        for i, (model_name, pipeline) in enumerate(pipelines.items()):
            if progress_callback:
                progress_callback(f"Tuning {model_name}...", (i + 1) / len(pipelines))
            
            best_estimator, best_params, best_score = self.tune_model(
                pipeline, X_train, y_train, model_name, n_iter, cv
            )
            
            results[model_name] = {
                'best_estimator': best_estimator,
                'best_params': best_params,
                'cv_rmse': best_score
            }
        
        return results
    
    def get_tuning_summary(self) -> Dict[str, Any]:
        """Get summary of tuning results"""
        summary = {}
        
        for model_name in self.best_params:
            cleaned_params = {
                k.replace('model__', ''): v 
                for k, v in self.best_params[model_name].items()
            }
            
            summary[model_name] = {
                'best_params': cleaned_params,
                'cv_rmse': self.cv_results[model_name]['best_score']
            }
        
        return summary
    
    def compare_cv_scores(self) -> Dict[str, float]:
        """Compare cross-validation scores across models"""
        scores = {}
        for model_name, results in self.cv_results.items():
            scores[model_name] = results['best_score']
        return scores
