"""
Model Factory Module
Creates and configures XGBoost, LightGBM, and CatBoost models with pipelines
"""

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from typing import Dict, Any, Optional, List
import pandas as pd


class ModelFactory:
    """Factory class for creating ML models with preprocessing pipelines"""
    
    AVAILABLE_MODELS = ['XGBoost', 'LightGBM', 'CatBoost']
    
    def __init__(self):
        self.models = {}
        self.pipelines = {}
        
    def create_xgboost(self, params: Optional[Dict[str, Any]] = None) -> XGBRegressor:
        """
        Create XGBoost regressor with default or custom parameters
        
        Args:
            params: Optional custom parameters
            
        Returns:
            Configured XGBRegressor
        """
        default_params = {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 1,
            'reg_alpha': 0,
            'reg_lambda': 1,
            'random_state': 42,
            'n_jobs': -1
        }
        
        if params:
            default_params.update(params)
        
        model = XGBRegressor(**default_params)
        self.models['XGBoost'] = model
        return model
    
    def create_lightgbm(self, params: Optional[Dict[str, Any]] = None) -> LGBMRegressor:
        """
        Create LightGBM regressor with default or custom parameters
        
        Args:
            params: Optional custom parameters
            
        Returns:
            Configured LGBMRegressor
        """
        default_params = {
            'n_estimators': 100,
            'max_depth': -1,
            'learning_rate': 0.1,
            'num_leaves': 31,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_samples': 20,
            'reg_alpha': 0,
            'reg_lambda': 0,
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1
        }
        
        if params:
            default_params.update(params)
        
        model = LGBMRegressor(**default_params)
        self.models['LightGBM'] = model
        return model
    
    def create_catboost(self, params: Optional[Dict[str, Any]] = None) -> CatBoostRegressor:
        """
        Create CatBoost regressor with default or custom parameters
        
        Args:
            params: Optional custom parameters
            
        Returns:
            Configured CatBoostRegressor
        """
        default_params = {
            'iterations': 100,
            'depth': 6,
            'learning_rate': 0.1,
            'l2_leaf_reg': 3,
            'random_seed': 42,
            'verbose': 0,
            'thread_count': -1
        }
        
        if params:
            default_params.update(params)
        
        model = CatBoostRegressor(**default_params)
        self.models['CatBoost'] = model
        return model
    
    def create_preprocessing_pipeline(
        self, 
        numeric_features: List[str], 
        categorical_features: List[str]
    ) -> ColumnTransformer:
        """
        Create preprocessing pipeline for features
        
        Args:
            numeric_features: List of numeric column names
            categorical_features: List of categorical column names
            
        Returns:
            ColumnTransformer for preprocessing
        """
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        transformers = []
        if numeric_features:
            transformers.append(('num', numeric_transformer, numeric_features))
        if categorical_features:
            transformers.append(('cat', categorical_transformer, categorical_features))
        
        return ColumnTransformer(
            transformers=transformers,
            remainder='passthrough'
        )
    
    def create_full_pipeline(
        self, 
        model_name: str, 
        numeric_features: List[str], 
        categorical_features: List[str],
        model_params: Optional[Dict[str, Any]] = None
    ) -> Pipeline:
        """
        Create complete pipeline with preprocessing and model
        
        Args:
            model_name: Name of the model ('XGBoost', 'LightGBM', 'CatBoost')
            numeric_features: List of numeric feature names
            categorical_features: List of categorical feature names
            model_params: Optional model parameters
            
        Returns:
            Complete sklearn Pipeline
        """
        preprocessor = self.create_preprocessing_pipeline(
            numeric_features, 
            categorical_features
        )
        
        if model_name == 'XGBoost':
            model = self.create_xgboost(model_params)
        elif model_name == 'LightGBM':
            model = self.create_lightgbm(model_params)
        elif model_name == 'CatBoost':
            model = self.create_catboost(model_params)
        else:
            raise ValueError(f"Unknown model: {model_name}. Choose from {self.AVAILABLE_MODELS}")
        
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', model)
        ])
        
        self.pipelines[model_name] = pipeline
        return pipeline
    
    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """Get information about a specific model"""
        info = {
            'XGBoost': {
                'full_name': 'Extreme Gradient Boosting',
                'description': 'Optimized distributed gradient boosting library designed for efficiency and scalability',
                'key_features': [
                    'Regularization to prevent overfitting',
                    'Parallel tree boosting',
                    'Handles missing values internally',
                    'Built-in cross-validation'
                ]
            },
            'LightGBM': {
                'full_name': 'Light Gradient Boosting Machine',
                'description': 'Fast, distributed gradient boosting framework based on decision tree algorithms',
                'key_features': [
                    'Leaf-wise tree growth for faster training',
                    'Lower memory usage',
                    'Handles large-scale data efficiently',
                    'Supports categorical features directly'
                ]
            },
            'CatBoost': {
                'full_name': 'Categorical Boosting',
                'description': 'Gradient boosting on decision trees with native categorical feature support',
                'key_features': [
                    'Built-in categorical feature handling',
                    'Ordered boosting to reduce overfitting',
                    'Symmetric trees for faster prediction',
                    'GPU training support'
                ]
            }
        }
        
        return info.get(model_name, {})
    
    def get_default_params(self, model_name: str) -> Dict[str, Any]:
        """Get default parameters for a model"""
        defaults = {
            'XGBoost': {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'min_child_weight': 1
            },
            'LightGBM': {
                'n_estimators': 100,
                'max_depth': -1,
                'learning_rate': 0.1,
                'num_leaves': 31,
                'subsample': 0.8,
                'colsample_bytree': 0.8
            },
            'CatBoost': {
                'iterations': 100,
                'depth': 6,
                'learning_rate': 0.1,
                'l2_leaf_reg': 3
            }
        }
        
        return defaults.get(model_name, {})
