"""
Data Preprocessing Module
Handles feature engineering, missing value imputation, and encoding
"""

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Optional


class DataPreprocessor:
    """Handles all data preprocessing tasks"""
    
    def __init__(self):
        self.preprocessor = None
        self.numeric_features = []
        self.categorical_features = []
        self.feature_names_out = []
        
    def identify_feature_types(self, X: pd.DataFrame) -> Tuple[List[str], List[str]]:
        """
        Automatically identify numeric and categorical features
        
        Args:
            X: Input DataFrame
            
        Returns:
            Tuple of (numeric_features, categorical_features)
        """
        self.numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        return self.numeric_features, self.categorical_features
    
    def create_feature_engineering_pipeline(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply feature engineering transformations
        
        Args:
            X: Input DataFrame
            
        Returns:
            DataFrame with engineered features
        """
        X_eng = X.copy()
        
        if 'SquareFeet' in X.columns and 'Bedrooms' in X.columns:
            X_eng['SqFtPerBedroom'] = X_eng['SquareFeet'] / (X_eng['Bedrooms'] + 1)
        
        if 'Bathrooms' in X.columns and 'Bedrooms' in X.columns:
            X_eng['BathBedroomRatio'] = X_eng['Bathrooms'] / (X_eng['Bedrooms'] + 1)
        
        if 'SquareFeet' in X.columns and 'LotSize' in X.columns:
            X_eng['LotUtilization'] = X_eng['SquareFeet'] / X_eng['LotSize']
        
        if 'Age' in X.columns:
            X_eng['AgeCategory'] = pd.cut(
                X_eng['Age'].fillna(X_eng['Age'].median()),
                bins=[0, 5, 15, 30, 50, 100],
                labels=['New', 'Recent', 'Established', 'Mature', 'Historic']
            ).astype(str)
        
        if 'SchoolRating' in X.columns and 'CrimeRate' in X.columns:
            X_eng['NeighborhoodScore'] = (
                X_eng['SchoolRating'].fillna(X_eng['SchoolRating'].median()) - 
                X_eng['CrimeRate'].fillna(X_eng['CrimeRate'].median())
            )
        
        return X_eng
    
    def create_preprocessor(self, X: pd.DataFrame, use_ordinal_for_catboost: bool = False) -> ColumnTransformer:
        """
        Create preprocessing pipeline with imputation and encoding
        
        Args:
            X: Input DataFrame for fitting
            use_ordinal_for_catboost: If True, use ordinal encoding (better for CatBoost)
            
        Returns:
            ColumnTransformer preprocessor
        """
        self.identify_feature_types(X)
        
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        if use_ordinal_for_catboost:
            categorical_transformer = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
                ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
            ])
        else:
            categorical_transformer = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
                ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ])
        
        transformers = []
        if self.numeric_features:
            transformers.append(('num', numeric_transformer, self.numeric_features))
        if self.categorical_features:
            transformers.append(('cat', categorical_transformer, self.categorical_features))
        
        self.preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder='passthrough'
        )
        
        return self.preprocessor
    
    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Fit preprocessor and transform data
        
        Args:
            X: Input DataFrame
            
        Returns:
            Transformed numpy array
        """
        if self.preprocessor is None:
            self.create_preprocessor(X)
        
        X_transformed = self.preprocessor.fit_transform(X)
        self._extract_feature_names()
        
        return X_transformed
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform data using fitted preprocessor
        
        Args:
            X: Input DataFrame
            
        Returns:
            Transformed numpy array
        """
        if self.preprocessor is None:
            raise ValueError("Preprocessor not fitted. Call fit_transform first.")
        
        return self.preprocessor.transform(X)
    
    def _extract_feature_names(self):
        """Extract feature names after transformation"""
        try:
            self.feature_names_out = self.preprocessor.get_feature_names_out().tolist()
        except AttributeError:
            self.feature_names_out = []
            for name, transformer, features in self.preprocessor.transformers_:
                if name == 'num':
                    self.feature_names_out.extend(features)
                elif name == 'cat':
                    if hasattr(transformer.named_steps['encoder'], 'get_feature_names_out'):
                        cat_features = transformer.named_steps['encoder'].get_feature_names_out(features)
                        self.feature_names_out.extend(cat_features)
                    else:
                        self.feature_names_out.extend(features)
    
    def get_feature_names(self) -> List[str]:
        """Get feature names after transformation"""
        return self.feature_names_out
    
    @staticmethod
    def train_test_split_data(
        X: pd.DataFrame, 
        y: pd.Series, 
        test_size: float = 0.2, 
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into training and test sets
        
        Args:
            X: Features DataFrame
            y: Target Series
            test_size: Proportion for test set
            random_state: Random seed
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        return train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    def get_preprocessing_summary(self, X: pd.DataFrame) -> dict:
        """Get summary of preprocessing steps"""
        self.identify_feature_types(X)
        
        missing_summary = {}
        for col in X.columns:
            missing_count = X[col].isnull().sum()
            if missing_count > 0:
                missing_summary[col] = {
                    'count': int(missing_count),
                    'percentage': round(missing_count / len(X) * 100, 2)
                }
        
        return {
            'numeric_features': self.numeric_features,
            'categorical_features': self.categorical_features,
            'missing_values': missing_summary,
            'total_features': len(X.columns)
        }
