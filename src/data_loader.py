"""
Data Loading Module
Handles loading and initial processing of housing datasets
"""

import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from typing import Tuple, Optional, List, Dict, Any
import io


class SchemaDetector:
    """Automatically detects dataset schema and suggests target columns"""
    
    def __init__(self):
        self.price_keywords = ['price', 'cost', 'value', 'amount', 'sale', 'sold']
        self.numeric_threshold = 0.7
        
    def detect_schema(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze dataset and detect schema
        
        Returns:
            Dictionary with schema information
        """
        schema = {
            'columns': list(df.columns),
            'n_rows': len(df),
            'n_columns': len(df.columns),
            'column_types': {},
            'numeric_columns': [],
            'categorical_columns': [],
            'datetime_columns': [],
            'suggested_target': None,
            'missing_values': {},
            'sample_values': {}
        }
        
        for col in df.columns:
            dtype = str(df[col].dtype)
            schema['column_types'][col] = dtype
            
            if pd.api.types.is_numeric_dtype(df[col]):
                schema['numeric_columns'].append(col)
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                schema['datetime_columns'].append(col)
            else:
                schema['categorical_columns'].append(col)
            
            missing_count = df[col].isnull().sum()
            if missing_count > 0:
                schema['missing_values'][col] = {
                    'count': int(missing_count),
                    'percentage': round(missing_count / len(df) * 100, 2)
                }
            
            non_null = df[col].dropna()
            if len(non_null) > 0:
                schema['sample_values'][col] = list(non_null.head(3).values)
        
        schema['suggested_target'] = self._suggest_target_column(df, schema)
        
        return schema
    
    def _suggest_target_column(self, df: pd.DataFrame, schema: Dict) -> Optional[str]:
        """Suggest the most likely target column"""
        candidates = []
        
        for col in schema['numeric_columns']:
            col_lower = col.lower()
            score = 0
            
            for keyword in self.price_keywords:
                if keyword in col_lower:
                    score += 10
            
            if df[col].nunique() > 10:
                score += 5
            
            if df[col].min() >= 0:
                score += 2
            
            candidates.append((col, score))
        
        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            if candidates[0][1] > 0:
                return candidates[0][0]
        
        return None


class HousingDataLoader:
    """Loads and prepares housing datasets for ML modeling"""
    
    def __init__(self):
        self.data = None
        self.target = None
        self.feature_names = None
        self.target_name = "MedHouseVal"
        self.schema_detector = SchemaDetector()
        self.detected_schema = None
        
    def load_california_housing(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load California Housing dataset from sklearn
        Returns DataFrame with features and Series with target
        """
        housing = fetch_california_housing()
        
        self.feature_names = list(housing.feature_names)
        self.data = pd.DataFrame(housing.data, columns=self.feature_names)
        self.target = pd.Series(housing.target, name=self.target_name)
        
        return self.data, self.target
    
    def load_from_uploaded_file(
        self, 
        uploaded_file, 
        target_column: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
        """
        Load dataset from an uploaded file (Streamlit file uploader)
        
        Args:
            uploaded_file: Streamlit UploadedFile object
            target_column: Optional target column name
            
        Returns:
            Tuple of (features DataFrame, target Series, schema dict)
        """
        filename = uploaded_file.name.lower()
        
        if filename.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif filename.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(uploaded_file)
        elif filename.endswith('.json'):
            df = pd.read_json(uploaded_file)
        else:
            raise ValueError(f"Unsupported file format: {filename}")
        
        self.detected_schema = self.schema_detector.detect_schema(df)
        
        if target_column is None:
            target_column = self.detected_schema['suggested_target']
        
        if target_column is None:
            raise ValueError("Could not auto-detect target column. Please specify one.")
        
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")
        
        self.target = df[target_column]
        self.data = df.drop(columns=[target_column])
        self.feature_names = list(self.data.columns)
        self.target_name = target_column
        
        return self.data, self.target, self.detected_schema
    
    def load_custom_dataset(self, filepath: str, target_column: str) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load a custom CSV dataset
        
        Args:
            filepath: Path to CSV file
            target_column: Name of the target column
            
        Returns:
            Tuple of (features DataFrame, target Series)
        """
        df = pd.read_csv(filepath)
        
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")
        
        self.target = df[target_column]
        self.data = df.drop(columns=[target_column])
        self.feature_names = list(self.data.columns)
        self.target_name = target_column
        
        return self.data, self.target
    
    def detect_schema_from_file(self, uploaded_file) -> Dict[str, Any]:
        """
        Detect schema from uploaded file without loading into memory
        
        Returns:
            Schema dictionary with column info and suggested target
        """
        filename = uploaded_file.name.lower()
        
        if filename.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif filename.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(uploaded_file)
        elif filename.endswith('.json'):
            df = pd.read_json(uploaded_file)
        else:
            raise ValueError(f"Unsupported file format: {filename}")
        
        uploaded_file.seek(0)
        
        return self.schema_detector.detect_schema(df)
    
    def create_synthetic_housing_data(self, n_samples: int = 5000, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Create synthetic housing dataset with both numeric and categorical features
        for demonstrating full preprocessing pipeline
        
        Args:
            n_samples: Number of samples to generate
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (features DataFrame, target Series)
        """
        np.random.seed(random_state)
        
        sqft = np.random.normal(1800, 500, n_samples).clip(500, 5000)
        bedrooms = np.random.choice([1, 2, 3, 4, 5, 6], n_samples, p=[0.05, 0.15, 0.35, 0.25, 0.15, 0.05])
        bathrooms = np.random.choice([1, 1.5, 2, 2.5, 3, 3.5, 4], n_samples, p=[0.1, 0.15, 0.3, 0.2, 0.15, 0.05, 0.05])
        age = np.random.exponential(20, n_samples).clip(0, 100)
        lot_size = np.random.normal(8000, 3000, n_samples).clip(1000, 50000)
        
        neighborhoods = ['Downtown', 'Suburban', 'Rural', 'Urban', 'Coastal']
        neighborhood = np.random.choice(neighborhoods, n_samples, p=[0.15, 0.35, 0.1, 0.25, 0.15])
        
        property_types = ['Single Family', 'Condo', 'Townhouse', 'Multi-family']
        property_type = np.random.choice(property_types, n_samples, p=[0.5, 0.25, 0.15, 0.1])
        
        conditions = ['Excellent', 'Good', 'Fair', 'Poor']
        condition = np.random.choice(conditions, n_samples, p=[0.2, 0.45, 0.25, 0.1])
        
        has_garage = np.random.choice([0, 1], n_samples, p=[0.2, 0.8])
        has_pool = np.random.choice([0, 1], n_samples, p=[0.85, 0.15])
        
        school_rating = np.random.uniform(3, 10, n_samples)
        crime_rate = np.random.exponential(2, n_samples).clip(0, 15)
        distance_to_center = np.random.exponential(10, n_samples).clip(0.5, 50)
        
        base_price = 50000
        price = (
            base_price +
            sqft * 150 +
            bedrooms * 15000 +
            bathrooms * 10000 -
            age * 500 +
            lot_size * 2 +
            has_garage * 25000 +
            has_pool * 35000 +
            school_rating * 5000 -
            crime_rate * 3000 -
            distance_to_center * 2000
        )
        
        neighborhood_multiplier = {
            'Downtown': 1.3, 'Suburban': 1.0, 'Rural': 0.8, 'Urban': 1.1, 'Coastal': 1.5
        }
        property_multiplier = {
            'Single Family': 1.0, 'Condo': 0.85, 'Townhouse': 0.9, 'Multi-family': 1.1
        }
        condition_multiplier = {
            'Excellent': 1.15, 'Good': 1.0, 'Fair': 0.85, 'Poor': 0.7
        }
        
        for i in range(n_samples):
            price[i] *= neighborhood_multiplier[neighborhood[i]]
            price[i] *= property_multiplier[property_type[i]]
            price[i] *= condition_multiplier[condition[i]]
        
        price += np.random.normal(0, 20000, n_samples)
        price = price.clip(50000, 2000000)
        
        n_missing = int(n_samples * 0.05)
        missing_indices = np.random.choice(n_samples, n_missing, replace=False)
        
        sqft_with_missing = sqft.copy()
        sqft_with_missing[missing_indices[:n_missing//3]] = np.nan
        
        age_with_missing = age.copy()
        age_with_missing[missing_indices[n_missing//3:2*n_missing//3]] = np.nan
        
        school_rating_with_missing = school_rating.copy()
        school_rating_with_missing[missing_indices[2*n_missing//3:]] = np.nan
        
        self.data = pd.DataFrame({
            'SquareFeet': sqft_with_missing,
            'Bedrooms': bedrooms,
            'Bathrooms': bathrooms,
            'Age': age_with_missing,
            'LotSize': lot_size,
            'Neighborhood': neighborhood,
            'PropertyType': property_type,
            'Condition': condition,
            'HasGarage': has_garage,
            'HasPool': has_pool,
            'SchoolRating': school_rating_with_missing,
            'CrimeRate': crime_rate,
            'DistanceToCenter': distance_to_center
        })
        
        self.target = pd.Series(price, name='Price')
        self.feature_names = list(self.data.columns)
        self.target_name = 'Price'
        
        return self.data, self.target
    
    def get_data_summary(self) -> dict:
        """Get summary statistics of the loaded data"""
        if self.data is None:
            return {}
        
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.data.select_dtypes(include=['object']).columns.tolist()
        
        summary = {
            'n_samples': len(self.data),
            'n_features': len(self.feature_names),
            'numeric_features': numeric_cols,
            'categorical_features': categorical_cols,
            'missing_values': self.data.isnull().sum().to_dict(),
            'target_stats': {
                'mean': self.target.mean(),
                'std': self.target.std(),
                'min': self.target.min(),
                'max': self.target.max()
            }
        }
        
        return summary
