"""
Data Loading Module
Handles loading and initial processing of housing datasets
"""

import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from typing import Tuple, Optional


class HousingDataLoader:
    """Loads and prepares housing datasets for ML modeling"""
    
    def __init__(self):
        self.data = None
        self.target = None
        self.feature_names = None
        self.target_name = "MedHouseVal"
        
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
