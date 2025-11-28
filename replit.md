# House Price Prediction ML System

## Overview
An advanced Machine Learning project for house price prediction using three gradient boosting algorithms: XGBoost, LightGBM, and CatBoost. The system provides a complete ML pipeline with data loading, preprocessing, training, hyperparameter tuning, evaluation, and visualization.

## Project Structure
```
├── app.py                 # Main Streamlit dashboard application
├── src/                   # Source modules
│   ├── __init__.py       # Package initialization
│   ├── data_loader.py    # Data loading utilities
│   ├── preprocessing.py  # Feature engineering and preprocessing
│   ├── models.py         # Model factory with pipelines
│   ├── tuning.py         # Hyperparameter tuning with RandomizedSearchCV
│   ├── evaluation.py     # Model evaluation and comparison
│   └── visualization.py  # Plotting and visualization utilities
├── .streamlit/
│   └── config.toml       # Streamlit server configuration
├── pyproject.toml        # Python dependencies
└── replit.md             # Project documentation
```

## Key Features
- **Data Loading**: Synthetic housing data with numeric and categorical features, or California Housing dataset
- **Feature Engineering**: Automated derived features (ratios, interactions, category binning)
- **Missing Value Handling**: Median imputation for numeric, mode for categorical
- **Preprocessing Pipeline**: StandardScaler + OneHotEncoder with sklearn ColumnTransformer
- **Three ML Models**: XGBoost, LightGBM, CatBoost with scikit-learn compatible pipelines
- **Hyperparameter Tuning**: RandomizedSearchCV with cross-validation
- **Model Comparison**: RMSE, MAE, R², MAPE metrics with ranking
- **Visualizations**: Interactive Plotly charts for predictions, residuals, feature importance

## Running the Application
```bash
streamlit run app.py --server.port 5000
```

## Pipeline Workflow
1. **Load Data** - Select synthetic or California housing dataset
2. **Preprocess** - Apply feature engineering and train-test split
3. **Train Models** - Train XGBoost, LightGBM, CatBoost with defaults
4. **Tune Models** - RandomizedSearchCV hyperparameter optimization
5. **Evaluate** - Compare models on test set with multiple metrics
6. **Visualize** - Analyze predictions, residuals, and feature importance

## Technologies Used
- Python 3.11
- Streamlit (dashboard)
- XGBoost, LightGBM, CatBoost (gradient boosting)
- scikit-learn (preprocessing, pipelines, evaluation)
- pandas, numpy (data manipulation)
- Plotly, Matplotlib, Seaborn (visualization)

## Recent Changes
- November 2025: Initial project creation with complete ML pipeline
