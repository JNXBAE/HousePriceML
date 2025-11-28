# House Price Prediction ML System

## Overview
An advanced Machine Learning project for house price prediction using three gradient boosting algorithms: XGBoost, LightGBM, and CatBoost. The system provides a complete ML pipeline with data loading, preprocessing, training, hyperparameter tuning, cross-validation, ensemble methods, evaluation, visualization, and model export.

## Project Structure
```
├── app.py                 # Main Streamlit dashboard application
├── src/                   # Source modules
│   ├── __init__.py       # Package initialization
│   ├── data_loader.py    # Data loading with schema detection
│   ├── preprocessing.py  # Feature engineering and preprocessing
│   ├── models.py         # Model factory with pipelines
│   ├── tuning.py         # Hyperparameter tuning with RandomizedSearchCV
│   ├── evaluation.py     # Model evaluation and comparison
│   ├── visualization.py  # Plotting and visualization utilities
│   ├── ensemble.py       # Ensemble methods and K-fold cross-validation
│   └── model_export.py   # Model export, predictions, permutation importance
├── .streamlit/
│   └── config.toml       # Streamlit server configuration
├── pyproject.toml        # Python dependencies
└── replit.md             # Project documentation
```

## Key Features
- **Data Loading**: Synthetic housing data, California Housing dataset, or custom CSV/Excel/JSON upload
- **Schema Detection**: Automatic column type detection and target column suggestion
- **Feature Engineering**: Automated derived features (ratios, interactions, category binning)
- **Missing Value Handling**: Median imputation for numeric, mode for categorical
- **Preprocessing Pipeline**: StandardScaler + OneHotEncoder with sklearn ColumnTransformer
- **Three ML Models**: XGBoost, LightGBM, CatBoost with scikit-learn compatible pipelines
- **Hyperparameter Tuning**: RandomizedSearchCV with cross-validation
- **K-Fold Cross-Validation**: Robust performance estimation across multiple folds
- **Ensemble Methods**: Simple average and performance-weighted model combinations
- **Model Comparison**: RMSE, MAE, R², MAPE metrics with ranking
- **Feature Importance**: Built-in tree importance and permutation-based importance
- **Visualizations**: Interactive Plotly charts for predictions, residuals, feature importance
- **Model Export**: Download trained models as .joblib files
- **Interactive Predictions**: Make predictions using trained models in the UI

## Running the Application
```bash
streamlit run app.py --server.port 5000
```

## Pipeline Workflow
1. **Load Data** - Select built-in dataset or upload custom CSV/Excel/JSON
2. **Preprocess** - Apply feature engineering and train-test split
3. **Train Models** - Train XGBoost, LightGBM, CatBoost with defaults
4. **Tune Models** - RandomizedSearchCV hyperparameter optimization
5. **Cross-Validation** - K-fold CV for robust performance estimation
6. **Ensemble** - Combine models using averaging or weighted methods
7. **Evaluate** - Compare models on test set with multiple metrics
8. **Feature Importance** - Analyze built-in and permutation importance
9. **Visualize** - Analyze predictions, residuals, and feature importance
10. **Export** - Download models and make interactive predictions

## Module Descriptions

### src/data_loader.py
- `SchemaDetector`: Automatic schema detection for uploaded files
- `HousingDataLoader`: Loads built-in and custom datasets

### src/preprocessing.py
- `DataPreprocessor`: Feature engineering, train-test split, preprocessing pipeline

### src/models.py
- `ModelFactory`: Creates XGBoost, LightGBM, CatBoost pipelines

### src/tuning.py
- `HyperparameterTuner`: RandomizedSearchCV for all models

### src/evaluation.py
- `ModelEvaluator`: RMSE, MAE, R², MAPE metrics and comparison

### src/ensemble.py
- `EnsembleMethods`: Average and weighted ensemble creation
- `CrossValidator`: K-fold cross-validation for all models

### src/model_export.py
- `ModelExporter`: Export models to files or bytes
- `PredictionService`: Make predictions with trained models
- `PermutationImportance`: Calculate permutation-based feature importance

## Technologies Used
- Python 3.11
- Streamlit (dashboard)
- XGBoost, LightGBM, CatBoost (gradient boosting)
- scikit-learn (preprocessing, pipelines, evaluation)
- pandas, numpy (data manipulation)
- Plotly, Matplotlib, Seaborn (visualization)
- joblib (model serialization)

## Recent Changes
- November 2025: Added custom dataset upload with automatic schema detection
- November 2025: Implemented K-fold cross-validation for robust estimation
- November 2025: Added ensemble methods (averaging, weighted)
- November 2025: Implemented permutation-based feature importance
- November 2025: Added model export/download functionality
- November 2025: Added interactive prediction service
- November 2025: Initial project creation with complete ML pipeline
