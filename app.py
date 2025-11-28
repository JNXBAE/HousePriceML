"""
House Price Prediction - Advanced ML Dashboard
Interactive Streamlit application for comparing XGBoost, LightGBM, and CatBoost
"""

import streamlit as st
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from src.data_loader import HousingDataLoader
from src.preprocessing import DataPreprocessor
from src.models import ModelFactory
from src.tuning import HyperparameterTuner
from src.evaluation import ModelEvaluator
from src.visualization import Visualizer

st.set_page_config(
    page_title="House Price Prediction ML",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .best-model-banner {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 2rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 8px;
    }
    </style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables"""
    defaults = {
        'data_loaded': False,
        'models_trained': False,
        'models_tuned': False,
        'X_train': None,
        'X_test': None,
        'y_train': None,
        'y_test': None,
        'X_full': None,
        'y_full': None,
        'trained_models': {},
        'tuned_models': {},
        'comparison_df': None,
        'best_model_name': None,
        'feature_importances': {},
        'evaluator': None,
        'tuner': None
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_data_section():
    """Data loading section"""
    st.header("📊 Data Loading")
    
    loader = HousingDataLoader()
    
    dataset_option = st.radio(
        "Select Dataset",
        ["Synthetic Housing Data (Recommended)", "California Housing (sklearn)"],
        help="Synthetic data includes categorical features for full pipeline demonstration"
    )
    
    col1, col2 = st.columns([1, 3])
    with col1:
        if dataset_option == "Synthetic Housing Data (Recommended)":
            n_samples = st.slider("Number of samples", 1000, 10000, 5000, 500)
        else:
            n_samples = None
    
    if st.button("Load Dataset", type="primary"):
        with st.spinner("Loading data..."):
            if dataset_option == "Synthetic Housing Data (Recommended)":
                X, y = loader.create_synthetic_housing_data(n_samples=n_samples)
            else:
                X, y = loader.load_california_housing()
            
            st.session_state.X_full = X
            st.session_state.y_full = y
            st.session_state.data_loaded = True
            st.session_state.models_trained = False
            st.session_state.models_tuned = False
        
        st.success(f"Dataset loaded! {len(X)} samples with {len(X.columns)} features")
    
    if st.session_state.data_loaded:
        X = st.session_state.X_full
        y = st.session_state.y_full
        
        summary = loader.get_data_summary()
        loader.data = X
        loader.target = y
        loader.feature_names = list(X.columns)
        summary = loader.get_data_summary()
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Samples", f"{summary['n_samples']:,}")
        with col2:
            st.metric("Features", summary['n_features'])
        with col3:
            st.metric("Numeric Features", len(summary['numeric_features']))
        with col4:
            st.metric("Categorical Features", len(summary['categorical_features']))
        
        with st.expander("View Data Sample", expanded=False):
            st.dataframe(X.head(10), use_container_width=True)
        
        with st.expander("Data Statistics", expanded=False):
            st.write("**Numeric Features:**")
            st.dataframe(X.describe(), use_container_width=True)
            
            missing = X.isnull().sum()
            if missing.sum() > 0:
                st.write("**Missing Values:**")
                missing_df = pd.DataFrame({
                    'Feature': missing[missing > 0].index,
                    'Missing Count': missing[missing > 0].values,
                    'Percentage': (missing[missing > 0] / len(X) * 100).round(2).values
                })
                st.dataframe(missing_df, use_container_width=True)


def preprocessing_section():
    """Data preprocessing and splitting section"""
    st.header("🔧 Preprocessing & Feature Engineering")
    
    if not st.session_state.data_loaded:
        st.warning("Please load data first!")
        return
    
    X = st.session_state.X_full.copy()
    y = st.session_state.y_full.copy()
    
    preprocessor = DataPreprocessor()
    prep_summary = preprocessor.get_preprocessing_summary(X)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Feature Types Detected")
        st.write(f"**Numeric:** {', '.join(prep_summary['numeric_features'][:5])}{'...' if len(prep_summary['numeric_features']) > 5 else ''}")
        st.write(f"**Categorical:** {', '.join(prep_summary['categorical_features'][:5]) if prep_summary['categorical_features'] else 'None'}")
    
    with col2:
        st.subheader("Split Configuration")
        test_size = st.slider("Test Set Size", 0.1, 0.4, 0.2, 0.05)
        random_state = st.number_input("Random State", 0, 1000, 42)
    
    apply_feature_eng = st.checkbox("Apply Feature Engineering", value=True, 
                                    help="Create derived features like ratios and interaction terms")
    
    if st.button("Apply Preprocessing & Split", type="primary"):
        with st.spinner("Processing data..."):
            if apply_feature_eng and 'SquareFeet' in X.columns:
                X = preprocessor.create_feature_engineering_pipeline(X)
                st.info(f"Added engineered features. Total features: {len(X.columns)}")
            
            X_train, X_test, y_train, y_test = DataPreprocessor.train_test_split_data(
                X, y, test_size=test_size, random_state=random_state
            )
            
            st.session_state.X_train = X_train
            st.session_state.X_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_test = y_test
            st.session_state.models_trained = False
            st.session_state.models_tuned = False
        
        col1, col2 = st.columns(2)
        with col1:
            st.success(f"Training set: {len(X_train):,} samples")
        with col2:
            st.success(f"Test set: {len(X_test):,} samples")


def training_section():
    """Model training section"""
    st.header("🚀 Model Training")
    
    if st.session_state.X_train is None:
        st.warning("Please preprocess and split data first!")
        return
    
    X_train = st.session_state.X_train
    X_test = st.session_state.X_test
    y_train = st.session_state.y_train
    y_test = st.session_state.y_test
    
    factory = ModelFactory()
    preprocessor = DataPreprocessor()
    numeric_features, categorical_features = preprocessor.identify_feature_types(X_train)
    
    st.subheader("Select Models to Train")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        train_xgb = st.checkbox("XGBoost", value=True)
        if train_xgb:
            with st.expander("XGBoost Info"):
                info = factory.get_model_info('XGBoost')
                st.write(f"**{info['full_name']}**")
                st.write(info['description'])
    
    with col2:
        train_lgb = st.checkbox("LightGBM", value=True)
        if train_lgb:
            with st.expander("LightGBM Info"):
                info = factory.get_model_info('LightGBM')
                st.write(f"**{info['full_name']}**")
                st.write(info['description'])
    
    with col3:
        train_cat = st.checkbox("CatBoost", value=True)
        if train_cat:
            with st.expander("CatBoost Info"):
                info = factory.get_model_info('CatBoost')
                st.write(f"**{info['full_name']}**")
                st.write(info['description'])
    
    if st.button("Train Models with Default Parameters", type="primary"):
        models_to_train = []
        if train_xgb:
            models_to_train.append('XGBoost')
        if train_lgb:
            models_to_train.append('LightGBM')
        if train_cat:
            models_to_train.append('CatBoost')
        
        if not models_to_train:
            st.error("Please select at least one model!")
            return
        
        trained_models = {}
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, model_name in enumerate(models_to_train):
            status_text.text(f"Training {model_name}...")
            
            pipeline = factory.create_full_pipeline(
                model_name, numeric_features, categorical_features
            )
            pipeline.fit(X_train, y_train)
            trained_models[model_name] = pipeline
            
            progress_bar.progress((i + 1) / len(models_to_train))
        
        st.session_state.trained_models = trained_models
        st.session_state.models_trained = True
        status_text.empty()
        progress_bar.empty()
        
        st.success(f"Successfully trained {len(trained_models)} models!")


def tuning_section():
    """Hyperparameter tuning section"""
    st.header("⚙️ Hyperparameter Tuning")
    
    if not st.session_state.models_trained:
        st.warning("Please train models with default parameters first!")
        return
    
    X_train = st.session_state.X_train
    y_train = st.session_state.y_train
    
    factory = ModelFactory()
    preprocessor = DataPreprocessor()
    numeric_features, categorical_features = preprocessor.identify_feature_types(X_train)
    
    col1, col2 = st.columns(2)
    with col1:
        n_iter = st.slider("Number of Iterations", 10, 50, 20, 5,
                          help="More iterations = better tuning but slower")
    with col2:
        cv_folds = st.slider("Cross-Validation Folds", 2, 5, 3,
                            help="More folds = more robust but slower")
    
    st.info("⏱️ Tuning may take several minutes depending on data size and iterations.")
    
    if st.button("Start Hyperparameter Tuning", type="primary"):
        tuner = HyperparameterTuner()
        tuned_models = {}
        
        pipelines = {}
        for model_name in st.session_state.trained_models.keys():
            pipelines[model_name] = factory.create_full_pipeline(
                model_name, numeric_features, categorical_features
            )
        
        progress_bar = st.progress(0)
        status_container = st.empty()
        
        for i, (model_name, pipeline) in enumerate(pipelines.items()):
            status_container.info(f"Tuning {model_name}... This may take a while.")
            
            best_estimator, best_params, cv_score = tuner.tune_model(
                pipeline, X_train, y_train, model_name,
                n_iter=n_iter, cv=cv_folds
            )
            
            tuned_models[model_name] = best_estimator
            progress_bar.progress((i + 1) / len(pipelines))
        
        st.session_state.tuned_models = tuned_models
        st.session_state.tuner = tuner
        st.session_state.models_tuned = True
        
        status_container.empty()
        progress_bar.empty()
        
        st.success("Hyperparameter tuning completed!")
        
        st.subheader("Best Parameters Found")
        tuning_summary = tuner.get_tuning_summary()
        
        for model_name, summary in tuning_summary.items():
            with st.expander(f"{model_name} - CV RMSE: {summary['cv_rmse']:.2f}"):
                params_df = pd.DataFrame([summary['best_params']]).T
                params_df.columns = ['Value']
                st.dataframe(params_df, use_container_width=True)


def evaluation_section():
    """Model evaluation and comparison section"""
    st.header("📈 Model Evaluation & Comparison")
    
    if not st.session_state.models_trained:
        st.warning("Please train models first!")
        return
    
    X_test = st.session_state.X_test
    y_test = st.session_state.y_test
    
    if st.session_state.models_tuned:
        models = st.session_state.tuned_models
        model_type = "Tuned"
    else:
        models = st.session_state.trained_models
        model_type = "Default"
    
    st.info(f"Evaluating {model_type} models on test set ({len(X_test):,} samples)")
    
    if st.button("Evaluate Models on Test Set", type="primary"):
        evaluator = ModelEvaluator()
        
        comparison_df = evaluator.evaluate_all_models(models, X_test, y_test)
        best_model_name, best_metrics = evaluator.get_best_model(comparison_df)
        
        feature_importances = {}
        feature_names = list(X_test.columns)
        for model_name, model in models.items():
            importance_df = evaluator.get_feature_importance(model, feature_names, model_name)
            if not importance_df.empty:
                feature_importances[model_name] = importance_df
        
        st.session_state.comparison_df = comparison_df
        st.session_state.best_model_name = best_model_name
        st.session_state.evaluator = evaluator
        st.session_state.feature_importances = feature_importances
        
        st.markdown(f"""
            <div class="best-model-banner">
                <h2 style="margin:0;">🏆 Best Model: {best_model_name}</h2>
                <p style="margin:0.5rem 0 0 0;">RMSE: {best_metrics['RMSE']:.2f} | MAE: {best_metrics['MAE']:.2f} | R²: {best_metrics['R²']:.4f}</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.subheader("Performance Comparison Table")
        styled_df = comparison_df.style.background_gradient(
            subset=['R²'], cmap='Greens'
        ).background_gradient(
            subset=['RMSE', 'MAE'], cmap='Reds_r'
        )
        st.dataframe(styled_df, use_container_width=True)
        
        viz = Visualizer()
        
        col1, col2 = st.columns(2)
        with col1:
            fig = viz.plot_model_comparison(comparison_df)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            if st.session_state.models_tuned and st.session_state.tuner:
                cv_scores = st.session_state.tuner.compare_cv_scores()
                fig = viz.plot_cv_scores(cv_scores)
                st.plotly_chart(fig, use_container_width=True)


def visualization_section():
    """Advanced visualizations section"""
    st.header("📊 Advanced Visualizations")
    
    if st.session_state.evaluator is None:
        st.warning("Please evaluate models first!")
        return
    
    evaluator = st.session_state.evaluator
    viz = Visualizer()
    y_test = st.session_state.y_test
    
    predictions = evaluator.predictions
    
    viz_tabs = st.tabs(["Actual vs Predicted", "Residual Analysis", "Feature Importance", "Data Exploration"])
    
    with viz_tabs[0]:
        st.subheader("Actual vs Predicted Values")
        fig = viz.plot_actual_vs_predicted(np.array(y_test), predictions)
        st.plotly_chart(fig, use_container_width=True)
        
        st.write("Points closer to the diagonal line indicate better predictions.")
    
    with viz_tabs[1]:
        st.subheader("Residual Analysis")
        fig = viz.plot_residuals(np.array(y_test), predictions)
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Residual Statistics")
        residual_stats = []
        for model_name in predictions.keys():
            stats = evaluator.get_residual_analysis(model_name)
            stats['Model'] = model_name
            residual_stats.append(stats)
        
        if residual_stats:
            residual_df = pd.DataFrame(residual_stats)
            residual_df = residual_df[['Model', 'mean', 'std', 'min', 'max', 'median']]
            st.dataframe(residual_df, use_container_width=True)
    
    with viz_tabs[2]:
        st.subheader("Feature Importance Comparison")
        
        if st.session_state.feature_importances:
            top_n = st.slider("Top N Features", 5, 20, 15)
            fig = viz.plot_feature_importance(st.session_state.feature_importances, top_n=top_n)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Feature importance data not available.")
    
    with viz_tabs[3]:
        st.subheader("Data Exploration")
        
        X = st.session_state.X_full
        y = st.session_state.y_full
        
        fig = viz.plot_target_distribution(y.values, "Target Variable Distribution (House Prices)")
        st.plotly_chart(fig, use_container_width=True)
        
        if st.checkbox("Show Correlation Matrix"):
            fig = viz.plot_correlation_matrix(X, y)
            st.plotly_chart(fig, use_container_width=True)


def main():
    """Main application entry point"""
    init_session_state()
    
    st.markdown('<h1 class="main-header">🏠 House Price Prediction</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Advanced ML System with XGBoost, LightGBM & CatBoost</p>', unsafe_allow_html=True)
    
    with st.sidebar:
        st.header("Navigation")
        
        section = st.radio(
            "Select Section",
            ["🏠 Overview", "📊 Load Data", "🔧 Preprocessing", 
             "🚀 Training", "⚙️ Tuning", "📈 Evaluation", "📊 Visualizations"],
            label_visibility="collapsed"
        )
        
        st.divider()
        
        st.header("Pipeline Status")
        status_items = [
            ("Data Loaded", st.session_state.data_loaded),
            ("Data Preprocessed", st.session_state.X_train is not None),
            ("Models Trained", st.session_state.models_trained),
            ("Models Tuned", st.session_state.models_tuned),
            ("Evaluation Done", st.session_state.evaluator is not None)
        ]
        
        for label, status in status_items:
            icon = "✅" if status else "⬜"
            st.write(f"{icon} {label}")
        
        if st.session_state.best_model_name:
            st.divider()
            st.success(f"🏆 Best: {st.session_state.best_model_name}")
    
    if section == "🏠 Overview":
        st.header("Welcome to the House Price Prediction System")
        
        st.markdown("""
        This advanced machine learning application compares three powerful gradient boosting algorithms
        for predicting house prices:
        
        - **XGBoost** - Extreme Gradient Boosting with regularization
        - **LightGBM** - Light Gradient Boosting Machine with leaf-wise growth
        - **CatBoost** - Categorical Boosting with native categorical support
        
        ### Pipeline Steps:
        1. **Load Data** - Load synthetic or real housing dataset
        2. **Preprocessing** - Feature engineering, imputation, and encoding
        3. **Training** - Train models with default parameters
        4. **Tuning** - Optimize hyperparameters with RandomizedSearchCV
        5. **Evaluation** - Compare models using RMSE, MAE, and R²
        6. **Visualizations** - Analyze predictions and feature importance
        
        Use the sidebar to navigate through each step!
        """)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="metric-card">
            <h3 style="color:#FF6B6B;">XGBoost</h3>
            <p>Regularized gradient boosting with parallel processing</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="metric-card">
            <h3 style="color:#4ECDC4;">LightGBM</h3>
            <p>Fast training with leaf-wise tree growth strategy</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="metric-card">
            <h3 style="color:#45B7D1;">CatBoost</h3>
            <p>Excellent handling of categorical features</p>
            </div>
            """, unsafe_allow_html=True)
    
    elif section == "📊 Load Data":
        load_data_section()
    
    elif section == "🔧 Preprocessing":
        preprocessing_section()
    
    elif section == "🚀 Training":
        training_section()
    
    elif section == "⚙️ Tuning":
        tuning_section()
    
    elif section == "📈 Evaluation":
        evaluation_section()
    
    elif section == "📊 Visualizations":
        visualization_section()


if __name__ == "__main__":
    main()
