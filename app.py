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
from src.ensemble import EnsembleMethods, CrossValidator
from src.model_export import ModelExporter, PredictionService, PermutationImportance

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
        'tuner': None,
        'ensemble_model': None,
        'cv_results': None,
        'perm_importance': {},
        'detected_schema': None
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_data_section():
    """Data loading section"""
    st.header("📊 Data Loading")
    
    loader = HousingDataLoader()
    
    data_tabs = st.tabs(["Built-in Datasets", "Upload Custom Dataset"])
    
    with data_tabs[0]:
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
        
        if st.button("Load Dataset", type="primary", key="load_builtin"):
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
    
    with data_tabs[1]:
        st.subheader("Upload Your Own Dataset")
        st.write("Upload a CSV, Excel, or JSON file with your housing data.")
        
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['csv', 'xlsx', 'xls', 'json'],
            help="Supported formats: CSV, Excel, JSON"
        )
        
        if uploaded_file is not None:
            try:
                schema = loader.detect_schema_from_file(uploaded_file)
                st.session_state.detected_schema = schema
                
                st.success(f"File loaded: {schema['n_rows']} rows, {schema['n_columns']} columns")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Numeric Columns:**")
                    st.write(", ".join(schema['numeric_columns'][:10]))
                    if len(schema['numeric_columns']) > 10:
                        st.write(f"... and {len(schema['numeric_columns']) - 10} more")
                
                with col2:
                    st.write("**Categorical Columns:**")
                    if schema['categorical_columns']:
                        st.write(", ".join(schema['categorical_columns'][:10]))
                    else:
                        st.write("None detected")
                
                suggested = schema['suggested_target']
                target_options = schema['numeric_columns']
                
                if suggested and suggested in target_options:
                    default_idx = target_options.index(suggested)
                else:
                    default_idx = 0
                
                target_column = st.selectbox(
                    "Select Target Column (what to predict)",
                    target_options,
                    index=default_idx,
                    help=f"Auto-suggested: {suggested}" if suggested else "Select the column you want to predict"
                )
                
                if st.button("Load Custom Dataset", type="primary", key="load_custom"):
                    with st.spinner("Processing dataset..."):
                        uploaded_file.seek(0)
                        X, y, _ = loader.load_from_uploaded_file(uploaded_file, target_column)
                        
                        st.session_state.X_full = X
                        st.session_state.y_full = y
                        st.session_state.data_loaded = True
                        st.session_state.models_trained = False
                        st.session_state.models_tuned = False
                    
                    st.success(f"Custom dataset loaded! {len(X)} samples with {len(X.columns)} features")
                    
            except Exception as e:
                st.error(f"Error loading file: {str(e)}")
    
    if st.session_state.data_loaded:
        X = st.session_state.X_full
        y = st.session_state.y_full
        
        loader.data = X
        loader.target = y
        loader.feature_names = list(X.columns)
        summary = loader.get_data_summary()
        
        st.divider()
        st.subheader("Dataset Summary")
        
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
    y_train = st.session_state.y_train
    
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
    
    st.info("Tuning uses RandomizedSearchCV to find optimal hyperparameters for each model.")
    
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


def cross_validation_section():
    """K-Fold Cross-Validation section"""
    st.header("🔄 K-Fold Cross-Validation")
    
    if not st.session_state.models_trained:
        st.warning("Please train models first!")
        return
    
    X_train = st.session_state.X_train
    y_train = st.session_state.y_train
    
    st.write("""
    K-Fold Cross-Validation provides a more robust estimate of model performance 
    by training and evaluating on different subsets of the data.
    """)
    
    col1, col2 = st.columns(2)
    with col1:
        n_splits = st.slider("Number of Folds (K)", 3, 10, 5, 
                            help="More folds = more robust but slower")
    with col2:
        random_state = st.number_input("Random State", 0, 1000, 42, key="cv_random")
    
    if st.button("Run K-Fold Cross-Validation", type="primary"):
        cv = CrossValidator(n_splits=n_splits, random_state=random_state)
        
        if st.session_state.models_tuned:
            models = st.session_state.tuned_models
            model_type = "Tuned"
        else:
            models = st.session_state.trained_models
            model_type = "Default"
        
        progress_bar = st.progress(0)
        status = st.empty()
        
        def progress_callback(msg, progress):
            status.info(msg)
            progress_bar.progress(progress)
        
        cv_results = cv.cross_validate_all_models(
            models, X_train, y_train, progress_callback
        )
        
        progress_bar.empty()
        status.empty()
        
        st.session_state.cv_results = cv_results
        
        st.success(f"Cross-validation completed with {n_splits} folds on {model_type} models!")
        
        st.subheader("Cross-Validation Results")
        styled_df = cv_results.style.background_gradient(
            subset=['R² (mean)'], cmap='Greens'
        ).background_gradient(
            subset=['RMSE (mean)', 'MAE (mean)'], cmap='Reds_r'
        )
        st.dataframe(styled_df, use_container_width=True)
        
        st.subheader("Score Distribution by Fold")
        viz = Visualizer()
        
        fold_data = []
        for model_name in models.keys():
            fold_scores = cv.get_fold_scores(model_name)
            for i, (rmse, mae, r2) in enumerate(zip(
                fold_scores['RMSE'], fold_scores['MAE'], fold_scores['R²']
            )):
                fold_data.append({
                    'Model': model_name,
                    'Fold': i + 1,
                    'RMSE': rmse,
                    'MAE': mae,
                    'R²': r2
                })
        
        fold_df = pd.DataFrame(fold_data)
        
        import plotly.express as px
        fig = px.box(fold_df, x='Model', y='RMSE', color='Model',
                    title='RMSE Distribution Across Folds')
        st.plotly_chart(fig, use_container_width=True)


def ensemble_section():
    """Ensemble Methods section"""
    st.header("🤝 Ensemble Methods")
    
    if not st.session_state.models_trained:
        st.warning("Please train models first!")
        return
    
    if st.session_state.models_tuned:
        models = st.session_state.tuned_models
        model_type = "Tuned"
    else:
        models = st.session_state.trained_models
        model_type = "Default"
    
    if len(models) < 2:
        st.warning("Ensemble methods require at least 2 trained models!")
        return
    
    X_test = st.session_state.X_test
    y_test = st.session_state.y_test
    
    st.write("""
    Ensemble methods combine predictions from multiple models to potentially 
    improve overall performance and reduce overfitting.
    """)
    
    ensemble_method = st.selectbox(
        "Select Ensemble Method",
        ["Simple Average", "Performance-Weighted Average"],
        help="Simple Average: Equal weights. Performance-Weighted: Better models get higher weights."
    )
    
    if st.button("Create Ensemble", type="primary"):
        ensemble = EnsembleMethods()
        
        if ensemble_method == "Simple Average":
            ensemble.create_average_ensemble(models)
        else:
            evaluator = ModelEvaluator()
            performance = {}
            for model_name, model in models.items():
                pred = model.predict(X_test)
                rmse = np.sqrt(np.mean((y_test - pred) ** 2))
                performance[model_name] = rmse
            
            ensemble.create_weighted_ensemble(models, performance)
        
        st.session_state.ensemble_model = ensemble
        
        comparison_df = ensemble.compare_ensemble_vs_individual(X_test, y_test)
        
        st.success("Ensemble model created!")
        
        st.subheader("Ensemble vs Individual Models")
        styled_df = comparison_df.style.background_gradient(
            subset=['R²'], cmap='Greens'
        ).background_gradient(
            subset=['RMSE', 'MAE'], cmap='Reds_r'
        )
        st.dataframe(styled_df, use_container_width=True)
        
        st.subheader("Ensemble Weights")
        weights = ensemble.get_weights()
        weights_df = pd.DataFrame([weights]).T
        weights_df.columns = ['Weight']
        weights_df['Weight (%)'] = (weights_df['Weight'] * 100).round(2)
        st.dataframe(weights_df, use_container_width=True)
        
        viz = Visualizer()
        ensemble_pred = ensemble.get_ensemble_predictions(X_test)
        
        import plotly.graph_objects as go
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=y_test, y=ensemble_pred,
            mode='markers',
            marker=dict(color='purple', opacity=0.5, size=5),
            name='Ensemble'
        ))
        
        min_val = min(y_test.min(), ensemble_pred.min())
        max_val = max(y_test.max(), ensemble_pred.max())
        fig.add_trace(go.Scatter(
            x=[min_val, max_val], y=[min_val, max_val],
            mode='lines', line=dict(color='black', dash='dash'),
            name='Perfect Prediction'
        ))
        
        fig.update_layout(
            title='Ensemble: Actual vs Predicted',
            xaxis_title='Actual',
            yaxis_title='Predicted',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)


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
                <h2 style="margin:0;">Best Model: {best_model_name}</h2>
                <p style="margin:0.5rem 0 0 0;">RMSE: {best_metrics['RMSE']:.2f} | MAE: {best_metrics['MAE']:.2f} | R2: {best_metrics['R²']:.4f}</p>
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


def permutation_importance_section():
    """Permutation Importance section"""
    st.header("🔍 Feature Importance Analysis")
    
    if st.session_state.evaluator is None:
        st.warning("Please evaluate models first!")
        return
    
    if st.session_state.models_tuned:
        models = st.session_state.tuned_models
    else:
        models = st.session_state.trained_models
    
    X_test = st.session_state.X_test
    y_test = st.session_state.y_test
    feature_names = list(X_test.columns)
    
    viz = Visualizer()
    
    tabs = st.tabs(["Built-in Importance", "Permutation Importance"])
    
    with tabs[0]:
        st.subheader("Model Built-in Feature Importance")
        
        if st.session_state.feature_importances:
            top_n = st.slider("Top N Features", 5, 20, 15, key="builtin_topn")
            fig = viz.plot_feature_importance(st.session_state.feature_importances, top_n=top_n)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No feature importance data available.")
    
    with tabs[1]:
        st.subheader("Permutation-Based Feature Importance")
        st.write("""
        Permutation importance measures how much model performance decreases when 
        a feature's values are shuffled. This gives a model-agnostic view of feature importance.
        """)
        
        n_repeats = st.slider("Number of Permutation Repeats", 5, 20, 10,
                             help="More repeats = more stable estimates but slower")
        
        if st.button("Calculate Permutation Importance", type="primary"):
            perm_imp = PermutationImportance()
            
            progress_bar = st.progress(0)
            status = st.empty()
            
            def progress_callback(msg, progress):
                status.info(msg)
                progress_bar.progress(progress)
            
            results = perm_imp.calculate_all_models_importance(
                models, X_test, np.array(y_test), feature_names, 
                n_repeats, progress_callback
            )
            
            progress_bar.empty()
            status.empty()
            
            st.session_state.perm_importance = results
            
            st.success("Permutation importance calculated!")
            
            for model_name, df in results.items():
                with st.expander(f"{model_name} - Top Features"):
                    st.dataframe(df.head(15), use_container_width=True)
            
            aggregated = perm_imp.get_aggregated_importance()
            if not aggregated.empty:
                st.subheader("Aggregated Feature Importance (All Models)")
                st.dataframe(aggregated.head(15), use_container_width=True)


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
    
    viz_tabs = st.tabs(["Actual vs Predicted", "Residual Analysis", "Data Exploration"])
    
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
        st.subheader("Data Exploration")
        
        X = st.session_state.X_full
        y = st.session_state.y_full
        
        fig = viz.plot_target_distribution(y.values, "Target Variable Distribution (House Prices)")
        st.plotly_chart(fig, use_container_width=True)
        
        if st.checkbox("Show Correlation Matrix"):
            fig = viz.plot_correlation_matrix(X, y)
            st.plotly_chart(fig, use_container_width=True)


def model_export_section():
    """Model Export section"""
    st.header("💾 Model Export & Predictions")
    
    if not st.session_state.models_trained:
        st.warning("Please train models first!")
        return
    
    if st.session_state.models_tuned:
        models = st.session_state.tuned_models
        model_type = "Tuned"
    else:
        models = st.session_state.trained_models
        model_type = "Default"
    
    export_tabs = st.tabs(["Download Models", "Make Predictions"])
    
    with export_tabs[0]:
        st.subheader("Download Trained Models")
        st.write(f"Download your {model_type} models for later use.")
        
        exporter = ModelExporter()
        
        for model_name, model in models.items():
            metrics = None
            if st.session_state.comparison_df is not None:
                row = st.session_state.comparison_df[
                    st.session_state.comparison_df['Model'] == model_name
                ]
                if not row.empty:
                    metrics = row.iloc[0].to_dict()
            
            model_bytes = exporter.export_model_to_bytes(
                model, model_name, metrics, 
                list(st.session_state.X_train.columns)
            )
            
            st.download_button(
                label=f"Download {model_name}",
                data=model_bytes,
                file_name=f"{model_name.lower()}_model.joblib",
                mime="application/octet-stream",
                key=f"download_{model_name}"
            )
    
    with export_tabs[1]:
        st.subheader("Make Predictions with Trained Models")
        
        selected_model = st.selectbox(
            "Select Model for Prediction",
            list(models.keys())
        )
        
        st.write("Enter feature values to get a price prediction:")
        
        X_sample = st.session_state.X_train.iloc[0]
        feature_names = list(st.session_state.X_train.columns)
        
        input_values = {}
        cols = st.columns(3)
        
        for i, feat in enumerate(feature_names[:9]):
            col_idx = i % 3
            with cols[col_idx]:
                if st.session_state.X_train[feat].dtype in ['object', 'category']:
                    unique_vals = st.session_state.X_train[feat].unique().tolist()
                    input_values[feat] = st.selectbox(
                        feat, unique_vals, key=f"pred_{feat}"
                    )
                else:
                    default_val = float(st.session_state.X_train[feat].median())
                    input_values[feat] = st.number_input(
                        feat, value=default_val, key=f"pred_{feat}"
                    )
        
        if len(feature_names) > 9:
            with st.expander(f"More features ({len(feature_names) - 9} remaining)"):
                cols2 = st.columns(3)
                for i, feat in enumerate(feature_names[9:]):
                    col_idx = i % 3
                    with cols2[col_idx]:
                        if st.session_state.X_train[feat].dtype in ['object', 'category']:
                            unique_vals = st.session_state.X_train[feat].unique().tolist()
                            input_values[feat] = st.selectbox(
                                feat, unique_vals, key=f"pred2_{feat}"
                            )
                        else:
                            default_val = float(st.session_state.X_train[feat].median())
                            input_values[feat] = st.number_input(
                                feat, value=default_val, key=f"pred2_{feat}"
                            )
        
        if st.button("Predict Price", type="primary"):
            input_df = pd.DataFrame([input_values])
            
            model = models[selected_model]
            prediction = model.predict(input_df)[0]
            
            st.markdown(f"""
                <div class="best-model-banner">
                    <h2 style="margin:0;">Predicted Price</h2>
                    <h1 style="margin:0.5rem 0 0 0;">${prediction:,.2f}</h1>
                    <p style="margin:0.5rem 0 0 0;">Using {selected_model}</p>
                </div>
            """, unsafe_allow_html=True)
            
            st.subheader("All Model Predictions")
            all_preds = {}
            for name, m in models.items():
                all_preds[name] = f"${m.predict(input_df)[0]:,.2f}"
            
            pred_df = pd.DataFrame([all_preds]).T
            pred_df.columns = ['Predicted Price']
            st.dataframe(pred_df, use_container_width=True)


def main():
    """Main application entry point"""
    init_session_state()
    
    st.markdown('<h1 class="main-header">House Price Prediction</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Advanced ML System with XGBoost, LightGBM & CatBoost</p>', unsafe_allow_html=True)
    
    with st.sidebar:
        st.header("Navigation")
        
        section = st.radio(
            "Select Section",
            ["Overview", "Load Data", "Preprocessing", 
             "Training", "Tuning", "Cross-Validation",
             "Ensemble", "Evaluation", "Feature Importance",
             "Visualizations", "Export & Predict"],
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
            icon = "Done" if status else "Pending"
            color = "green" if status else "gray"
            st.markdown(f":{color}[{icon}] {label}")
        
        if st.session_state.best_model_name:
            st.divider()
            st.success(f"Best: {st.session_state.best_model_name}")
    
    if section == "Overview":
        st.header("Welcome to the House Price Prediction System")
        
        st.markdown("""
        This advanced machine learning application compares three powerful gradient boosting algorithms
        for predicting house prices:
        
        - **XGBoost** - Extreme Gradient Boosting with regularization
        - **LightGBM** - Light Gradient Boosting Machine with leaf-wise growth
        - **CatBoost** - Categorical Boosting with native categorical support
        
        ### Core Features:
        1. **Load Data** - Use built-in datasets or upload your own
        2. **Preprocessing** - Feature engineering, imputation, and encoding
        3. **Training** - Train models with default parameters
        4. **Tuning** - Optimize hyperparameters with RandomizedSearchCV
        5. **Cross-Validation** - K-fold CV for robust performance estimation
        6. **Ensemble** - Combine models for improved predictions
        7. **Evaluation** - Compare models using RMSE, MAE, and R2
        8. **Feature Importance** - Built-in and permutation-based analysis
        9. **Visualizations** - Analyze predictions and residuals
        10. **Export** - Download models and make predictions
        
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
    
    elif section == "Load Data":
        load_data_section()
    
    elif section == "Preprocessing":
        preprocessing_section()
    
    elif section == "Training":
        training_section()
    
    elif section == "Tuning":
        tuning_section()
    
    elif section == "Cross-Validation":
        cross_validation_section()
    
    elif section == "Ensemble":
        ensemble_section()
    
    elif section == "Evaluation":
        evaluation_section()
    
    elif section == "Feature Importance":
        permutation_importance_section()
    
    elif section == "Visualizations":
        visualization_section()
    
    elif section == "Export & Predict":
        model_export_section()


if __name__ == "__main__":
    main()
