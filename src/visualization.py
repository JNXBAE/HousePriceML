"""
Visualization Module
Creates plots for model comparison and analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Any


class Visualizer:
    """Creates visualizations for ML model analysis"""
    
    def __init__(self):
        plt.style.use('seaborn-v0_8-whitegrid')
        self.colors = {
            'XGBoost': '#FF6B6B',
            'LightGBM': '#4ECDC4',
            'CatBoost': '#45B7D1'
        }
        
    def plot_target_distribution(self, y: np.ndarray, title: str = "Target Distribution") -> go.Figure:
        """Create histogram of target variable"""
        fig = px.histogram(
            x=y, 
            nbins=50,
            title=title,
            labels={'x': 'Price', 'y': 'Count'},
            color_discrete_sequence=['#667eea']
        )
        fig.update_layout(
            showlegend=False,
            height=400
        )
        return fig
    
    def plot_feature_distributions(self, X: pd.DataFrame, n_cols: int = 3) -> go.Figure:
        """Create distribution plots for numeric features"""
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        n_features = len(numeric_cols)
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig = make_subplots(
            rows=n_rows, 
            cols=n_cols,
            subplot_titles=numeric_cols
        )
        
        for i, col in enumerate(numeric_cols):
            row = i // n_cols + 1
            col_idx = i % n_cols + 1
            
            fig.add_trace(
                go.Histogram(x=X[col], name=col, showlegend=False),
                row=row, col=col_idx
            )
        
        fig.update_layout(
            title="Feature Distributions",
            height=200 * n_rows,
            showlegend=False
        )
        
        return fig
    
    def plot_correlation_matrix(self, X: pd.DataFrame, y: pd.Series) -> go.Figure:
        """Create correlation heatmap"""
        numeric_df = X.select_dtypes(include=[np.number]).copy()
        numeric_df['Target'] = y.values
        
        corr_matrix = numeric_df.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu_r',
            zmid=0,
            text=np.round(corr_matrix.values, 2),
            texttemplate='%{text}',
            textfont={"size": 10},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title="Feature Correlation Matrix",
            height=600,
            width=800
        )
        
        return fig
    
    def plot_model_comparison(self, comparison_df: pd.DataFrame) -> go.Figure:
        """Create bar chart comparing model metrics"""
        metrics = ['RMSE', 'MAE', 'R²']
        
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=metrics
        )
        
        for i, metric in enumerate(metrics, 1):
            colors = [self.colors.get(model, '#666666') for model in comparison_df['Model']]
            
            fig.add_trace(
                go.Bar(
                    x=comparison_df['Model'],
                    y=comparison_df[metric],
                    marker_color=colors,
                    name=metric,
                    showlegend=False,
                    text=comparison_df[metric].round(3),
                    textposition='outside'
                ),
                row=1, col=i
            )
        
        fig.update_layout(
            title="Model Performance Comparison",
            height=400,
            showlegend=False
        )
        
        return fig
    
    def plot_actual_vs_predicted(
        self, 
        y_true: np.ndarray, 
        predictions: Dict[str, np.ndarray]
    ) -> go.Figure:
        """Create actual vs predicted scatter plots for all models"""
        n_models = len(predictions)
        
        fig = make_subplots(
            rows=1, cols=n_models,
            subplot_titles=list(predictions.keys())
        )
        
        for i, (model_name, y_pred) in enumerate(predictions.items(), 1):
            color = self.colors.get(model_name, '#666666')
            
            fig.add_trace(
                go.Scatter(
                    x=y_true,
                    y=y_pred,
                    mode='markers',
                    marker=dict(color=color, opacity=0.5, size=5),
                    name=model_name,
                    showlegend=False
                ),
                row=1, col=i
            )
            
            min_val = min(y_true.min(), y_pred.min())
            max_val = max(y_true.max(), y_pred.max())
            
            fig.add_trace(
                go.Scatter(
                    x=[min_val, max_val],
                    y=[min_val, max_val],
                    mode='lines',
                    line=dict(color='black', dash='dash'),
                    name='Perfect Prediction',
                    showlegend=(i == 1)
                ),
                row=1, col=i
            )
            
            fig.update_xaxes(title_text="Actual", row=1, col=i)
            fig.update_yaxes(title_text="Predicted", row=1, col=i)
        
        fig.update_layout(
            title="Actual vs Predicted Values",
            height=450,
            showlegend=True
        )
        
        return fig
    
    def plot_residuals(
        self, 
        y_true: np.ndarray, 
        predictions: Dict[str, np.ndarray]
    ) -> go.Figure:
        """Create residual plots for all models"""
        n_models = len(predictions)
        
        fig = make_subplots(
            rows=2, cols=n_models,
            subplot_titles=[f"{m} Residuals" for m in predictions.keys()] + 
                          [f"{m} Residual Distribution" for m in predictions.keys()],
            row_heights=[0.6, 0.4]
        )
        
        for i, (model_name, y_pred) in enumerate(predictions.items(), 1):
            residuals = y_true - y_pred
            color = self.colors.get(model_name, '#666666')
            
            fig.add_trace(
                go.Scatter(
                    x=y_pred,
                    y=residuals,
                    mode='markers',
                    marker=dict(color=color, opacity=0.5, size=5),
                    name=model_name,
                    showlegend=False
                ),
                row=1, col=i
            )
            
            fig.add_hline(y=0, line_dash="dash", line_color="black", row=1, col=i)
            
            fig.add_trace(
                go.Histogram(
                    x=residuals,
                    marker_color=color,
                    name=f"{model_name} Dist",
                    showlegend=False
                ),
                row=2, col=i
            )
            
            fig.update_xaxes(title_text="Predicted", row=1, col=i)
            fig.update_yaxes(title_text="Residual", row=1, col=i)
            fig.update_xaxes(title_text="Residual", row=2, col=i)
        
        fig.update_layout(
            title="Residual Analysis",
            height=600,
            showlegend=False
        )
        
        return fig
    
    def plot_feature_importance(
        self, 
        importance_dfs: Dict[str, pd.DataFrame],
        top_n: int = 15
    ) -> go.Figure:
        """Create feature importance comparison plot"""
        n_models = len(importance_dfs)
        
        fig = make_subplots(
            rows=1, cols=n_models,
            subplot_titles=list(importance_dfs.keys())
        )
        
        for i, (model_name, df) in enumerate(importance_dfs.items(), 1):
            if df.empty:
                continue
                
            top_features = df.head(top_n).copy()
            top_features = top_features.sort_values('Importance', ascending=True)
            
            color = self.colors.get(model_name, '#666666')
            
            fig.add_trace(
                go.Bar(
                    x=top_features['Importance'],
                    y=top_features['Feature'],
                    orientation='h',
                    marker_color=color,
                    name=model_name,
                    showlegend=False
                ),
                row=1, col=i
            )
        
        fig.update_layout(
            title=f"Top {top_n} Feature Importances by Model",
            height=500,
            showlegend=False
        )
        
        return fig
    
    def plot_cv_scores(self, cv_results: Dict[str, float]) -> go.Figure:
        """Create cross-validation score comparison"""
        models = list(cv_results.keys())
        scores = list(cv_results.values())
        colors = [self.colors.get(m, '#666666') for m in models]
        
        fig = go.Figure(data=[
            go.Bar(
                x=models,
                y=scores,
                marker_color=colors,
                text=[f'{s:.2f}' for s in scores],
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title="Cross-Validation RMSE Scores",
            xaxis_title="Model",
            yaxis_title="RMSE",
            height=400
        )
        
        return fig
    
    def plot_learning_curves(self, history: Dict[str, List[float]]) -> go.Figure:
        """Plot training history if available"""
        fig = go.Figure()
        
        for model_name, losses in history.items():
            color = self.colors.get(model_name, '#666666')
            fig.add_trace(
                go.Scatter(
                    x=list(range(1, len(losses) + 1)),
                    y=losses,
                    mode='lines',
                    name=model_name,
                    line=dict(color=color)
                )
            )
        
        fig.update_layout(
            title="Training Loss Over Iterations",
            xaxis_title="Iteration",
            yaxis_title="Loss",
            height=400
        )
        
        return fig
    
    def create_summary_dashboard(
        self, 
        comparison_df: pd.DataFrame,
        best_model: str,
        best_metrics: Dict[str, float]
    ) -> go.Figure:
        """Create a summary metrics dashboard"""
        fig = go.Figure()
        
        fig.add_annotation(
            x=0.5, y=0.9,
            text=f"Best Model: {best_model}",
            font=dict(size=24, color=self.colors.get(best_model, '#333')),
            showarrow=False,
            xref="paper", yref="paper"
        )
        
        metrics_text = " | ".join([f"{k}: {v}" for k, v in best_metrics.items() if k != 'Rank'])
        fig.add_annotation(
            x=0.5, y=0.7,
            text=metrics_text,
            font=dict(size=16),
            showarrow=False,
            xref="paper", yref="paper"
        )
        
        fig.update_layout(
            title="Model Performance Summary",
            height=200,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            plot_bgcolor='white'
        )
        
        return fig
