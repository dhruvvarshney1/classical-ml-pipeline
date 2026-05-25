"""
Model performance tracking and utilities.
Records model metrics with timestamps for experiment tracking and comparison.
"""

import pandas as pd
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional


class ModelTracker:
    """
    Track and log model performance metrics with timestamps.
    
    Supports recording multiple models and their metrics for comparison over time.
    """
    
    LOG_DIR = "logs"
    PERFORMANCE_FILE = f"{LOG_DIR}/model_performance.csv"
    
    @staticmethod
    def _ensure_log_dir() -> None:
        """Create logs directory if it doesn't exist."""
        Path(ModelTracker.LOG_DIR).mkdir(exist_ok=True)
    
    @staticmethod
    def record_performance(
        model_name: str,
        metrics: Dict[str, float],
        params: Optional[Dict[str, Any]] = None,
        notes: str = ""
    ) -> None:
        """
        Record model performance with timestamp.
        
        Parameters
        ----------
        model_name : str
            Name of the model (e.g., 'ridge', 'lasso', 'random_forest')
        metrics : Dict[str, float]
            Dictionary of metrics (e.g., {'R2': 0.35, 'RMSE': 70.99, 'MAE': 50.60})
        params : Dict[str, Any], optional
            Model hyperparameters (e.g., {'alpha': 1.0})
        notes : str, optional
            Additional notes about the run
        
        Returns
        -------
        None
        """
        ModelTracker._ensure_log_dir()
        
        # Create performance record
        record = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_name': model_name,
            **metrics,  # Unpack metrics dict
        }
        
        # Add parameters if provided
        if params:
            for key, val in params.items():
                record[f'param_{key}'] = val
        
        # Add notes if provided
        if notes:
            record['notes'] = notes
        
        # Append to CSV
        df_record = pd.DataFrame([record])
        
        if Path(ModelTracker.PERFORMANCE_FILE).exists():
            df_existing = pd.read_csv(ModelTracker.PERFORMANCE_FILE)
            df_combined = pd.concat([df_existing, df_record], ignore_index=True)
        else:
            df_combined = df_record
        
        df_combined.to_csv(ModelTracker.PERFORMANCE_FILE, index=False)
        
        print(f"[ModelTracker] Recorded {model_name} performance:")
        print(f"  Timestamp: {record['timestamp']}")
        print(f"  Metrics: {metrics}")
        if params:
            print(f"  Params: {params}")
    
    @staticmethod
    def get_performance_history(
        model_name: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Retrieve performance history.
        
        Parameters
        ----------
        model_name : str, optional
            Filter by specific model name. If None, returns all records.
        
        Returns
        -------
        pd.DataFrame
            Performance history with all recorded metrics
        """
        if not Path(ModelTracker.PERFORMANCE_FILE).exists():
            print("[ModelTracker] No performance history found.")
            return pd.DataFrame()
        
        df = pd.read_csv(ModelTracker.PERFORMANCE_FILE)
        
        if model_name:
            df = df[df['model_name'] == model_name]
        
        return df.sort_values('timestamp', ascending=False).reset_index(drop=True)
    
    @staticmethod
    def get_best_model(
        metric: str = 'R2',
        higher_is_better: bool = True
    ) -> Dict[str, Any]:
        """
        Get best performing model based on a metric.
        
        Parameters
        ----------
        metric : str
            Metric column to compare (e.g., 'R2', 'RMSE', 'MAE')
        higher_is_better : bool
            If True, maximize metric; if False, minimize metric
        
        Returns
        -------
        Dict[str, Any]
            Best model record
        """
        df = ModelTracker.get_performance_history()
        
        if df.empty:
            print("[ModelTracker] No performance history found.")
            return {}
        
        if metric not in df.columns:
            print(f"[ModelTracker] Metric '{metric}' not found in records.")
            return {}
        
        if higher_is_better:
            best_idx = df[metric].idxmax()
        else:
            best_idx = df[metric].idxmin()
        
        best_record = df.loc[best_idx].to_dict()
        
        print(f"\n[ModelTracker] Best Model:")
        print(f"  Model: {best_record['model_name']}")
        print(f"  {metric}: {best_record[metric]:.4f}")
        print(f"  Timestamp: {best_record['timestamp']}")
        
        return best_record
    
    @staticmethod
    def print_summary() -> None:
        """Print summary of all recorded model performances."""
        df = ModelTracker.get_performance_history()
        
        if df.empty:
            print("[ModelTracker] No performance history found.")
            return
        
        print("\n" + "="*80)
        print("MODEL PERFORMANCE HISTORY")
        print("="*80)
        print(df.to_string(index=False))
        print("="*80 + "\n")
    
    @staticmethod
    def clear_history(confirm: bool = True) -> None:
        """
        Clear all recorded model performance history.
        
        Parameters
        ----------
        confirm : bool
            If True, ask for confirmation before clearing
        
        Returns
        -------
        None
        """
        if not Path(ModelTracker.PERFORMANCE_FILE).exists():
            print("[ModelTracker] No performance history to clear.")
            return
        
        if confirm:
            response = input("[ModelTracker] Delete all performance history? (yes/no): ").strip().lower()
            if response != 'yes':
                print("[ModelTracker] Clear cancelled.")
                return
        
        Path(ModelTracker.PERFORMANCE_FILE).unlink()
        print("[ModelTracker] Performance history cleared.")


def save_model(model, filepath: str) -> None:
    """
    Save trained model to disk using joblib.
    
    Parameters
    ----------
    model : object
        Trained model object
    filepath : str
        Path to save model (e.g., 'models/ridge_model.pkl')
    
    Returns
    -------
    None
    """
    try:
        import joblib
    except ImportError:
        raise ImportError("joblib is required. Install with: pip install joblib")
    
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, filepath)
    print(f"[Utils] Model saved -> {filepath}")


def load_model(filepath: str):
    """
    Load trained model from disk.
    
    Parameters
    ----------
    filepath : str
        Path to saved model file
    
    Returns
    -------
    object
        Loaded model object
    """
    try:
        import joblib
    except ImportError:
        raise ImportError("joblib is required. Install with: pip install joblib")
    
    if not Path(filepath).exists():
        raise FileNotFoundError(f"Model file not found: {filepath}")
    
    model = joblib.load(filepath)
    print(f"[Utils] Model loaded <- {filepath}")
    return model


def save_preprocessor(preprocessor, filepath: str) -> None:
    """
    Save fitted preprocessor (scaler, imputer, encoders) to disk.
    
    Parameters
    ----------
    preprocessor : object
        Fitted preprocessor object
    filepath : str
        Path to save preprocessor (e.g., 'models/preprocessor.pkl')
    
    Returns
    -------
    None
    """
    try:
        import joblib
    except ImportError:
        raise ImportError("joblib is required. Install with: pip install joblib")
    
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, filepath)
    print(f"[Utils] Preprocessor saved -> {filepath}")


def load_preprocessor(filepath: str):
    """
    Load fitted preprocessor from disk.
    
    Parameters
    ----------
    filepath : str
        Path to saved preprocessor file
    
    Returns
    -------
    object
        Loaded preprocessor object
    """
    try:
        import joblib
    except ImportError:
        raise ImportError("joblib is required. Install with: pip install joblib")
    
    if not Path(filepath).exists():
        raise FileNotFoundError(f"Preprocessor file not found: {filepath}")
    
    preprocessor = joblib.load(filepath)
    print(f"[Utils] Preprocessor loaded <- {filepath}")
    return preprocessor
