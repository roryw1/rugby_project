"""
Modeling module for Rugby Expected Points project.
Focus on ensemble models for predicting tries scored.

Key findings from modeling:
- XGBoost needs features: Tree models find value in feature interactions
- Regularization is critical: gamma, reg_alpha, min_child_weight prevent overfitting
- Ensembles win: Combining XGB, LGB, Ridge gets best results (different error types)
"""

import pandas as pd
import numpy as np
import json
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, List, Tuple, Optional
from scipy.optimize import minimize

# Try importing tree models
try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

# Default data path
DATA_PATH = Path(__file__).parent.parent / 'data' / 'processed' / 'rugby_features_with_opponent.csv'
MODELS_DIR = Path(__file__).parent.parent / 'models'

# Interpretable feature set (9 features - for comparison/fallback)
CORE_FEATURES = [
    'clean_breaks',
    'possession',
    'lineout_success_rate',
    'scrum_success_rate',
    'kicks_from_hand_opp',
    'turnovers_won_opp',
    'is_top14',
    'is_urc',
    'is_six_nations',
]

# Leakage and metadata columns to exclude
LEAKAGE_COLS = ['tries', 'conversion_goals', 'penalty_goals', 'score', 'team_vs_score',
                'tries_opp', 'conversion_goals_opp', 'penalty_goals_opp', 'score_opp']
METADATA_COLS = ['team', 'team_id', 'team_vs', 'team_vs_id', 'match_id', 'game_date',
                 'players', 'competition', 'year', 'team_opp', 'team_id_opp',
                 'team_vs_opp', 'team_vs_id_opp', 'players_opp', 'competition_opp',
                 'year_opp', 'game_date_opp', 'team_vs_normalized', 'team_vs_normalized_opp']


def load_modeling_data(filepath: str = None) -> pd.DataFrame:
    """Load the processed dataset for modeling."""
    if filepath is None:
        filepath = DATA_PATH
    df = pd.read_csv(filepath)
    df['game_date'] = pd.to_datetime(df['game_date'])
    return df


def get_extended_features(df: pd.DataFrame, min_coverage: float = 0.6) -> List[str]:
    """
    Get all available numeric features (excluding leakage/metadata).
    
    Args:
        df: DataFrame with features
        min_coverage: Minimum % of non-null values required
    
    Returns:
        List of feature names
    """
    exclude = set(LEAKAGE_COLS + METADATA_COLS)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    features = []
    for col in numeric_cols:
        if col not in exclude:
            coverage = df[col].notna().mean()
            if coverage >= min_coverage:
                features.append(col)
    
    return features


def select_features(df: pd.DataFrame,
                    features: list = None,
                    min_coverage: float = 0.5) -> List[str]:
    """
    Select features for modeling based on availability.

    Args:
        df: DataFrame with features
        features: List of desired features (uses CORE_FEATURES if None)
        min_coverage: Minimum % of non-null values required

    Returns:
        List of available features meeting coverage threshold
    """
    if features is None:
        features = CORE_FEATURES

    available = []
    for feat in features:
        if feat in df.columns:
            coverage = df[feat].notna().mean()
            if coverage >= min_coverage:
                available.append(feat)

    return available


def prepare_data(df: pd.DataFrame,
                 features: list,
                 target: str = 'tries',
                 test_size: float = 0.2,
                 random_state: int = 42) -> Tuple:
    """
    Prepare train/test split for modeling.

    Returns:
        X_train, X_test, y_train, y_test
    """
    cols = features + [target]
    df_complete = df[cols].dropna()

    X = df_complete[features]
    y = df_complete[target]

    return train_test_split(X, y, test_size=test_size, random_state=random_state)


class BaselineModel:
    """Baseline model: always predict the mean."""
    def __init__(self):
        self.mean_ = None

    def fit(self, X, y):
        self.mean_ = y.mean()
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)

    def get_params(self, deep=True):
        return {}


class WeightedEnsemble:
    """
    Weighted ensemble of XGBoost, LightGBM, and Ridge.
    Weights optimized to minimize MAE on validation set.
    """
    def __init__(self, weights=None):
        self.weights = weights or [0.28, 0.27, 0.44]  # XGB, LGB, Ridge
        self.models = {}
        self.scaler = None
        self.features = None
    
    def fit(self, X, y, tune_weights=True, verbose=True):
        """Fit all component models."""
        self.features = list(X.columns)
        
        # Scale for Ridge
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Split for weight optimization
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # Train XGBoost with tuned hyperparameters
        if HAS_XGBOOST:
            if verbose:
                print("  Training XGBoost...")
            xgb_params = {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 4, 5],
                'learning_rate': [0.05, 0.1],
                'min_child_weight': [1, 3, 5],
                'subsample': [0.8, 0.9],
                'colsample_bytree': [0.8, 0.9],
                'gamma': [0, 0.1, 0.2],
                'reg_alpha': [0, 0.1, 1],
                'reg_lambda': [1, 2, 5],
            }
            xgb = RandomizedSearchCV(
                XGBRegressor(random_state=42, verbosity=0),
                xgb_params, n_iter=50, cv=3,
                scoring='neg_mean_absolute_error',
                random_state=42, n_jobs=-1
            )
            xgb.fit(X_train, y_train)
            self.models['xgb'] = xgb.best_estimator_
            if verbose:
                print(f"    Best XGB params: {xgb.best_params_}")
        
        # Train LightGBM with tuned hyperparameters
        if HAS_LIGHTGBM:
            if verbose:
                print("  Training LightGBM...")
            lgb_params = {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 4, 5, -1],
                'learning_rate': [0.05, 0.1],
                'num_leaves': [15, 31, 63],
                'min_child_samples': [5, 10, 20],
                'subsample': [0.8, 0.9],
                'colsample_bytree': [0.8, 0.9],
                'reg_alpha': [0, 0.1, 1],
                'reg_lambda': [0, 1, 5],
            }
            lgb = RandomizedSearchCV(
                LGBMRegressor(random_state=42, verbose=-1),
                lgb_params, n_iter=50, cv=3,
                scoring='neg_mean_absolute_error',
                random_state=42, n_jobs=-1
            )
            lgb.fit(X_train, y_train)
            self.models['lgb'] = lgb.best_estimator_
            if verbose:
                print(f"    Best LGB params: {lgb.best_params_}")
        
        # Train Ridge
        if verbose:
            print("  Training Ridge...")
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_train_scaled, y_train)
        self.models['ridge'] = ridge
        
        # Optimize weights
        if tune_weights and len(self.models) > 1:
            if verbose:
                print("  Optimizing ensemble weights...")
            preds = self._get_component_predictions(X_val, X_val_scaled)
            
            def ensemble_loss(weights, preds_list, y_true):
                w = np.array(weights) / np.sum(weights)
                pred = sum(w[i] * p for i, p in enumerate(preds_list))
                return mean_absolute_error(y_true, pred)
            
            preds_list = list(preds.values())
            result = minimize(
                ensemble_loss,
                [1.0] * len(preds_list),
                args=(preds_list, y_val),
                method='Nelder-Mead'
            )
            w = result.x / result.x.sum()
            self.weights = dict(zip(preds.keys(), w))
            if verbose:
                print(f"    Optimized weights: {self.weights}")
        
        # Refit on full data
        if verbose:
            print("  Refitting on full data...")
        X_scaled_full = self.scaler.fit_transform(X)
        
        if 'xgb' in self.models:
            self.models['xgb'].fit(X, y)
        if 'lgb' in self.models:
            self.models['lgb'].fit(X, y)
        if 'ridge' in self.models:
            self.models['ridge'].fit(X_scaled_full, y)
        
        return self
    
    def _get_component_predictions(self, X, X_scaled):
        """Get predictions from each component model."""
        preds = {}
        if 'xgb' in self.models:
            preds['xgb'] = self.models['xgb'].predict(X)
        if 'lgb' in self.models:
            preds['lgb'] = self.models['lgb'].predict(X)
        if 'ridge' in self.models:
            preds['ridge'] = self.models['ridge'].predict(X_scaled)
        return preds
    
    def predict(self, X):
        """Generate weighted ensemble predictions."""
        X_scaled = self.scaler.transform(X)
        preds = self._get_component_predictions(X, X_scaled)
        
        # Weighted average
        if isinstance(self.weights, dict):
            weights = self.weights
        else:
            weights = dict(zip(preds.keys(), self.weights))
        
        total_weight = sum(weights.get(k, 0) for k in preds.keys())
        ensemble_pred = sum(
            weights.get(k, 0) / total_weight * p 
            for k, p in preds.items()
        )
        return ensemble_pred
    
    def get_feature_importance(self, n_top: int = 10) -> pd.DataFrame:
        """Get feature importance from tree models or Ridge coefficients."""
        importance_data = []
        
        # XGBoost feature importance
        if 'xgb' in self.models:
            xgb_importance = self.models['xgb'].feature_importances_
            for feat, imp in zip(self.features, xgb_importance):
                importance_data.append({
                    'feature': feat,
                    'importance': imp,
                    'source': 'XGBoost'
                })
        
        # LightGBM feature importance
        if 'lgb' in self.models:
            lgb_importance = self.models['lgb'].feature_importances_
            for feat, imp in zip(self.features, lgb_importance):
                importance_data.append({
                    'feature': feat,
                    'importance': imp,
                    'source': 'LightGBM'
                })
        
        # Ridge coefficients (absolute value as importance)
        if 'ridge' in self.models:
            ridge_coef = np.abs(self.models['ridge'].coef_)
            for feat, coef in zip(self.features, ridge_coef):
                importance_data.append({
                    'feature': feat,
                    'importance': coef,
                    'source': 'Ridge'
                })
        
        df = pd.DataFrame(importance_data)
        
        # Average importance across models
        avg_importance = df.groupby('feature')['importance'].mean().reset_index()
        avg_importance = avg_importance.sort_values('importance', ascending=False)
        
        return avg_importance.head(n_top)


def evaluate_model(model, X_train, X_test, y_train, y_test, model_name: str = "Model") -> Dict:
    """Evaluate a model and return metrics."""
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    metrics = {
        'train_mae': mean_absolute_error(y_train, y_train_pred),
        'test_mae': mean_absolute_error(y_test, y_test_pred),
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
        'train_r2': r2_score(y_train, y_train_pred),
        'test_r2': r2_score(y_test, y_test_pred),
    }

    return metrics


def get_feature_importance(model, feature_names: list, model_type: str = 'linear') -> pd.DataFrame:
    """Extract feature importance from a fitted model."""
    if model_type == 'linear':
        importance = pd.DataFrame({
            'feature': feature_names,
            'coefficient': model.coef_,
            'abs_coefficient': np.abs(model.coef_)
        }).sort_values('abs_coefficient', ascending=False)
    elif model_type == 'tree':
        importance = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
    elif model_type == 'ensemble':
        importance = model.get_feature_importance()

    return importance


def train_and_save(data_path: str = None, models_dir: str = None, use_ensemble: bool = True) -> Dict:
    """
    Train the model(s) and save artifacts to disk.

    Args:
        data_path: Path to the training CSV file
        models_dir: Directory to save model artifacts
        use_ensemble: If True, train weighted ensemble; else train Ridge only

    Returns:
        Dictionary with training metrics
    """
    if data_path is None:
        data_path = DATA_PATH
    if models_dir is None:
        models_dir = MODELS_DIR

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {data_path}...")
    df = load_modeling_data(data_path)

    # Use extended features for ensemble, core features for Ridge-only
    if use_ensemble and (HAS_XGBOOST or HAS_LIGHTGBM):
        features = get_extended_features(df)
        print(f"Using {len(features)} extended features for ensemble")
    else:
        features = select_features(df, CORE_FEATURES)
        print(f"Using {len(features)} core features")
        use_ensemble = False

    # Prepare data
    X_train, X_test, y_train, y_test = prepare_data(df, features)
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # Calculate baseline
    baseline = BaselineModel().fit(X_train, y_train)
    baseline_mae = mean_absolute_error(y_test, baseline.predict(X_test))
    print(f"Baseline MAE: {baseline_mae:.3f}")

    if use_ensemble:
        print("\nTraining Weighted Ensemble (XGB + LGB + Ridge)...")
        model = WeightedEnsemble()
        model.fit(X_train, y_train, tune_weights=True, verbose=True)
        model_type = 'ensemble'
    else:
        print("\nTraining Ridge Regression...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model = Ridge(alpha=1.0)
        model.fit(X_train_scaled, y_train)
        model_type = 'ridge'
        
        # Store scaler with model for later
        model._scaler = scaler

    # Evaluate
    if use_ensemble:
        metrics = evaluate_model(model, X_train, X_test, y_train, y_test, "Ensemble")
    else:
        metrics = evaluate_model(model, X_train_scaled, X_test_scaled, y_train, y_test, "Ridge")

    improvement = (baseline_mae - metrics['test_mae']) / baseline_mae * 100

    print(f"\n{'='*60}")
    print(f"RESULTS: {'Weighted Ensemble' if use_ensemble else 'Ridge'}")
    print(f"{'='*60}")
    print(f"  Test MAE:  {metrics['test_mae']:.3f} tries")
    print(f"  Test R²:   {metrics['test_r2']:.3f}")
    print(f"  Improvement vs Baseline: {improvement:.1f}%")
    print(f"{'='*60}")

    # Get feature importance
    if use_ensemble:
        importance = model.get_feature_importance(n_top=15)
        importance_list = importance.to_dict('records')
    else:
        importance = get_feature_importance(model, features, 'linear')
        importance_list = importance.to_dict('records')

    # Save artifacts - save component models separately for portability
    features_path = models_dir / 'feature_list.json'
    metrics_path = models_dir / 'metrics.json'

    if use_ensemble:
        # Save ensemble components separately (avoids pickle class path issues)
        if 'xgb' in model.models:
            joblib.dump(model.models['xgb'], models_dir / 'xgb_model.pkl')
        if 'lgb' in model.models:
            joblib.dump(model.models['lgb'], models_dir / 'lgb_model.pkl')
        if 'ridge' in model.models:
            joblib.dump(model.models['ridge'], models_dir / 'ridge_model.pkl')
        joblib.dump(model.scaler, models_dir / 'scaler.pkl')
        
        # Save weights
        with open(models_dir / 'ensemble_weights.json', 'w') as f:
            json.dump(model.weights, f, indent=2)
    else:
        joblib.dump(model, models_dir / 'ridge_model.pkl')
        joblib.dump(model._scaler, models_dir / 'scaler.pkl')

    with open(features_path, 'w') as f:
        json.dump(features, f, indent=2)

    with open(metrics_path, 'w') as f:
        json.dump({
            **metrics,
            'model_type': 'ensemble' if use_ensemble else 'ridge',
            'n_train': len(X_train),
            'n_test': len(X_test),
            'n_features': len(features),
            'baseline_mae': baseline_mae,
            'improvement_vs_baseline': improvement,
            'weights': model.weights if use_ensemble else None,
            'feature_importance': importance_list
        }, f, indent=2)

    print(f"\nSaved model components to {models_dir}")
    print(f"Saved features to {features_path}")
    print(f"Saved metrics to {metrics_path}")

    return metrics


def load_model(models_dir: str = None) -> Tuple[object, object, List[str], Dict]:
    """
    Load saved model artifacts.

    Args:
        models_dir: Directory containing model artifacts

    Returns:
        Tuple of (model, scaler, feature_list, metrics)
    """
    if models_dir is None:
        models_dir = MODELS_DIR

    models_dir = Path(models_dir)

    features_path = models_dir / 'feature_list.json'
    metrics_path = models_dir / 'metrics.json'
    scaler_path = models_dir / 'scaler.pkl'
    weights_path = models_dir / 'ensemble_weights.json'

    if not features_path.exists():
        raise FileNotFoundError(
            f"Model not found at {models_dir}. "
            "Run `python -m src.models train` to train and save the model first."
        )

    with open(features_path, 'r') as f:
        features = json.load(f)

    with open(metrics_path, 'r') as f:
        metrics = json.load(f)

    scaler = joblib.load(scaler_path) if scaler_path.exists() else None
    
    # Check if ensemble or single model
    if weights_path.exists():
        # Load ensemble components
        with open(weights_path, 'r') as f:
            weights = json.load(f)
        
        model = WeightedEnsemble(weights=weights)
        model.features = features
        model.scaler = scaler
        model.models = {}
        
        xgb_path = models_dir / 'xgb_model.pkl'
        lgb_path = models_dir / 'lgb_model.pkl'
        ridge_path = models_dir / 'ridge_model.pkl'
        
        if xgb_path.exists():
            model.models['xgb'] = joblib.load(xgb_path)
        if lgb_path.exists():
            model.models['lgb'] = joblib.load(lgb_path)
        if ridge_path.exists():
            model.models['ridge'] = joblib.load(ridge_path)
    else:
        # Load single Ridge model
        ridge_path = models_dir / 'ridge_model.pkl'
        if ridge_path.exists():
            model = joblib.load(ridge_path)
            model._scaler = scaler
        else:
            # Fallback: try old format
            old_model_path = models_dir / 'best_model.pkl'
            if old_model_path.exists():
                model = joblib.load(old_model_path)
            else:
                raise FileNotFoundError(f"No model found in {models_dir}")

    return model, scaler, features, metrics


def predict_tries(df: pd.DataFrame, model=None, scaler=None, features=None) -> np.ndarray:
    """
    Predict expected tries for given data.

    Args:
        df: DataFrame with feature columns
        model: Trained model (loads from disk if None)
        scaler: Fitted scaler (loads from disk if None)
        features: Feature list (loads from disk if None)

    Returns:
        Array of predicted tries
    """
    if model is None or features is None:
        model, scaler, features, _ = load_model()

    # Get features, fill missing with median/0
    X = df[features].copy() if all(f in df.columns for f in features) else pd.DataFrame()
    
    for col in features:
        if col not in X.columns:
            X[col] = 0.0
        else:
            median_val = X[col].median() if X[col].notna().any() else 0.0
            X[col] = X[col].fillna(median_val).astype(float)

    # Ensemble handles its own scaling
    if isinstance(model, WeightedEnsemble):
        return model.predict(X)
    elif scaler is not None:
        X_scaled = scaler.transform(X)
        return model.predict(X_scaled)
    else:
        return model.predict(X)


def get_top_drivers(model=None, features=None, n: int = 5) -> pd.DataFrame:
    """
    Get top N feature drivers from the model.

    Args:
        model: Trained model (loads from disk if None)
        features: Feature list (loads from disk if None)
        n: Number of top features to return

    Returns:
        DataFrame with top features and their importance
    """
    if model is None or features is None:
        model, _, features, metrics = load_model()
    else:
        _, _, _, metrics = load_model()

    # Use stored feature importance from metrics
    if 'feature_importance' in metrics:
        importance = pd.DataFrame(metrics['feature_importance'])
        return importance.head(n)

    # Fallback: compute from model
    if isinstance(model, WeightedEnsemble):
        return model.get_feature_importance(n_top=n)
    elif hasattr(model, 'coef_'):
        importance = pd.DataFrame({
            'feature': features,
            'importance': np.abs(model.coef_)
        }).sort_values('importance', ascending=False)
        return importance.head(n)
    
    return pd.DataFrame()


if __name__ == '__main__':
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == 'train':
        use_ensemble = '--ridge-only' not in sys.argv
        print("Training and saving model...")
        train_and_save(use_ensemble=use_ensemble)
    else:
        print("Loading data...")
        df = load_modeling_data()

        print(f"Records: {len(df)}")

        # Show available features
        extended = get_extended_features(df)
        print(f"\nExtended features available: {len(extended)}")
        
        core = select_features(df)
        print(f"Core features available: {len(core)}")

        print("\nTo train and save the model, run:")
        print("  python -m src.models train")
        print("\nTo train Ridge-only (faster, interpretable):")
        print("  python -m src.models train --ridge-only")
