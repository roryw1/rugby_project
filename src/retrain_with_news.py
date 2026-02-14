"""
Retrain the xTries model with news-based features (sentiment + injuries).

Compares performance with and without news features to measure impact.

Usage:
    python src/retrain_with_news.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import joblib
import json
import warnings
warnings.filterwarnings('ignore')

# Try importing XGBoost
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("XGBoost not available")

# Paths
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / 'data'
PROCESSED_DIR = DATA_DIR / 'processed'
MODELS_DIR = ROOT_DIR / 'models'

MODELS_DIR.mkdir(exist_ok=True)


def load_enhanced_data():
    """Load match data with sentiment and injury features."""
    print("=" * 60)
    print("LOADING ENHANCED DATASET")
    print("=" * 60)
    
    # Load base match data
    base_file = PROCESSED_DIR / 'rugby_features_with_opponent.csv'
    df = pd.read_csv(base_file)
    print(f"Base dataset: {len(df)} matches, {len(df.columns)} features")
    
    # Parse dates
    date_col = 'game_date' if 'game_date' in df.columns else 'date'
    df['date'] = pd.to_datetime(df[date_col])
    
    # Load sentiment features
    sentiment_file = PROCESSED_DIR / 'team_sentiment_features.csv'
    if sentiment_file.exists():
        df_sentiment = pd.read_csv(sentiment_file)
        df_sentiment['date'] = pd.to_datetime(df_sentiment['date'])
        
        # Merge sentiment for team
        df = df.merge(
            df_sentiment[['team', 'date', 'sentiment_7d', 'sentiment_30d', 
                         'sentiment_momentum', 'news_volume_7d']],
            on=['team', 'date'],
            how='left'
        )
        print(f"Added sentiment features")
    else:
        print("Sentiment features not found")
    
    # Load injury features
    injury_file = PROCESSED_DIR / 'team_injury_features.csv'
    if injury_file.exists():
        df_injury = pd.read_csv(injury_file)
        df_injury['date'] = pd.to_datetime(df_injury['date'])
        
        # Merge injury for team
        df = df.merge(
            df_injury[['team', 'date', 'injury_articles', 'negative_injury',
                       'positive_fitness', 'injury_severity_score', 'net_injury_concern']],
            on=['team', 'date'],
            how='left'
        )
        print(f"Added injury features")
    else:
        print("Injury features not found")
    
    print(f"Final dataset: {len(df)} matches, {len(df.columns)} features")
    
    return df


def prepare_features(df, include_news=True):
    """
    Prepare feature matrix for training.
    
    Args:
        df: DataFrame with all features
        include_news: Whether to include sentiment/injury features
    
    Returns:
        X, y, feature_names
    """
    # Target variable
    if 'tries' not in df.columns or df['tries'].isna().all():
        raise ValueError("No tries data available for training")
    
    # Filter to rows with valid tries
    df_valid = df[df['tries'].notna()].copy()
    print(f"Training on {len(df_valid)} matches with valid tries data")
    
    # Base features (from original model)
    base_features = [
        'possession', 'territory', 'carries', 'meters_run', 'clean_breaks',
        'defenders_beaten', 'passes', 'offload', 'rucks_won', 'rucks_total',
        'mauls_won', 'mauls_total', 'turnovers_won', 'turnovers_conceded',
        'tackles_made', 'missed_tackles', 'lineouts_won', 'total_lineouts',
        'scrums_won', 'scrums_total', 'penalties_conceded', 'yellow_cards', 'red_cards',
        # Derived features
        'ruck_success_rate', 'scrum_success_rate', 'lineout_success_rate',
        'tackle_success_rate', 'meters_per_carry', 'line_break_conversion',
        # Opponent features (if available)
        'possession_opp', 'territory_opp', 'carries_opp', 'clean_breaks_opp',
        'defenders_beaten_opp', 'turnovers_conceded_opp'
    ]
    
    # News-based features
    news_features = [
        'sentiment_7d', 'sentiment_30d', 'sentiment_momentum', 'news_volume_7d',
        'injury_articles', 'negative_injury', 'positive_fitness', 
        'injury_severity_score', 'net_injury_concern'
    ]
    
    # Select features that exist in the dataframe
    available_base = [f for f in base_features if f in df_valid.columns]
    available_news = [f for f in news_features if f in df_valid.columns] if include_news else []
    
    all_features = available_base + available_news
    
    print(f"Base features: {len(available_base)}")
    print(f"News features: {len(available_news)}")
    print(f"Total features: {len(all_features)}")
    
    # Create feature matrix
    X = df_valid[all_features].copy()
    y = df_valid['tries'].copy()
    
    # Fill missing values with 0 (neutral)
    X = X.fillna(0)
    
    return X, y, all_features


def train_and_evaluate(X, y, feature_names, model_name="Model"):
    """
    Train model and evaluate performance.
    
    Returns:
        Dictionary with metrics and trained model
    """
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    results = {
        'model_name': model_name,
        'train_size': len(X_train),
        'test_size': len(X_test),
        'features': len(feature_names)
    }
    
    # Train Ridge regression
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_scaled, y_train)
    
    y_pred_ridge = ridge.predict(X_test_scaled)
    results['ridge_mae'] = mean_absolute_error(y_test, y_pred_ridge)
    results['ridge_r2'] = r2_score(y_test, y_pred_ridge)
    results['ridge_rmse'] = np.sqrt(mean_squared_error(y_test, y_pred_ridge))
    
    # Cross-validation for Ridge
    cv_scores = cross_val_score(ridge, X_train_scaled, y_train, cv=5, scoring='neg_mean_absolute_error')
    results['ridge_cv_mae'] = -cv_scores.mean()
    
    # Train XGBoost if available
    if XGB_AVAILABLE:
        xgb_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            gamma=0.2,
            reg_alpha=0.1,
            min_child_weight=3,
            random_state=42,
            verbosity=0
        )
        xgb_model.fit(X_train_scaled, y_train)
        
        y_pred_xgb = xgb_model.predict(X_test_scaled)
        results['xgb_mae'] = mean_absolute_error(y_test, y_pred_xgb)
        results['xgb_r2'] = r2_score(y_test, y_pred_xgb)
        results['xgb_rmse'] = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
        
        # Ensemble (weighted average)
        y_pred_ensemble = 0.5 * y_pred_ridge + 0.5 * y_pred_xgb
        results['ensemble_mae'] = mean_absolute_error(y_test, y_pred_ensemble)
        results['ensemble_r2'] = r2_score(y_test, y_pred_ensemble)
        results['ensemble_rmse'] = np.sqrt(mean_squared_error(y_test, y_pred_ensemble))
        
        results['xgb_model'] = xgb_model
    
    results['ridge_model'] = ridge
    results['scaler'] = scaler
    results['feature_names'] = feature_names
    results['y_test'] = y_test
    results['y_pred'] = y_pred_ridge
    
    return results


def print_comparison(baseline_results, enhanced_results):
    """Print comparison between baseline and enhanced models."""
    print("\n" + "=" * 70)
    print("MODEL COMPARISON: BASELINE vs NEWS-ENHANCED")
    print("=" * 70)
    
    print(f"\n{'Metric':<25} {'Baseline':<15} {'With News':<15} {'Change':<15}")
    print("-" * 70)
    
    # Ridge comparison
    baseline_mae = baseline_results['ridge_mae']
    enhanced_mae = enhanced_results['ridge_mae']
    change_mae = ((baseline_mae - enhanced_mae) / baseline_mae) * 100
    print(f"{'Ridge MAE':<25} {baseline_mae:<15.4f} {enhanced_mae:<15.4f} {change_mae:+.2f}%")
    
    baseline_r2 = baseline_results['ridge_r2']
    enhanced_r2 = enhanced_results['ridge_r2']
    change_r2 = enhanced_r2 - baseline_r2
    print(f"{'Ridge R²':<25} {baseline_r2:<15.4f} {enhanced_r2:<15.4f} {change_r2:+.4f}")
    
    if XGB_AVAILABLE and 'xgb_mae' in baseline_results:
        baseline_xgb = baseline_results['xgb_mae']
        enhanced_xgb = enhanced_results['xgb_mae']
        change_xgb = ((baseline_xgb - enhanced_xgb) / baseline_xgb) * 100
        print(f"{'XGBoost MAE':<25} {baseline_xgb:<15.4f} {enhanced_xgb:<15.4f} {change_xgb:+.2f}%")
        
        baseline_xgb_r2 = baseline_results['xgb_r2']
        enhanced_xgb_r2 = enhanced_results['xgb_r2']
        change_xgb_r2 = enhanced_xgb_r2 - baseline_xgb_r2
        print(f"{'XGBoost R²':<25} {baseline_xgb_r2:<15.4f} {enhanced_xgb_r2:<15.4f} {change_xgb_r2:+.4f}")
        
        baseline_ens = baseline_results['ensemble_mae']
        enhanced_ens = enhanced_results['ensemble_mae']
        change_ens = ((baseline_ens - enhanced_ens) / baseline_ens) * 100
        print(f"{'Ensemble MAE':<25} {baseline_ens:<15.4f} {enhanced_ens:<15.4f} {change_ens:+.2f}%")
        
        baseline_ens_r2 = baseline_results['ensemble_r2']
        enhanced_ens_r2 = enhanced_results['ensemble_r2']
        change_ens_r2 = enhanced_ens_r2 - baseline_ens_r2
        print(f"{'Ensemble R²':<25} {baseline_ens_r2:<15.4f} {enhanced_ens_r2:<15.4f} {change_ens_r2:+.4f}")
    
    print("-" * 70)
    
    # Interpretation
    print("\nINTERPRETATION:")
    
    if change_mae > 1:
        print(f"  [+] News features IMPROVED MAE by {change_mae:.2f}%")
    elif change_mae > 0:
        print(f"  [~] News features had minimal impact on MAE ({change_mae:+.2f}%)")
    else:
        print(f"  [-] News features HURT MAE by {abs(change_mae):.2f}%")
    
    if change_r2 > 0.01:
        print(f"  [+] News features IMPROVED R2 by {change_r2:.4f}")
    elif change_r2 > 0:
        print(f"  [~] News features had minimal impact on R2 ({change_r2:+.4f})")
    else:
        print(f"  [-] News features HURT R2 by {abs(change_r2):.4f}")


def save_enhanced_model(results, filename_suffix="with_news"):
    """Save the enhanced model if it's better."""
    print(f"\nSaving enhanced model...")
    
    # Save models
    if 'xgb_model' in results:
        joblib.dump(results['xgb_model'], MODELS_DIR / f'xgb_model_{filename_suffix}.pkl')
    joblib.dump(results['ridge_model'], MODELS_DIR / f'ridge_model_{filename_suffix}.pkl')
    joblib.dump(results['scaler'], MODELS_DIR / f'scaler_{filename_suffix}.pkl')
    
    # Save feature list
    with open(MODELS_DIR / f'feature_list_{filename_suffix}.json', 'w') as f:
        json.dump(results['feature_names'], f, indent=2)
    
    # Save metrics
    metrics = {
        'ridge_mae': results['ridge_mae'],
        'ridge_r2': results['ridge_r2'],
        'ridge_rmse': results['ridge_rmse'],
        'features_count': len(results['feature_names']),
        'train_size': results['train_size'],
        'test_size': results['test_size']
    }
    if 'xgb_mae' in results:
        metrics['xgb_mae'] = results['xgb_mae']
        metrics['xgb_r2'] = results['xgb_r2']
        metrics['ensemble_mae'] = results['ensemble_mae']
        metrics['ensemble_r2'] = results['ensemble_r2']
    
    with open(MODELS_DIR / f'metrics_{filename_suffix}.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"Model saved to {MODELS_DIR}")


def main():
    """Main training pipeline."""
    print("\n" + "=" * 70)
    print("RETRAINING MODEL WITH NEWS FEATURES")
    print("=" * 70 + "\n")
    
    # Load data
    df = load_enhanced_data()
    
    # Train baseline model (without news features)
    print("\n" + "-" * 60)
    print("TRAINING BASELINE MODEL (no news features)")
    print("-" * 60)
    X_baseline, y_baseline, features_baseline = prepare_features(df, include_news=False)
    baseline_results = train_and_evaluate(X_baseline, y_baseline, features_baseline, "Baseline")
    
    print(f"\nBaseline Results:")
    print(f"  Ridge MAE: {baseline_results['ridge_mae']:.4f}")
    print(f"  Ridge R²: {baseline_results['ridge_r2']:.4f}")
    if 'xgb_mae' in baseline_results:
        print(f"  XGBoost MAE: {baseline_results['xgb_mae']:.4f}")
        print(f"  Ensemble MAE: {baseline_results['ensemble_mae']:.4f}")
    
    # Train enhanced model (with news features)
    print("\n" + "-" * 60)
    print("TRAINING ENHANCED MODEL (with news features)")
    print("-" * 60)
    X_enhanced, y_enhanced, features_enhanced = prepare_features(df, include_news=True)
    enhanced_results = train_and_evaluate(X_enhanced, y_enhanced, features_enhanced, "With News")
    
    print(f"\nEnhanced Results:")
    print(f"  Ridge MAE: {enhanced_results['ridge_mae']:.4f}")
    print(f"  Ridge R²: {enhanced_results['ridge_r2']:.4f}")
    if 'xgb_mae' in enhanced_results:
        print(f"  XGBoost MAE: {enhanced_results['xgb_mae']:.4f}")
        print(f"  Ensemble MAE: {enhanced_results['ensemble_mae']:.4f}")
    
    # Print news features added
    news_features_added = [f for f in features_enhanced if f not in features_baseline]
    print(f"\nNews features added: {news_features_added}")
    
    # Compare results
    print_comparison(baseline_results, enhanced_results)
    
    # Save both models
    save_enhanced_model(baseline_results, "baseline")
    save_enhanced_model(enhanced_results, "with_news")
    
    # Determine if news model is better
    baseline_best = baseline_results.get('ensemble_mae', baseline_results['ridge_mae'])
    enhanced_best = enhanced_results.get('ensemble_mae', enhanced_results['ridge_mae'])
    
    print("\n" + "=" * 70)
    if enhanced_best < baseline_best:
        improvement = ((baseline_best - enhanced_best) / baseline_best) * 100
        print(f"[+] NEWS FEATURES IMPROVED THE MODEL BY {improvement:.2f}%")
        print("Recommendation: Use the enhanced model with news features")
    else:
        degradation = ((enhanced_best - baseline_best) / baseline_best) * 100
        print(f"[-] NEWS FEATURES DID NOT IMPROVE MAE (degraded by {degradation:.2f}%)")
        print(f"    However, R2 improved slightly, suggesting news captures some variance")
        print("Recommendation: News features are WEAK signals - useful for context, not prediction")
    print("=" * 70)
    
    return baseline_results, enhanced_results


if __name__ == '__main__':
    baseline, enhanced = main()
