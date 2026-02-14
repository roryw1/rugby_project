"""
Team Analysis Module.

Provides team profiles, over/under performance analysis, and match insights.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path


def load_data_and_model():
    """Load processed data and trained model."""
    df = pd.read_csv('data/processed/rugby_features_with_opponent.csv')
    df['game_date'] = pd.to_datetime(df['game_date'])
    return df


def calculate_expected_tries(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add expected tries column using the saved ensemble model.
    """
    from models import load_model, predict_tries
    
    try:
        # Load the saved ensemble model
        model, scaler, features, metrics = load_model()
        
        # Get rows that have all required features
        available = [f for f in features if f in df.columns]
        
        if len(available) < len(features) * 0.8:
            # Fallback if too many features missing - use simple approach
            return _calculate_expected_tries_fallback(df)
        
        # Get complete cases for the features we need
        mask = df[available + ['tries']].notna().all(axis=1)
        df_complete = df[mask].copy()
        
        if len(df_complete) == 0:
            return _calculate_expected_tries_fallback(df)
        
        # Use the saved model to predict
        df_complete['xTries'] = predict_tries(df_complete, model, scaler, features)
        df_complete['tries_diff'] = df_complete['tries'] - df_complete['xTries']
        
        return df_complete
        
    except (FileNotFoundError, Exception) as e:
        # Fallback if model not found
        print(f"Warning: Could not load saved model ({e}), using fallback")
        return _calculate_expected_tries_fallback(df)


def _calculate_expected_tries_fallback(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fallback: calculate xTries with a simple Ridge model if saved model unavailable.
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    
    features = [
        'clean_breaks', 'possession',
        'lineout_success_rate', 'scrum_success_rate',
        'kicks_from_hand_opp', 'turnovers_won_opp',
        'is_top14', 'is_urc', 'is_six_nations',
    ]

    available = [f for f in features if f in df.columns and df[f].notna().mean() > 0.5]

    # Get complete cases
    mask = df[available + ['tries']].notna().all(axis=1)
    df_complete = df[mask].copy()

    if len(df_complete) == 0:
        return df.copy()

    # Fit simple model on all data
    X = df_complete[available]
    y = df_complete['tries']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = Ridge(alpha=1.0)
    model.fit(X_scaled, y)

    # Predict expected tries
    df_complete['xTries'] = model.predict(X_scaled)
    df_complete['tries_diff'] = df_complete['tries'] - df_complete['xTries']

    return df_complete


def get_team_profile(df: pd.DataFrame, team: str) -> Dict:
    """
    Get comprehensive profile for a team.

    Returns attacking style, defensive metrics, over/under performance, etc.
    """
    team_df = df[df['team'] == team]

    if len(team_df) == 0:
        return {'error': f'Team {team} not found'}

    # Basic stats
    profile = {
        'team': team,
        'matches': len(team_df),
        'competitions': team_df['competition'].unique().tolist(),
    }

    # Scoring
    profile['avg_tries'] = team_df['tries'].mean()
    profile['avg_tries_conceded'] = team_df['tries_opp'].mean() if 'tries_opp' in team_df else None
    profile['total_tries'] = team_df['tries'].sum()

    # Expected tries analysis
    if 'xTries' in team_df.columns:
        profile['avg_xTries'] = team_df['xTries'].mean()
        profile['avg_tries_diff'] = team_df['tries_diff'].mean()
        profile['over_under'] = 'Over' if profile['avg_tries_diff'] > 0.1 else (
            'Under' if profile['avg_tries_diff'] < -0.1 else 'As Expected'
        )

    # Attacking metrics
    for col in ['clean_breaks', 'meters_run', 'possession', 'territory']:
        if col in team_df.columns:
            profile[f'avg_{col}'] = team_df[col].mean()

    # Set pieces
    for col in ['lineout_success_rate', 'scrum_success_rate']:
        if col in team_df.columns:
            profile[f'avg_{col}'] = team_df[col].mean()

    # Recent form (last 5 matches)
    recent = team_df.sort_values('game_date').tail(5)
    if 'tries_opp' in recent.columns:
        wins = (recent['tries'] > recent['tries_opp']).sum()
        losses = (recent['tries'] < recent['tries_opp']).sum()
        draws = (recent['tries'] == recent['tries_opp']).sum()
        profile['recent_form'] = f'{wins}W-{draws}D-{losses}L'

    return profile


def get_over_under_teams(df: pd.DataFrame, min_matches: int = 10) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Find teams that consistently over or under-perform their xTries.

    Returns:
        Tuple of (overperformers_df, underperformers_df)
    """
    if 'xTries' not in df.columns:
        df = calculate_expected_tries(df)

    # Aggregate by team
    team_stats = df.groupby('team').agg({
        'tries': 'mean',
        'xTries': 'mean',
        'tries_diff': 'mean',
        'match_id': 'count'
    }).rename(columns={'match_id': 'matches'})

    # Filter to teams with enough matches
    team_stats = team_stats[team_stats['matches'] >= min_matches]

    # Calculate consistency (std of over/under)
    consistency = df.groupby('team')['tries_diff'].std()
    team_stats['consistency'] = consistency

    # Sort
    team_stats = team_stats.sort_values('tries_diff', ascending=False)

    # Overperformers (score more than expected)
    over = team_stats[team_stats['tries_diff'] > 0.1].copy()
    over['type'] = 'Overperformer'

    # Underperformers (score less than expected)
    under = team_stats[team_stats['tries_diff'] < -0.1].copy()
    under['type'] = 'Underperformer'

    return over, under


def get_head_to_head(df: pd.DataFrame, team_a: str, team_b: str) -> Dict:
    """
    Get head-to-head history between two teams.
    """
    # Find matches where team_a played team_b
    h2h = df[(df['team'] == team_a) & (df['team_vs'] == team_b)]

    if len(h2h) == 0:
        return {'matches': 0, 'message': f'No head-to-head record found'}

    results = {
        'matches': len(h2h),
        'team_a': team_a,
        'team_b': team_b,
    }

    if 'tries_opp' in h2h.columns:
        wins_a = (h2h['tries'] > h2h['tries_opp']).sum()
        wins_b = (h2h['tries'] < h2h['tries_opp']).sum()
        draws = (h2h['tries'] == h2h['tries_opp']).sum()

        results['wins_a'] = wins_a
        results['wins_b'] = wins_b
        results['draws'] = draws
        results['summary'] = f'{team_a} {wins_a}-{draws}-{wins_b} {team_b}'

    results['avg_tries_a'] = h2h['tries'].mean()
    if 'tries_opp' in h2h.columns:
        results['avg_tries_b'] = h2h['tries_opp'].mean()

    # Recent matches
    recent = h2h.sort_values('game_date').tail(3)
    results['recent_matches'] = []
    for _, match in recent.iterrows():
        results['recent_matches'].append({
            'date': match['game_date'].strftime('%Y-%m-%d'),
            'score': f"{match['tries']}-{match.get('tries_opp', '?')}",
        })

    return results


def get_competition_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Get statistics by competition.
    """
    stats = df.groupby('competition').agg({
        'tries': ['mean', 'std', 'sum'],
        'match_id': 'nunique',
        'clean_breaks': 'mean',
        'possession': 'mean',
    }).round(2)

    stats.columns = ['avg_tries', 'std_tries', 'total_tries', 'matches',
                     'avg_clean_breaks', 'avg_possession']

    return stats.sort_values('avg_tries', ascending=False)


def generate_match_preview_data(
    df: pd.DataFrame,
    team_a: str,
    team_b: str,
    home_team: Optional[str] = None
) -> Dict:
    """
    Generate all data needed for a match preview.

    This is the raw data that can be passed to an LLM for narrative generation.
    """
    from elo import build_elo_ratings, predict_match, get_team_form

    # Calculate xTries if not already done
    if 'xTries' not in df.columns:
        df = calculate_expected_tries(df)

    # Build Elo ratings
    ratings, history = build_elo_ratings(df)

    # Elo prediction
    elo_pred = predict_match(ratings, team_a, team_b, home_team)

    # Team profiles
    profile_a = get_team_profile(df, team_a)
    profile_b = get_team_profile(df, team_b)

    # Form
    form_a = get_team_form(history, team_a)
    form_b = get_team_form(history, team_b)

    # Head to head
    h2h = get_head_to_head(df, team_a, team_b)

    # Compile preview data
    preview = {
        'match': {
            'team_a': team_a,
            'team_b': team_b,
            'home_team': home_team,
        },
        'elo': elo_pred,
        'profiles': {
            team_a: profile_a,
            team_b: profile_b,
        },
        'form': {
            team_a: form_a,
            team_b: form_b,
        },
        'head_to_head': h2h,
    }

    return preview


if __name__ == '__main__':
    print('Loading data...')
    df = load_data_and_model()

    print('Calculating expected tries...')
    df = calculate_expected_tries(df)

    print('\n' + '=' * 60)
    print('OVER/UNDER PERFORMANCE ANALYSIS')
    print('=' * 60)

    over, under = get_over_under_teams(df, min_matches=5)

    print('\nTop 10 OVERPERFORMERS (score more than expected):')
    print(over.head(10).to_string())

    print('\nTop 10 UNDERPERFORMERS (score less than expected):')
    print(under.head(10).to_string())

    print('\n' + '=' * 60)
    print('COMPETITION STATISTICS')
    print('=' * 60)
    comp_stats = get_competition_stats(df)
    print(comp_stats.to_string())

    print('\n' + '=' * 60)
    print('SAMPLE TEAM PROFILE: Ireland')
    print('=' * 60)
    profile = get_team_profile(df, 'Ireland')
    for k, v in profile.items():
        print(f'  {k}: {v}')
