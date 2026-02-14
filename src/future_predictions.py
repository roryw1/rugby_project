"""
Future Match Prediction Module.

Predicts outcomes for matches that haven't happened yet using:
1. Team historical averages
2. Elo ratings
3. Head-to-head records
4. Home advantage
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from elo import build_elo_ratings_by_type, predict_match, get_team_form, get_competition_type


# Comprehensive team name standardization
TEAM_NAME_MAP = {
    # Premiership
    'Bath': 'Bath Rugby',
    'Bristol': 'Bristol Bears',
    'Bristol Rugby': 'Bristol Bears',
    'Gloucester': 'Gloucester Rugby',
    'Leicester': 'Leicester Tigers',
    'Newcastle': 'Newcastle Falcons',
    'Northampton': 'Northampton Saints',
    'Sale': 'Sale Sharks',

    # Top 14
    'Bordeaux': 'Bordeaux-Bègles',
    'Bordeaux Begles': 'Bordeaux-Bègles',
    'Castres Olympique': 'Castres',
    'Clermont Auvergne': 'Clermont',
    'Montpellier Herault': 'Montpellier',
    'Stade Francais': 'Stade Français',
    'Stade Francais Paris': 'Stade Français',
    'Stade Toulousain': 'Toulouse',

    # URC
    'Benetton Treviso': 'Benetton',
    'Gwent Dragons': 'Dragons',
    'Glasgow': 'Glasgow Warriors',
}


def standardize_team_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize team names across the dataset."""
    df = df.copy()
    df['team'] = df['team'].replace(TEAM_NAME_MAP)
    df['team_vs'] = df['team_vs'].replace(TEAM_NAME_MAP)
    return df


def get_team_historical_stats(df: pd.DataFrame, team: str, n_matches: int = 10) -> Dict:
    """
    Get historical average stats for a team (last N matches).

    This is what we use for future predictions since we don't have
    match-specific stats.
    """
    team_df = df[df['team'] == team].sort_values('game_date', ascending=False)

    if len(team_df) == 0:
        return {'error': f'Team {team} not found'}

    recent = team_df.head(n_matches)

    stats = {
        'team': team,
        'matches_analyzed': len(recent),
        'competitions': recent['competition'].unique().tolist(),
    }

    # Scoring - handle NaN values by using only valid data
    if 'tries' in recent.columns:
        tries_data = recent['tries'].dropna()
        if len(tries_data) > 0:
            stats['avg_tries'] = tries_data.mean()
            stats['std_tries'] = tries_data.std()
        else:
            # Fallback: use global average or default
            stats['avg_tries'] = 2.5  # reasonable default
            stats['std_tries'] = 1.5

    if 'tries_opp' in recent.columns:
        tries_opp_data = recent['tries_opp'].dropna()
        if len(tries_opp_data) > 0:
            stats['avg_tries_conceded'] = tries_opp_data.mean()
        else:
            stats['avg_tries_conceded'] = 2.5  # reasonable default

    # Attacking metrics
    attack_cols = ['clean_breaks', 'meters_run', 'possession', 'territory',
                   'line_breaks', 'defenders_beaten', 'offload', 'passes']
    for col in attack_cols:
        if col in recent.columns and recent[col].notna().any():
            stats[f'avg_{col}'] = recent[col].mean()

    # Set pieces
    for col in ['lineout_success_rate', 'scrum_success_rate']:
        if col in recent.columns and recent[col].notna().any():
            stats[f'avg_{col}'] = recent[col].mean()

    # Defense
    if 'tackle_success_rate' in recent.columns:
        stats['avg_tackle_success_rate'] = recent['tackle_success_rate'].mean()

    # xTries if available
    if 'xTries' in recent.columns and recent['xTries'].notna().any():
        stats['avg_xTries'] = recent['xTries'].mean()
        stats['avg_over_under'] = (recent['tries'] - recent['xTries']).mean()

    # Win/Loss record
    if 'tries_opp' in recent.columns:
        wins = (recent['tries'] > recent['tries_opp']).sum()
        losses = (recent['tries'] < recent['tries_opp']).sum()
        draws = (recent['tries'] == recent['tries_opp']).sum()
        stats['recent_record'] = f'{wins}W-{draws}D-{losses}L'
        stats['win_rate'] = wins / len(recent) if len(recent) > 0 else 0

    return stats


def predict_future_match(
    df: pd.DataFrame,
    team_a: str,
    team_b: str,
    home_team: Optional[str] = None,
    competition: Optional[str] = None,
    n_matches: int = 10,
    elo_by_type: Optional[Dict] = None
) -> Dict:
    """
    Predict outcome for a future match using historical team data.

    Unlike historical match predictions, this doesn't use match-specific
    stats - only team averages and Elo ratings.

    Args:
        df: Historical data
        team_a: First team
        team_b: Second team
        home_team: Team with home advantage (optional)
        competition: Competition context (affects Elo pool selection)
        n_matches: Number of recent matches to use for averages

    Returns:
        Dictionary with prediction details
    """
    # Standardize names
    df = standardize_team_names(df)

    # Determine competition type for Elo
    if competition:
        comp_type = get_competition_type(competition)
    else:
        # Infer from team's most common competition
        team_comps = df[df['team'] == team_a]['competition'].value_counts()
        if len(team_comps) > 0:
            comp_type = get_competition_type(team_comps.index[0])
        else:
            comp_type = 'club'

    # Get Elo ratings (use pre-built if provided, otherwise build fresh)
    if elo_by_type is None:
        elo_by_type = build_elo_ratings_by_type(df)
    ratings, history = elo_by_type[comp_type]

    # Get Elo prediction
    elo_pred = predict_match(ratings, team_a, team_b, home_team)

    # Get team historical stats
    stats_a = get_team_historical_stats(df, team_a, n_matches)
    stats_b = get_team_historical_stats(df, team_b, n_matches)

    # Get form
    form_a = get_team_form(history, team_a)
    form_b = get_team_form(history, team_b)

    # Predict expected tries using historical averages
    # Simple approach: use team's average tries, adjusted by opponent quality
    # Handle NaN by using defaults
    avg_tries_a = stats_a.get('avg_tries', 2.5)
    avg_tries_b = stats_b.get('avg_tries', 2.5)
    if pd.isna(avg_tries_a):
        avg_tries_a = 2.5
    if pd.isna(avg_tries_b):
        avg_tries_b = 2.5

    # Adjust for opponent defense (if they concede fewer, reduce expected)
    avg_conceded_a = stats_a.get('avg_tries_conceded', 2.5)
    avg_conceded_b = stats_b.get('avg_tries_conceded', 2.5)
    if pd.isna(avg_conceded_a):
        avg_conceded_a = 2.5
    if pd.isna(avg_conceded_b):
        avg_conceded_b = 2.5

    # Expected tries = (team's avg attack + opponent's avg conceded) / 2
    expected_tries_a = (avg_tries_a + avg_conceded_b) / 2
    expected_tries_b = (avg_tries_b + avg_conceded_a) / 2

    # Home advantage adjustment (+0.3 tries for home team)
    if home_team == team_a:
        expected_tries_a += 0.3
        expected_tries_b -= 0.1
    elif home_team == team_b:
        expected_tries_b += 0.3
        expected_tries_a -= 0.1

    # Calculate expected score (rough estimate)
    # Assume 60% conversion rate, 2 penalties per team
    expected_score_a = expected_tries_a * 5 + expected_tries_a * 0.6 * 2 + 2 * 3
    expected_score_b = expected_tries_b * 5 + expected_tries_b * 0.6 * 2 + 2 * 3

    prediction = {
        'match': {
            'team_a': team_a,
            'team_b': team_b,
            'home_team': home_team,
            'competition': competition,
        },
        'elo': elo_pred,
        'expected_tries': {
            team_a: round(expected_tries_a, 2),
            team_b: round(expected_tries_b, 2),
        },
        'expected_score': {
            team_a: round(expected_score_a, 0),
            team_b: round(expected_score_b, 0),
        },
        'team_stats': {
            team_a: stats_a,
            team_b: stats_b,
        },
        'form': {
            team_a: form_a,
            team_b: form_b,
        },
        'prediction': {
            'winner': elo_pred['favorite'],
            'confidence': elo_pred['favorite_prob'],
            'expected_margin': abs(expected_score_a - expected_score_b),
        }
    }

    return prediction


def get_all_teams(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Get all teams grouped by competition type."""
    df = standardize_team_names(df)

    teams_by_comp = {}
    for comp in df['competition'].unique():
        teams = sorted(df[df['competition'] == comp]['team'].unique())
        teams_by_comp[comp] = teams

    # Also group by type
    national_teams = []
    club_teams = []

    for comp, teams in teams_by_comp.items():
        comp_type = get_competition_type(comp)
        if comp_type == 'national':
            national_teams.extend(teams)
        else:
            club_teams.extend(teams)

    return {
        'by_competition': teams_by_comp,
        'national': sorted(set(national_teams)),
        'club': sorted(set(club_teams)),
    }


def format_prediction_text(prediction: Dict) -> str:
    """Format prediction as readable text."""
    match = prediction['match']
    team_a = match['team_a']
    team_b = match['team_b']
    elo = prediction['elo']
    tries = prediction['expected_tries']
    score = prediction['expected_score']
    pred = prediction['prediction']

    text = f"""
# {team_a} vs {team_b}
{"Home: " + match['home_team'] if match.get('home_team') else "Neutral Venue"}

## Win Probability (Elo-based)
- **{team_a}**: {elo['prob_a']*100:.1f}% (Elo: {elo['elo_a']:.0f})
- **{team_b}**: {elo['prob_b']*100:.1f}% (Elo: {elo['elo_b']:.0f})

## Expected Tries
- **{team_a}**: {tries[team_a]:.1f} tries
- **{team_b}**: {tries[team_b]:.1f} tries

## Expected Score
- **{team_a}**: {score[team_a]:.0f} points
- **{team_b}**: {score[team_b]:.0f} points

## Prediction
**{pred['winner']}** to win by ~{pred['expected_margin']:.0f} points
(Confidence: {pred['confidence']*100:.1f}%)
"""

    # Add form info
    form_a = prediction['form'].get(team_a, {})
    form_b = prediction['form'].get(team_b, {})

    text += f"""
## Recent Form
- **{team_a}**: {form_a.get('form', 'N/A')} (Elo trend: {form_a.get('elo_trend', 0):+.0f})
- **{team_b}**: {form_b.get('form', 'N/A')} (Elo trend: {form_b.get('elo_trend', 0):+.0f})
"""

    return text


if __name__ == '__main__':
    print('Loading data...')
    df = pd.read_csv('data/processed/rugby_features_with_opponent.csv')
    df['game_date'] = pd.to_datetime(df['game_date'])

    print('\nAvailable teams:')
    teams = get_all_teams(df)
    print(f"National: {len(teams['national'])} teams")
    print(f"Club: {len(teams['club'])} teams")

    print('\n' + '=' * 60)
    print('SAMPLE FUTURE MATCH PREDICTION')
    print('=' * 60)

    # Example: Ireland vs France (Six Nations)
    prediction = predict_future_match(
        df,
        team_a='Ireland',
        team_b='France',
        home_team='Ireland',
        competition='Six Nations'
    )

    print(format_prediction_text(prediction))

    print('\n' + '=' * 60)
    print('SAMPLE CLUB MATCH PREDICTION')
    print('=' * 60)

    # Example: Toulouse vs La Rochelle (Top 14)
    prediction = predict_future_match(
        df,
        team_a='Toulouse',
        team_b='La Rochelle',
        home_team='Toulouse',
        competition='Top 14'
    )

    print(format_prediction_text(prediction))
