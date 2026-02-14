"""
Elo Rating System for Rugby Teams.

Calculates team strength ratings that evolve over time based on match results.
Used for match previews and predictions.

Note: National teams and club teams are tracked separately since they
rarely play each other directly.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, List
from pathlib import Path


# Elo configuration
INITIAL_ELO = 1500
K_FACTOR = 32  # How much ratings change per match
HOME_ADVANTAGE = 50  # Elo points advantage for home team
MARGIN_MULTIPLIER = 0.01  # How much margin of victory affects rating change

# Competition categories
NATIONAL_COMPETITIONS = ['Six Nations', 'Rugby World Cup', 'Autumn Internationals', 'Summer Tour']
CLUB_COMPETITIONS = ['Top 14', 'Premiership', 'URC', 'Champions Cup', 'Challenge Cup']


def get_competition_type(competition: str) -> str:
    """Determine if a competition is national or club level."""
    if competition in NATIONAL_COMPETITIONS:
        return 'national'
    elif competition in CLUB_COMPETITIONS:
        return 'club'
    else:
        # Default to club for unknown competitions
        return 'club'


def get_teams_by_type(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Get lists of national and club teams from the data."""
    national_teams = set()
    club_teams = set()
    
    for _, row in df.iterrows():
        comp_type = get_competition_type(row.get('competition', ''))
        team = row.get('team', '')
        if team:
            if comp_type == 'national':
                national_teams.add(team)
            else:
                club_teams.add(team)
    
    return {
        'national': sorted(list(national_teams)),
        'club': sorted(list(club_teams))
    }


def expected_score(rating_a: float, rating_b: float) -> float:
    """Calculate expected score (probability of winning) for team A."""
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


def calculate_elo_change(
    winner_rating: float,
    loser_rating: float,
    margin: int,
    k: float = K_FACTOR
) -> float:
    """
    Calculate Elo rating change after a match.

    Args:
        winner_rating: Current Elo of winning team
        loser_rating: Current Elo of losing team
        margin: Point margin of victory
        k: K-factor controlling rating volatility

    Returns:
        Points to add to winner (subtract from loser)
    """
    expected = expected_score(winner_rating, loser_rating)

    # Margin multiplier - bigger wins = bigger rating changes
    margin_factor = 1 + MARGIN_MULTIPLIER * margin

    return k * margin_factor * (1 - expected)


def build_elo_ratings(
    df: pd.DataFrame,
    initial_elo: float = INITIAL_ELO,
    competition_type: Optional[str] = None
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    Build Elo ratings from historical match data.

    Args:
        df: DataFrame with match data (must have team, team_vs, tries, tries_opp, game_date)
        initial_elo: Starting rating for new teams
        competition_type: Filter to 'national' or 'club' only (None = all)

    Returns:
        Tuple of (current ratings dict, historical ratings DataFrame)
    """
    # Initialize ratings
    ratings: Dict[str, float] = {}
    history = []

    # Sort by date
    df = df.sort_values('game_date').copy()
    
    # Filter by competition type if specified
    if competition_type is not None:
        df = df[df['competition'].apply(get_competition_type) == competition_type].copy()

    # Get unique matches (each match appears twice - once per team)
    matches = df.groupby('match_id').first().reset_index()

    for _, match in matches.iterrows():
        team_a = match['team']
        team_b = match['team_vs']
        date = match['game_date']
        competition = match.get('competition', '')

        # Initialize new teams
        if team_a not in ratings:
            ratings[team_a] = initial_elo
        if team_b not in ratings:
            ratings[team_b] = initial_elo

        # Get scores (tries * 5 + conversions * 2 as proxy if score not available)
        if 'score' in match and pd.notna(match.get('score')):
            score_a = match['score']
            score_b = match.get('team_vs_score', 0)
        else:
            # Estimate from tries
            score_a = match.get('tries', 0) * 7  # Assume conversion
            score_b = match.get('tries_opp', 0) * 7

        # Record pre-match ratings
        elo_a_before = ratings[team_a]
        elo_b_before = ratings[team_b]

        # Calculate rating changes
        if score_a > score_b:
            change = calculate_elo_change(elo_a_before, elo_b_before, score_a - score_b)
            ratings[team_a] += change
            ratings[team_b] -= change
        elif score_b > score_a:
            change = calculate_elo_change(elo_b_before, elo_a_before, score_b - score_a)
            ratings[team_b] += change
            ratings[team_a] -= change
        else:
            # Draw - small adjustment toward average
            avg = (elo_a_before + elo_b_before) / 2
            ratings[team_a] += 0.1 * (avg - elo_a_before)
            ratings[team_b] += 0.1 * (avg - elo_b_before)

        # Record history
        comp_type = get_competition_type(competition)
        history.append({
            'date': date,
            'team': team_a,
            'opponent': team_b,
            'elo_before': elo_a_before,
            'elo_after': ratings[team_a],
            'score': score_a,
            'opp_score': score_b,
            'result': 'W' if score_a > score_b else ('L' if score_a < score_b else 'D'),
            'competition': competition,
            'competition_type': comp_type
        })
        history.append({
            'date': date,
            'team': team_b,
            'opponent': team_a,
            'elo_before': elo_b_before,
            'elo_after': ratings[team_b],
            'score': score_b,
            'opp_score': score_a,
            'result': 'W' if score_b > score_a else ('L' if score_b < score_a else 'D'),
            'competition': competition,
            'competition_type': comp_type
        })

    history_df = pd.DataFrame(history)

    return ratings, history_df


def build_elo_ratings_by_type(
    df: pd.DataFrame,
    initial_elo: float = INITIAL_ELO
) -> Dict[str, Tuple[Dict[str, float], pd.DataFrame]]:
    """
    Build separate Elo ratings for national and club teams.
    
    Returns:
        Dictionary with 'national' and 'club' keys, each containing
        (ratings dict, history DataFrame) tuple
    """
    return {
        'national': build_elo_ratings(df, initial_elo, competition_type='national'),
        'club': build_elo_ratings(df, initial_elo, competition_type='club')
    }


def get_team_form(
    history_df: pd.DataFrame,
    team: str,
    n_matches: int = 5
) -> Dict:
    """
    Get recent form for a team.

    Args:
        history_df: Historical Elo DataFrame
        team: Team name
        n_matches: Number of recent matches to consider

    Returns:
        Dictionary with form metrics
    """
    team_history = history_df[history_df['team'] == team].tail(n_matches)

    if len(team_history) == 0:
        return {'form': 'Unknown', 'wins': 0, 'losses': 0, 'draws': 0, 'elo_trend': 0}

    wins = (team_history['result'] == 'W').sum()
    losses = (team_history['result'] == 'L').sum()
    draws = (team_history['result'] == 'D').sum()

    # Elo trend
    if len(team_history) >= 2:
        elo_trend = team_history['elo_after'].iloc[-1] - team_history['elo_before'].iloc[0]
    else:
        elo_trend = 0

    # Form string (e.g., "WWLWD")
    form_string = ''.join(team_history['result'].tolist())

    return {
        'form': form_string,
        'wins': wins,
        'losses': losses,
        'draws': draws,
        'elo_trend': elo_trend,
        'matches': len(team_history)
    }


def predict_match(
    ratings: Dict[str, float],
    team_a: str,
    team_b: str,
    home_team: Optional[str] = None
) -> Dict:
    """
    Predict match outcome based on Elo ratings.

    Args:
        ratings: Current Elo ratings dict
        team_a: First team
        team_b: Second team
        home_team: Which team (if any) has home advantage

    Returns:
        Dictionary with prediction details
    """
    elo_a = ratings.get(team_a, INITIAL_ELO)
    elo_b = ratings.get(team_b, INITIAL_ELO)

    # Apply home advantage
    if home_team == team_a:
        elo_a += HOME_ADVANTAGE
    elif home_team == team_b:
        elo_b += HOME_ADVANTAGE

    # Calculate win probabilities
    prob_a = expected_score(elo_a, elo_b)
    prob_b = 1 - prob_a

    # Estimate score difference from Elo difference
    elo_diff = elo_a - elo_b
    expected_margin = elo_diff / 10  # Rough conversion: 10 Elo ≈ 1 point

    return {
        'team_a': team_a,
        'team_b': team_b,
        'elo_a': ratings.get(team_a, INITIAL_ELO),
        'elo_b': ratings.get(team_b, INITIAL_ELO),
        'home_team': home_team,
        'prob_a': prob_a,
        'prob_b': prob_b,
        'expected_margin': expected_margin,
        'favorite': team_a if prob_a > 0.5 else team_b,
        'favorite_prob': max(prob_a, prob_b)
    }


def get_rankings(ratings: Dict[str, float], top_n: int = 20) -> pd.DataFrame:
    """Get team rankings sorted by Elo."""
    df = pd.DataFrame([
        {'team': team, 'elo': elo}
        for team, elo in ratings.items()
    ]).sort_values('elo', ascending=False).reset_index(drop=True)

    df['rank'] = range(1, len(df) + 1)
    df['tier'] = pd.cut(df['elo'],
                        bins=[0, 1400, 1500, 1600, 1700, 2000],
                        labels=['Tier 5', 'Tier 4', 'Tier 3', 'Tier 2', 'Tier 1'])

    return df.head(top_n)


if __name__ == '__main__':
    # Test with sample data
    print('Loading data...')
    df = pd.read_csv('data/processed/rugby_features_with_opponent.csv')
    df['game_date'] = pd.to_datetime(df['game_date'])

    print('Building Elo ratings...')
    ratings, history = build_elo_ratings(df)

    print('\nTop 20 Teams by Elo:')
    rankings = get_rankings(ratings, 20)
    print(rankings.to_string(index=False))

    print('\nSample Prediction:')
    pred = predict_match(ratings, 'Leinster', 'Toulouse', home_team='Leinster')
    print(f"{pred['team_a']} vs {pred['team_b']}")
    print(f"  Elo: {pred['elo_a']:.0f} vs {pred['elo_b']:.0f}")
    print(f"  Win prob: {pred['prob_a']*100:.1f}% vs {pred['prob_b']*100:.1f}%")
    print(f"  Favorite: {pred['favorite']} ({pred['favorite_prob']*100:.1f}%)")
