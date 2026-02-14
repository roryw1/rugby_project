"""
Betting Analytics Module.

Poisson-based try/score modelling, odds conversion, value betting,
Kelly criterion, and historical backtesting for rugby matches.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Optional, Tuple, List


# ---------------------------------------------------------------------------
# Odds conversion
# ---------------------------------------------------------------------------

def prob_to_decimal(prob: float) -> float:
    """Convert probability (0-1) to decimal odds."""
    if prob <= 0:
        return float('inf')
    return round(1 / prob, 2)


def prob_to_fractional(prob: float) -> str:
    """Convert probability to fractional odds string."""
    if prob <= 0 or prob >= 1:
        return "N/A"
    decimal = 1 / prob
    numerator = decimal - 1
    # Simplify common fractions
    for denom in [1, 2, 4, 5, 10, 20]:
        num = numerator * denom
        if abs(num - round(num)) < 0.05:
            return f"{int(round(num))}/{denom}" if denom > 1 else f"{int(round(num))}/1"
    return f"{numerator:.2f}/1"


def prob_to_american(prob: float) -> str:
    """Convert probability to American odds string."""
    if prob <= 0 or prob >= 1:
        return "N/A"
    if prob >= 0.5:
        return f"{int(round(-100 * prob / (1 - prob)))}"
    else:
        return f"+{int(round(100 * (1 - prob) / prob))}"


def decimal_to_prob(odds: float) -> float:
    """Convert decimal odds to implied probability."""
    if odds <= 1:
        return 1.0
    return 1 / odds


def odds_table(prob_a: float, prob_b: float, team_a: str, team_b: str) -> pd.DataFrame:
    """Build a comparison table of odds formats for both teams."""
    draw_prob = max(0, 1 - prob_a - prob_b)  # residual for draw
    rows = []
    for label, prob in [(team_a, prob_a), (team_b, prob_b), ("Draw", draw_prob)]:
        rows.append({
            'Outcome': label,
            'Probability': f"{prob*100:.1f}%",
            'Decimal': prob_to_decimal(prob),
            'Fractional': prob_to_fractional(prob),
            'American': prob_to_american(prob),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Poisson try/score model
# ---------------------------------------------------------------------------

def poisson_try_distribution(expected_tries: float, max_tries: int = 10) -> np.ndarray:
    """
    Return P(tries = k) for k = 0 .. max_tries using a Poisson model.
    """
    return np.array([stats.poisson.pmf(k, expected_tries) for k in range(max_tries + 1)])


def poisson_match_matrix(lambda_a: float, lambda_b: float,
                          max_tries: int = 10) -> np.ndarray:
    """
    Joint probability matrix P(team_a = i, team_b = j).
    Assumes independence (standard Poisson model).
    """
    dist_a = poisson_try_distribution(lambda_a, max_tries)
    dist_b = poisson_try_distribution(lambda_b, max_tries)
    return np.outer(dist_a, dist_b)


def poisson_outcomes(lambda_a: float, lambda_b: float,
                      max_tries: int = 10) -> Dict:
    """
    Compute win/draw/loss probabilities and over/under from Poisson model.
    """
    matrix = poisson_match_matrix(lambda_a, lambda_b, max_tries)

    p_home_win = float(np.sum(np.tril(matrix, -1).T))  # a > b
    p_draw = float(np.trace(matrix))
    p_away_win = float(np.sum(np.tril(matrix, -1)))     # b > a

    # Fix: tril gives lower triangle. For a > b we need upper triangle.
    p_home_win = 0.0
    p_away_win = 0.0
    for i in range(max_tries + 1):
        for j in range(max_tries + 1):
            if i > j:
                p_home_win += matrix[i, j]
            elif j > i:
                p_away_win += matrix[i, j]

    # Over/under total tries
    total_lambda = lambda_a + lambda_b
    over_under = {}
    for line in [3.5, 4.5, 5.5, 6.5, 7.5]:
        p_over = 1 - stats.poisson.cdf(int(line), total_lambda)
        over_under[line] = {
            'over': round(p_over, 3),
            'under': round(1 - p_over, 3),
            'over_odds': prob_to_decimal(p_over),
            'under_odds': prob_to_decimal(1 - p_over),
        }

    # Most likely scoreline
    max_idx = np.unravel_index(np.argmax(matrix), matrix.shape)
    most_likely = (int(max_idx[0]), int(max_idx[1]))
    most_likely_prob = float(matrix[max_idx])

    return {
        'home_win': round(p_home_win, 4),
        'draw': round(p_draw, 4),
        'away_win': round(p_away_win, 4),
        'over_under': over_under,
        'most_likely_score': most_likely,
        'most_likely_prob': round(most_likely_prob, 4),
        'matrix': matrix,
    }


def poisson_exact_score_probs(lambda_a: float, lambda_b: float,
                               top_n: int = 10) -> pd.DataFrame:
    """Return the top-N most likely exact scorelines."""
    matrix = poisson_match_matrix(lambda_a, lambda_b)
    results = []
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            results.append({
                'Home Tries': i,
                'Away Tries': j,
                'Probability': matrix[i, j],
            })
    df = pd.DataFrame(results).sort_values('Probability', ascending=False).head(top_n)
    df['Probability'] = df['Probability'].apply(lambda x: f"{x*100:.1f}%")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Value betting
# ---------------------------------------------------------------------------

def find_value(model_prob: float, bookmaker_odds: float,
               min_edge: float = 0.0) -> Dict:
    """
    Compare model probability with bookmaker decimal odds.
    Returns edge, Kelly stake, and recommendation.
    """
    implied_prob = decimal_to_prob(bookmaker_odds)
    edge = model_prob - implied_prob
    is_value = edge > min_edge

    # Kelly criterion: f* = (bp - q) / b
    # where b = decimal_odds - 1, p = model_prob, q = 1 - model_prob
    b = bookmaker_odds - 1
    q = 1 - model_prob
    kelly = (b * model_prob - q) / b if b > 0 else 0
    kelly = max(0, kelly)  # never negative

    return {
        'model_prob': model_prob,
        'implied_prob': implied_prob,
        'edge': edge,
        'edge_pct': f"{edge*100:+.1f}%",
        'is_value': is_value,
        'kelly_fraction': round(kelly, 4),
        'kelly_pct': f"{kelly*100:.1f}%",
        'recommendation': 'VALUE BET' if is_value else 'No value',
    }


# ---------------------------------------------------------------------------
# Backtesting
# ---------------------------------------------------------------------------

def backtest_elo_predictions(df: pd.DataFrame, elo_by_type: dict,
                              stake: float = 10.0,
                              min_confidence: float = 0.55) -> Dict:
    """
    Backtest Elo win predictions against historical results.

    For each match, if the model gave >55% win prob and the team won,
    calculate returns at fair-value odds (no bookmaker margin).

    Returns metrics: ROI, hit rate, profit curve, calibration bins.
    """
    from elo import predict_match, get_competition_type

    results = []
    seen_matches = set()

    for _, row in df.iterrows():
        mid = row.get('match_id')
        if mid in seen_matches:
            continue
        seen_matches.add(mid)

        team = row['team']
        opponent = row['team_vs']
        actual_tries = row.get('tries', None)
        opp_tries = row.get('tries_opp', None)

        if pd.isna(actual_tries) or pd.isna(opp_tries):
            continue

        comp = row.get('competition', '')
        comp_type = get_competition_type(comp)
        ratings, _ = elo_by_type.get(comp_type, ({}, pd.DataFrame()))

        if not ratings or team not in ratings or opponent not in ratings:
            continue

        pred = predict_match(ratings, team, opponent, home_team=team)
        model_prob = pred['prob_a']

        # Determine actual winner
        if actual_tries > opp_tries:
            actual_win = True
        elif actual_tries < opp_tries:
            actual_win = False
        else:
            actual_win = None  # draw

        # Only bet when model is confident enough
        if model_prob > min_confidence:
            fair_odds = 1 / model_prob
            if actual_win is True:
                profit = stake * (fair_odds - 1)
            elif actual_win is False:
                profit = -stake
            else:
                profit = 0  # draw = push

            results.append({
                'date': row.get('game_date'),
                'team': team,
                'opponent': opponent,
                'model_prob': model_prob,
                'actual_win': actual_win,
                'odds': round(fair_odds, 2),
                'profit': round(profit, 2),
            })

    if not results:
        return {'empty': True}

    results_df = pd.DataFrame(results).sort_values('date')
    results_df['cumulative_profit'] = results_df['profit'].cumsum()
    results_df['bet_number'] = range(1, len(results_df) + 1)

    total_staked = len(results_df) * stake
    total_profit = results_df['profit'].sum()
    wins = results_df['actual_win'].sum()

    return {
        'empty': False,
        'results': results_df,
        'total_bets': len(results_df),
        'wins': int(wins),
        'hit_rate': round(wins / len(results_df), 3),
        'total_staked': round(total_staked, 2),
        'total_profit': round(total_profit, 2),
        'roi': round(total_profit / total_staked * 100, 1) if total_staked > 0 else 0,
        'max_drawdown': round(results_df['cumulative_profit'].min(), 2),
        'peak_profit': round(results_df['cumulative_profit'].max(), 2),
    }


def calibration_analysis(df: pd.DataFrame, elo_by_type: dict,
                          n_bins: int = 10) -> Dict:
    """
    Build calibration data: bucket predictions by probability,
    measure actual win rate per bucket.

    Returns bin data for reliability diagram + metrics.
    """
    from elo import predict_match, get_competition_type

    predictions = []
    seen_matches = set()

    for _, row in df.iterrows():
        mid = row.get('match_id')
        if mid in seen_matches:
            continue
        seen_matches.add(mid)

        team = row['team']
        opponent = row['team_vs']
        actual_tries = row.get('tries', None)
        opp_tries = row.get('tries_opp', None)

        if pd.isna(actual_tries) or pd.isna(opp_tries):
            continue

        comp = row.get('competition', '')
        comp_type = get_competition_type(comp)
        ratings, _ = elo_by_type.get(comp_type, ({}, pd.DataFrame()))

        if not ratings or team not in ratings or opponent not in ratings:
            continue

        pred = predict_match(ratings, team, opponent, home_team=team)
        model_prob = pred['prob_a']

        actual_win = 1 if actual_tries > opp_tries else (0.5 if actual_tries == opp_tries else 0)

        predictions.append({
            'predicted_prob': model_prob,
            'actual_outcome': actual_win,
        })

    if not predictions:
        return {'empty': True}

    pred_df = pd.DataFrame(predictions)

    # Bin predictions
    pred_df['bin'] = pd.cut(pred_df['predicted_prob'], bins=n_bins, labels=False)

    bins = []
    for b in range(n_bins):
        bin_data = pred_df[pred_df['bin'] == b]
        if len(bin_data) == 0:
            continue
        avg_pred = bin_data['predicted_prob'].mean()
        avg_actual = bin_data['actual_outcome'].mean()
        bins.append({
            'bin': b,
            'avg_predicted': round(avg_pred, 3),
            'avg_actual': round(avg_actual, 3),
            'count': len(bin_data),
        })

    bins_df = pd.DataFrame(bins)

    # Brier score
    brier = np.mean((pred_df['predicted_prob'] - pred_df['actual_outcome']) ** 2)

    # Expected Calibration Error (ECE)
    ece = 0
    total = len(pred_df)
    for _, brow in bins_df.iterrows():
        weight = brow['count'] / total
        ece += weight * abs(brow['avg_predicted'] - brow['avg_actual'])

    return {
        'empty': False,
        'bins': bins_df,
        'brier_score': round(brier, 4),
        'ece': round(ece, 4),
        'n_predictions': len(pred_df),
    }


# ---------------------------------------------------------------------------
# Upcoming fixtures (hardcoded schedule — update as needed)
# ---------------------------------------------------------------------------

UPCOMING_FIXTURES = [
    # Six Nations 2026 — Round 1 (venues swap from 2025)
    {'date': '2026-02-07', 'team_a': 'Wales', 'team_b': 'France', 'home': 'Wales', 'competition': 'Six Nations'},
    {'date': '2026-02-07', 'team_a': 'Italy', 'team_b': 'Scotland', 'home': 'Italy', 'competition': 'Six Nations'},
    {'date': '2026-02-07', 'team_a': 'England', 'team_b': 'Ireland', 'home': 'England', 'competition': 'Six Nations'},
    # Round 2
    {'date': '2026-02-14', 'team_a': 'France', 'team_b': 'Italy', 'home': 'France', 'competition': 'Six Nations'},
    {'date': '2026-02-14', 'team_a': 'Ireland', 'team_b': 'Scotland', 'home': 'Ireland', 'competition': 'Six Nations'},
    {'date': '2026-02-14', 'team_a': 'Wales', 'team_b': 'England', 'home': 'Wales', 'competition': 'Six Nations'},
    # Round 3
    {'date': '2026-02-28', 'team_a': 'Scotland', 'team_b': 'France', 'home': 'Scotland', 'competition': 'Six Nations'},
    {'date': '2026-02-28', 'team_a': 'England', 'team_b': 'Italy', 'home': 'England', 'competition': 'Six Nations'},
    {'date': '2026-02-28', 'team_a': 'Ireland', 'team_b': 'Wales', 'home': 'Ireland', 'competition': 'Six Nations'},
    # Round 4
    {'date': '2026-03-14', 'team_a': 'France', 'team_b': 'Ireland', 'home': 'France', 'competition': 'Six Nations'},
    {'date': '2026-03-14', 'team_a': 'Wales', 'team_b': 'Scotland', 'home': 'Wales', 'competition': 'Six Nations'},
    {'date': '2026-03-14', 'team_a': 'Italy', 'team_b': 'England', 'home': 'Italy', 'competition': 'Six Nations'},
    # Round 5
    {'date': '2026-03-21', 'team_a': 'Scotland', 'team_b': 'Wales', 'home': 'Scotland', 'competition': 'Six Nations'},
    {'date': '2026-03-21', 'team_a': 'Ireland', 'team_b': 'Italy', 'home': 'Ireland', 'competition': 'Six Nations'},
    {'date': '2026-03-21', 'team_a': 'England', 'team_b': 'France', 'home': 'England', 'competition': 'Six Nations'},

    # Premiership — Round 13
    {'date': '2026-01-31', 'team_a': 'Saracens', 'team_b': 'Bath Rugby', 'home': 'Saracens', 'competition': 'Premiership'},
    {'date': '2026-01-31', 'team_a': 'Northampton Saints', 'team_b': 'Bristol Bears', 'home': 'Northampton Saints', 'competition': 'Premiership'},
    {'date': '2026-01-31', 'team_a': 'Leicester Tigers', 'team_b': 'Harlequins', 'home': 'Leicester Tigers', 'competition': 'Premiership'},
    {'date': '2026-02-01', 'team_a': 'Sale Sharks', 'team_b': 'Exeter Chiefs', 'home': 'Sale Sharks', 'competition': 'Premiership'},
    {'date': '2026-02-01', 'team_a': 'Gloucester Rugby', 'team_b': 'Newcastle Falcons', 'home': 'Gloucester Rugby', 'competition': 'Premiership'},

    # URC — Round 11
    {'date': '2026-01-31', 'team_a': 'Leinster', 'team_b': 'Munster', 'home': 'Leinster', 'competition': 'URC'},
    {'date': '2026-01-31', 'team_a': 'Glasgow Warriors', 'team_b': 'Edinburgh', 'home': 'Glasgow Warriors', 'competition': 'URC'},
    {'date': '2026-02-01', 'team_a': 'Stormers', 'team_b': 'Bulls', 'home': 'Stormers', 'competition': 'URC'},
]


def get_upcoming_fixtures(competition: Optional[str] = None) -> List[Dict]:
    """Return upcoming fixtures, optionally filtered by competition."""
    fixtures = UPCOMING_FIXTURES
    if competition:
        fixtures = [f for f in fixtures if f['competition'] == competition]
    return sorted(fixtures, key=lambda x: x['date'])
