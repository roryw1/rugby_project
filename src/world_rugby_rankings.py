"""
World Rugby Rankings Data.

Contains official World Rugby rankings for men's national teams.
Rankings are updated periodically - last update: January 2026.

Source: https://www.world.rugby/rankings/mru
"""

from typing import Dict, List, Optional
import pandas as pd

# World Rugby Men's Rankings (as of January 2026)
# Format: (rank, team, points)
WORLD_RUGBY_RANKINGS = [
    (1, "South Africa", 92.78),
    (2, "Ireland", 90.78),
    (3, "New Zealand", 88.89),
    (4, "France", 86.23),
    (5, "Argentina", 84.33),
    (6, "England", 82.64),
    (7, "Scotland", 81.88),
    (8, "Australia", 80.34),
    (9, "Fiji", 79.64),
    (10, "Italy", 77.94),
    (11, "Wales", 74.80),
    (12, "Georgia", 73.85),
    (13, "Samoa", 73.57),
    (14, "Japan", 72.85),
    (15, "Portugal", 69.56),
    (16, "Tonga", 68.92),
    (17, "Uruguay", 68.45),
    (18, "Spain", 67.23),
    (19, "USA", 66.89),
    (20, "Romania", 65.34),
]


def get_rankings_df() -> pd.DataFrame:
    """Get World Rugby rankings as a DataFrame."""
    df = pd.DataFrame(WORLD_RUGBY_RANKINGS, columns=['rank', 'team', 'points'])
    df['tier'] = pd.cut(
        df['points'],
        bins=[0, 70, 78, 85, 90, 100],
        labels=['Tier 3', 'Tier 2+', 'Tier 2', 'Tier 1', 'Elite']
    )
    return df


def get_team_ranking(team: str) -> Optional[Dict]:
    """Get ranking info for a specific team."""
    df = get_rankings_df()
    team_row = df[df['team'].str.lower() == team.lower()]

    if len(team_row) == 0:
        return None

    row = team_row.iloc[0]
    return {
        'rank': int(row['rank']),
        'team': row['team'],
        'points': float(row['points']),
        'tier': str(row['tier']),
    }


def compare_teams(team_a: str, team_b: str) -> Dict:
    """Compare two teams by World Rugby ranking."""
    rank_a = get_team_ranking(team_a)
    rank_b = get_team_ranking(team_b)

    if rank_a is None:
        return {'error': f'Team {team_a} not found in rankings'}
    if rank_b is None:
        return {'error': f'Team {team_b} not found in rankings'}

    point_diff = rank_a['points'] - rank_b['points']

    return {
        'team_a': rank_a,
        'team_b': rank_b,
        'point_difference': point_diff,
        'favorite': team_a if point_diff > 0 else team_b,
        'rank_difference': rank_b['rank'] - rank_a['rank'],
    }


# Six Nations teams for easy lookup
SIX_NATIONS_RANKINGS = {
    team: get_team_ranking(team)
    for team in ['Ireland', 'France', 'England', 'Scotland', 'Italy', 'Wales']
}


if __name__ == '__main__':
    print("World Rugby Men's Rankings")
    print("=" * 50)

    df = get_rankings_df()
    print(df.to_string(index=False))

    print("\n\nSix Nations by Ranking:")
    print("-" * 30)
    six_nations = df[df['team'].isin(['Ireland', 'France', 'England', 'Scotland', 'Italy', 'Wales'])]
    print(six_nations.to_string(index=False))
