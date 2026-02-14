"""
Data collection module for Rugby Expected Points project.
Uses rugbypy to fetch match data from various competitions.
"""

from rugbypy import match, team, competition
import pandas as pd
from pathlib import Path


# Six Nations team IDs (from rugbypy)
SIX_NATIONS_TEAM_IDS = {
    'England': 'f11abcf7',
    'France': '29c8e3d4',
    'Ireland': 'ace6a25f',
    'Italy': '66f91b55',
    'Scotland': '9d4b9a14',
    'Wales': 'b6319444'
}

# Premiership team IDs
PREMIERSHIP_TEAM_IDS = {
    'Saracens': '0026b492',
    'Leicester Tigers': '1ebc0e7a',
    'Bath': 'aa4f64f5',
    'Harlequins': '566d5199',
    'Northampton': '895ae027',
    'Sale': 'd7d74d92',
    'Bristol': '47d5fe17',
    'Exeter Chiefs': '08a046f2',
    'Gloucester': '59c67efa',
    'Newcastle': '93542906',
    'London Irish': '8239a311',
}

# Premiership team name variations (for opponent matching)
PREMIERSHIP_NAME_VARIATIONS = {
    'Saracens': 'Saracens',
    'Leicester': 'Leicester Tigers', 'Leicester Tigers': 'Leicester Tigers',
    'Bath': 'Bath', 'Bath Rugby': 'Bath',
    'Harlequins': 'Harlequins',
    'Northampton': 'Northampton', 'Northampton Saints': 'Northampton',
    'Sale': 'Sale', 'Sale Sharks': 'Sale',
    'Bristol': 'Bristol', 'Bristol Rugby': 'Bristol', 'Bristol Bears': 'Bristol',
    'Exeter Chiefs': 'Exeter Chiefs',
    'Gloucester': 'Gloucester', 'Gloucester Rugby': 'Gloucester',
    'Newcastle': 'Newcastle', 'Newcastle Falcons': 'Newcastle',
    'London Irish': 'London Irish',
    'Wasps': 'Wasps',
    'Worcester Warriors': 'Worcester Warriors',
}

# Features to EXCLUDE from modeling (data leakage)
LEAKAGE_FEATURES = [
    'conversion_goals',  # Can only attempt after scoring try
    'penalty_goals',     # Scoring outcome
    'score',             # Final result
    'team_vs_score',     # Opponent final result
]


def get_all_team_stats(team_ids: dict = None) -> pd.DataFrame:
    """
    Fetch all match statistics for specified teams.

    Args:
        team_ids: Dict of team_name -> team_id. Defaults to Six Nations teams.

    Returns:
        DataFrame with all team match statistics
    """
    if team_ids is None:
        team_ids = SIX_NATIONS_TEAM_IDS

    all_stats = []
    for name, tid in team_ids.items():
        print(f"Fetching {name}...")
        stats = team.fetch_team_stats(team_id=tid)
        if stats is not None:
            all_stats.append(stats)
            print(f"  Got {len(stats)} matches")

    if all_stats:
        return pd.concat(all_stats, ignore_index=True)
    return pd.DataFrame()


def filter_six_nations_matches(df: pd.DataFrame,
                                start_date: str = SIX_NATIONS_2023_START,
                                end_date: str = SIX_NATIONS_2023_END) -> pd.DataFrame:
    """
    Filter DataFrame to Six Nations matches within date range.

    Args:
        df: DataFrame with team match statistics
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)

    Returns:
        Filtered DataFrame
    """
    df = df.copy()
    df['game_date'] = pd.to_datetime(df['game_date'], format='%Y%m%d')

    # Filter by date
    mask = (df['game_date'] >= start_date) & (df['game_date'] <= end_date)

    # Filter to Six Nations teams only
    sn_teams = list(SIX_NATIONS_TEAM_IDS.keys())
    mask = mask & (df['team_vs'].isin(sn_teams))

    return df[mask].sort_values('game_date')


def save_data(df: pd.DataFrame, filename: str, subdir: str = "raw") -> Path:
    """
    Save DataFrame to CSV in data directory.

    Args:
        df: DataFrame to save
        filename: Output filename
        subdir: Subdirectory (raw or processed)

    Returns:
        Path to saved file
    """
    output_path = Path(f"data/{subdir}") / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} records to {output_path}")
    return output_path


def collect_six_nations_2023() -> pd.DataFrame:
    """
    Collect all Six Nations 2023 data.

    Returns:
        DataFrame with Six Nations 2023 match statistics
    """
    print("Collecting Six Nations 2023 data...")
    all_stats = get_all_team_stats()
    sn_2023 = filter_six_nations_matches(all_stats)
    save_data(sn_2023, "six_nations_2023.csv")
    return sn_2023


if __name__ == "__main__":
    # Collect Six Nations 2023 data
    df = collect_six_nations_2023()
    print(f"\nCollected {len(df)} team-match records")
    print(f"Matches: {len(df) // 2}")
    print(f"\nTeams: {df['team'].unique()}")
