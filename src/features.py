"""
Feature engineering module for Rugby Expected Points project.
Creates derived features from raw match statistics.
"""

import pandas as pd
import numpy as np
from pathlib import Path


# Features to EXCLUDE (data leakage - directly dependent on tries)
LEAKAGE_FEATURES = [
    'conversion_goals',
    'penalty_goals',
    'score',
    'team_vs_score',
]

# Metadata columns (not features)
METADATA_COLS = [
    'team', 'team_id', 'team_vs', 'team_vs_id', 'match_id',
    'game_date', 'players', 'competition', 'year', 'team_vs_normalized'
]

# Core features available across most records
CORE_FEATURES = [
    'line_breaks',
    'tackles_made',
    'tackles_missed',
    'rucks_won',
    'kicks',
]

# Extended features (may have missing values in some competitions)
EXTENDED_FEATURES = [
    'clean_breaks',
    'defenders_beaten',
    'meters_run',
    'possession',
    'territory',
    'lineouts_won',
    'scrums_won',
    'tackles',
    'turnovers_conceded',
    'penalties_conceded',
    'offload',
    'passes',
]


def load_raw_data(filepath: str = 'data/raw/rugby_all.csv') -> pd.DataFrame:
    """Load raw data and convert date column."""
    df = pd.read_csv(filepath)
    df['game_date'] = pd.to_datetime(df['game_date'])
    return df


def remove_leakage_features(df: pd.DataFrame) -> pd.DataFrame:
    """Remove features that leak information about tries scored."""
    cols_to_drop = [c for c in LEAKAGE_FEATURES if c in df.columns]
    return df.drop(columns=cols_to_drop)


def create_efficiency_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create efficiency ratio features.
    These capture 'quality' of actions rather than just quantity.
    """
    df = df.copy()

    # Tackle efficiency: % of tackles made
    if 'tackles_made' in df.columns and 'tackles_missed' in df.columns:
        total_tackles = df['tackles_made'] + df['tackles_missed']
        df['tackle_success_rate'] = df['tackles_made'] / total_tackles.replace(0, np.nan)

    # Line break rate: line breaks per clean break attempt
    if 'line_breaks' in df.columns and 'clean_breaks' in df.columns:
        df['line_break_conversion'] = df['line_breaks'] / df['clean_breaks'].replace(0, np.nan)

    # Lineout efficiency
    if 'lineouts_won' in df.columns and 'total_lineouts' in df.columns:
        df['lineout_success_rate'] = df['lineouts_won'] / df['total_lineouts'].replace(0, np.nan)

    # Scrum efficiency
    if 'scrums_won' in df.columns and 'scrums_total' in df.columns:
        df['scrum_success_rate'] = df['scrums_won'] / df['scrums_total'].replace(0, np.nan)

    # Ruck efficiency
    if 'rucks_won' in df.columns and 'rucks_total' in df.columns:
        df['ruck_success_rate'] = df['rucks_won'] / df['rucks_total'].replace(0, np.nan)

    # Maul efficiency
    if 'mauls_won' in df.columns and 'mauls_total' in df.columns:
        df['maul_success_rate'] = df['mauls_won'] / df['mauls_total'].replace(0, np.nan)

    return df


def create_attacking_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create composite attacking quality features.
    """
    df = df.copy()

    # Meters per carry
    if 'meters_run' in df.columns and 'runs' in df.columns:
        df['meters_per_carry'] = df['meters_run'] / df['runs'].replace(0, np.nan)
    elif 'metres_carried' in df.columns and 'carries' in df.columns:
        df['meters_per_carry'] = df['metres_carried'] / df['carries'].replace(0, np.nan)

    # Defenders beaten per carry
    if 'defenders_beaten' in df.columns and 'runs' in df.columns:
        df['defenders_beaten_per_carry'] = df['defenders_beaten'] / df['runs'].replace(0, np.nan)
    elif 'defenders_beaten' in df.columns and 'carries' in df.columns:
        df['defenders_beaten_per_carry'] = df['defenders_beaten'] / df['carries'].replace(0, np.nan)

    # Offload rate
    if 'offload' in df.columns and 'tackles_made' in df.columns:
        # Offloads relative to times tackled (proxy)
        df['offload_rate'] = df['offload'] / df['tackles_made'].replace(0, np.nan)

    # 22m conversion rate (if available)
    if '22m_entries' in df.columns and '22m_conversion' in df.columns:
        # Already a rate, but ensure it's named consistently
        df['red_zone_efficiency'] = df['22m_conversion']

    return df


def create_territorial_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create features related to field position and territorial dominance.
    """
    df = df.copy()

    # Territory dominance (territory relative to possession)
    if 'territory' in df.columns and 'possession' in df.columns:
        # If you have more territory than possession, you're kicking well
        df['territory_efficiency'] = df['territory'] / df['possession'].replace(0, np.nan)

    # First vs second half possession change
    if 'pc_possession_first' in df.columns and 'pc_possession_second' in df.columns:
        df['possession_momentum'] = df['pc_possession_second'] - df['pc_possession_first']

    # First vs second half territory change
    if 'pc_territory_first' in df.columns and 'pc_territory_second' in df.columns:
        df['territory_momentum'] = df['pc_territory_second'] - df['pc_territory_first']

    return df


def create_discipline_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create features related to discipline and turnover management.
    """
    df = df.copy()

    # Net turnovers (won - conceded)
    if 'turnovers_won' in df.columns and 'turnovers_conceded' in df.columns:
        df['net_turnovers'] = df['turnovers_won'] - df['turnovers_conceded']

    # Penalty rate per possession period (proxy)
    if 'penalties_conceded' in df.columns and 'rucks_total' in df.columns:
        df['penalty_rate'] = df['penalties_conceded'] / df['rucks_total'].replace(0, np.nan)

    return df


def create_set_piece_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create set piece features - keeping lineouts and scrums separate.
    """
    df = df.copy()

    # Lineout steals (attacking indicator)
    if 'lineout_won_steal' in df.columns:
        df['lineout_steals'] = df['lineout_won_steal']

    # Note: lineout_success_rate and scrum_success_rate are created
    # in create_efficiency_features() - we keep them separate rather
    # than combining into a single metric

    return df


def create_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all feature engineering transformations.
    """
    df = remove_leakage_features(df)
    df = create_efficiency_features(df)
    df = create_attacking_features(df)
    df = create_territorial_features(df)
    df = create_discipline_features(df)
    df = create_set_piece_features(df)

    return df


def get_feature_list(df: pd.DataFrame, include_extended: bool = True) -> list:
    """
    Get list of features suitable for modeling.

    Args:
        df: DataFrame with engineered features
        include_extended: Whether to include features with some missing values

    Returns:
        List of feature column names
    """
    exclude = METADATA_COLS + LEAKAGE_FEATURES + ['tries']

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    features = [c for c in numeric_cols if c not in exclude]

    if not include_extended:
        # Only keep features with >90% coverage
        features = [f for f in features if df[f].notna().mean() > 0.9]

    return sorted(features)


def create_opponent_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create dataset with opponent context.

    For each team-match record, adds opponent's stats with '_opp' suffix.
    This allows modeling "Team A's tries given Team B's defense".

    Args:
        df: DataFrame with team-match records (2 rows per match)

    Returns:
        DataFrame with opponent features joined (redundant features removed)
    """
    df = df.copy()

    # Only keep matches where we have both teams' data
    match_counts = df.groupby('match_id').size()
    complete_matches = match_counts[match_counts == 2].index
    df_complete = df[df['match_id'].isin(complete_matches)].copy()

    # Self-join on match_id to get opponent stats
    merged = df_complete.merge(
        df_complete,
        on='match_id',
        suffixes=('', '_opp')
    )

    # Keep only rows where we matched with actual opponent (not self)
    merged = merged[merged['team'] != merged['team_opp']]

    # Remove redundant features
    # These are the same stat from different perspectives:
    redundant = [
        'missed_tackles_opp',    # Same as defenders_beaten (r=1.0)
        'tackles_missed_opp',    # Same as defenders_beaten_opp
        'metres_carried',        # Same as meters_run (r=1.0)
        'metres_carried_opp',
        'possession_opp',        # Inverse of possession (sums to 1)
        'territory_opp',         # Inverse of territory
    ]
    cols_to_drop = [c for c in redundant if c in merged.columns]
    merged = merged.drop(columns=cols_to_drop)

    return merged


def get_opponent_feature_list() -> list:
    """
    Get list of opponent features that are meaningful for prediction.

    Returns:
        List of opponent feature names (with _opp suffix)
    """
    # Opponent defensive features that affect our scoring
    return [
        'tackles_missed_opp',        # Weak tackling = we score more
        'tackle_success_rate_opp',   # Good defense = we score less
        'turnovers_won_opp',         # They steal ball = we score less
        'possession_opp',            # They have ball = we don't score
        'territory_opp',             # Field position
        'lineout_success_rate_opp',  # Set piece quality
        'scrum_success_rate_opp',
        'penalties_conceded_opp',    # Discipline
        'line_breaks_opp',           # If they break lines, they're attacking (we're defending)
    ]


def prepare_modeling_data(df: pd.DataFrame,
                          target: str = 'tries',
                          min_feature_coverage: float = 0.5,
                          include_opponent: bool = True) -> tuple:
    """
    Prepare data for modeling by selecting features and handling missing values.

    Args:
        df: DataFrame with engineered features
        target: Target column name
        min_feature_coverage: Minimum % of non-null values for a feature
        include_opponent: Whether to include opponent context features

    Returns:
        Tuple of (X, y, feature_names)
    """
    # Add opponent features if requested and not already present
    if include_opponent and 'team_opp' not in df.columns:
        df = create_opponent_features(df)

    # Get all numeric features
    exclude = METADATA_COLS + LEAKAGE_FEATURES + [target]
    # Also exclude opponent metadata
    exclude += [c + '_opp' for c in METADATA_COLS]
    exclude += [c + '_opp' for c in LEAKAGE_FEATURES]
    exclude += ['tries_opp', 'year_opp']  # Don't leak opponent's tries

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    features = [c for c in numeric_cols if c not in exclude]

    # Filter to features with sufficient coverage
    features = [f for f in features if df[f].notna().mean() >= min_feature_coverage]

    # Get X and y
    X = df[features].copy()
    y = df[target].copy()

    # Remove rows where target is missing
    valid_idx = y.notna()
    X = X[valid_idx]
    y = y[valid_idx]

    return X, y, features


if __name__ == '__main__':
    # Test the feature engineering pipeline
    print('Loading raw data...')
    df = load_raw_data()
    print(f'Raw data: {len(df)} records, {len(df.columns)} columns')

    print('\nEngineering features...')
    df_feat = create_all_features(df)
    print(f'After engineering: {len(df_feat)} records, {len(df_feat.columns)} columns')

    print('\nNew features created:')
    new_cols = set(df_feat.columns) - set(df.columns)
    for col in sorted(new_cols):
        coverage = df_feat[col].notna().mean() * 100
        print(f'  {col}: {coverage:.1f}% coverage')

    print('\nFeature correlations with tries:')
    features = get_feature_list(df_feat)
    correlations = df_feat[features + ['tries']].corr()['tries'].drop('tries')
    top_corr = correlations.abs().sort_values(ascending=False).head(15)
    for feat in top_corr.index:
        print(f'  {feat:30} {correlations[feat]:+.3f}')
