"""
Injury & Squad News Extraction from Rugby News

Extracts structured injury and squad information from news articles
to create features that directly impact match predictions.

THEORY: Why Injury Data Matters for Predictions
===============================================
1. Key player injuries significantly impact team performance
2. Injury to a star fly-half (e.g., Sexton, Farrell) affects attack
3. Front-row injuries affect scrum dominance
4. Fullback injuries affect counter-attack
5. Cumulative injuries = squad depth tested

FEATURES CREATED:
- injury_mentions_7d: Count of injury-related articles
- key_player_injured: Binary flag if star player mentioned with injury
- squad_concerns_7d: Count of concerning phrases
- positive_fitness_7d: Count of "returns", "passed fit" mentions

Usage:
    python src/news_injuries.py extract    # Extract injury info from articles
    python src/news_injuries.py features   # Generate injury features per team
    python src/news_injuries.py correlate  # Test correlation with performance
"""

import sqlite3
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
import pandas as pd
import numpy as np

# Paths
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / 'data'
NEWS_DB_PATH = DATA_DIR / 'news' / 'rugby_news.db'
PROCESSED_DIR = DATA_DIR / 'processed'


# =============================================================================
# INJURY DETECTION PATTERNS
# =============================================================================

# Injury-related keywords and phrases
INJURY_KEYWORDS = {
    # Direct injury words
    'injury', 'injured', 'injuries', 'hurt', 'damage', 'damaged',
    # Specific injuries
    'hamstring', 'knee', 'ankle', 'shoulder', 'concussion', 'head injury',
    'acl', 'mcl', 'calf', 'groin', 'back injury', 'neck', 'fracture',
    'torn', 'strain', 'sprain', 'pulled', 'tweaked',
    # Status words
    'ruled out', 'sidelined', 'doubt', 'doubtful', 'miss', 'misses',
    'unavailable', 'out of', 'withdrawn', 'pulls out', 'limped off',
    'forced off', 'replaced', 'scan', 'surgery', 'operation',
    # Recovery
    'fitness', 'recovery', 'rehab', 'rehabilitation', 'return',
}

# Positive fitness indicators
POSITIVE_FITNESS = {
    'passed fit', 'returns', 'back from injury', 'recovery complete',
    'cleared to play', 'fit to play', 'back in contention', 'available',
    'boost', 'good news', 'green light', 'all clear'
}

# Negative fitness indicators  
NEGATIVE_FITNESS = {
    'ruled out', 'misses', 'sidelined', 'doubt', 'blow', 'setback',
    'crisis', 'injury concern', 'faces scan', 'underwent surgery',
    'long-term', 'months out', 'weeks out', 'season-ending'
}

# Key players by team (would be bigger in production)
KEY_PLAYERS = {
    'ireland': ['sexton', 'james ryan', 'tadhg furlong', 'bundee aki', 'hugo keenan', 'jamison gibson-park'],
    'england': ['farrell', 'marcus smith', 'maro itoje', 'ellis genge', 'freddie steward'],
    'france': ['dupont', 'ntamack', 'penaud', 'willemse', 'aldritt'],
    'wales': ['biggar', 'dan biggar', 'alun wyn jones', 'tomos williams', 'louis rees-zammit'],
    'scotland': ['finn russell', 'stuart hogg', 'hamish watson', 'duhan van der merwe'],
    'south africa': ['cheslin kolbe', 'eben etzebeth', 'handre pollard', 'faf de klerk', 'siya kolisi'],
    'new zealand': ['beauden barrett', 'richie mo\'unga', 'ardie savea', 'sam cane', 'will jordan'],
    'australia': ['quade cooper', 'michael hooper', 'james slipper', 'marika koroibete'],
    # Club teams
    'leinster': ['sexton', 'james lowe', 'garry ringrose', 'caelan doris'],
    'munster': ['joey carbery', 'peter o\'mahony', 'conor murray', 'tadhg beirne'],
    'saracens': ['farrell', 'maro itoje', 'jamie george', 'elliot daly'],
    'leicester': ['dan cole', 'george ford', 'freddie burns', 'julian montoya'],
    'toulouse': ['dupont', 'ntamack', 'romain taofifenua', 'richie arnold'],
    'la rochelle': ['grégory alldritt', 'jonathan danty', 'will skelton', 'brice dulin'],
}


# =============================================================================
# EXTRACTION FUNCTIONS
# =============================================================================

def extract_injury_info(text: str) -> Dict:
    """
    Extract injury-related information from article text.
    
    Returns:
        {
            'has_injury_mention': bool,
            'injury_keywords_found': list,
            'is_negative': bool (injury concern),
            'is_positive': bool (fitness boost),
            'players_mentioned': list,
            'severity': str ('minor', 'moderate', 'severe', 'unknown')
        }
    """
    text_lower = text.lower()
    
    result = {
        'has_injury_mention': False,
        'injury_keywords_found': [],
        'is_negative': False,
        'is_positive': False,
        'players_mentioned': [],
        'severity': 'unknown'
    }
    
    # Check for injury keywords
    for keyword in INJURY_KEYWORDS:
        if keyword in text_lower:
            result['has_injury_mention'] = True
            result['injury_keywords_found'].append(keyword)
    
    # Check negative indicators
    for phrase in NEGATIVE_FITNESS:
        if phrase in text_lower:
            result['is_negative'] = True
            break
    
    # Check positive indicators
    for phrase in POSITIVE_FITNESS:
        if phrase in text_lower:
            result['is_positive'] = True
            break
    
    # Determine severity
    if any(w in text_lower for w in ['surgery', 'operation', 'season-ending', 'months out', 'acl', 'long-term']):
        result['severity'] = 'severe'
    elif any(w in text_lower for w in ['weeks out', 'scan', 'doubt', 'crisis']):
        result['severity'] = 'moderate'
    elif any(w in text_lower for w in ['minor', 'precaution', 'rested', 'managed']):
        result['severity'] = 'minor'
    
    # Look for key players mentioned
    for team, players in KEY_PLAYERS.items():
        for player in players:
            if player.lower() in text_lower:
                result['players_mentioned'].append(player)
    
    return result


def add_injury_columns():
    """Add injury columns to database if not exists."""
    conn = sqlite3.connect(NEWS_DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("PRAGMA table_info(articles)")
    columns = [col[1] for col in cursor.fetchall()]
    
    new_columns = [
        ('has_injury_mention', 'INTEGER'),
        ('injury_is_negative', 'INTEGER'),
        ('injury_is_positive', 'INTEGER'),
        ('injury_severity', 'TEXT'),
        ('key_players_mentioned', 'TEXT'),
    ]
    
    for col_name, col_type in new_columns:
        if col_name not in columns:
            cursor.execute(f'ALTER TABLE articles ADD COLUMN {col_name} {col_type}')
    
    conn.commit()
    conn.close()
    print("Injury columns added to database.")


def extract_all_injury_info():
    """Extract injury information from all articles."""
    print("=" * 60)
    print("PHASE 2.1: INJURY EXTRACTION")
    print("=" * 60)
    print("\nExtracting injury information from all articles...")
    
    add_injury_columns()
    
    conn = sqlite3.connect(NEWS_DB_PATH)
    cursor = conn.cursor()
    
    # Get all articles
    cursor.execute('SELECT id, headline, summary FROM articles')
    articles = cursor.fetchall()
    
    print(f"Processing {len(articles)} articles...")
    
    injury_count = 0
    negative_count = 0
    key_player_count = 0
    
    for i, (article_id, headline, summary) in enumerate(articles):
        text = f"{headline or ''} {summary or ''}"
        info = extract_injury_info(text)
        
        cursor.execute('''
            UPDATE articles 
            SET has_injury_mention = ?,
                injury_is_negative = ?,
                injury_is_positive = ?,
                injury_severity = ?,
                key_players_mentioned = ?
            WHERE id = ?
        ''', (
            1 if info['has_injury_mention'] else 0,
            1 if info['is_negative'] else 0,
            1 if info['is_positive'] else 0,
            info['severity'],
            ','.join(info['players_mentioned']) if info['players_mentioned'] else None,
            article_id
        ))
        
        if info['has_injury_mention']:
            injury_count += 1
        if info['is_negative']:
            negative_count += 1
        if info['players_mentioned']:
            key_player_count += 1
        
        if (i + 1) % 1000 == 0:
            conn.commit()
            print(f"  Processed {i+1}/{len(articles)}...")
    
    conn.commit()
    conn.close()
    
    print(f"\n[EXTRACTION SUMMARY]")
    print(f"  Total articles: {len(articles)}")
    print(f"  With injury mentions: {injury_count} ({100*injury_count/len(articles):.1f}%)")
    print(f"  Negative (injury concerns): {negative_count}")
    print(f"  Key players mentioned: {key_player_count}")
    
    # Show samples
    show_injury_samples()


def show_injury_samples():
    """Show sample injury extractions for validation."""
    conn = sqlite3.connect(NEWS_DB_PATH)
    
    print("\n" + "-" * 60)
    print("SAMPLE INJURY ARTICLES (validation)")
    print("-" * 60)
    
    # Severe injuries
    print("\n[SEVERE INJURY ARTICLES]")
    df = pd.read_sql_query('''
        SELECT headline, injury_severity, key_players_mentioned
        FROM articles
        WHERE injury_severity = 'severe'
        LIMIT 5
    ''', conn)
    for _, row in df.iterrows():
        players = row['key_players_mentioned'] or 'N/A'
        print(f"  [{players}] {row['headline'][:70]}...")
    
    # Key player injuries
    print("\n[KEY PLAYER INJURY MENTIONS]")
    df = pd.read_sql_query('''
        SELECT headline, key_players_mentioned, injury_is_negative
        FROM articles
        WHERE key_players_mentioned IS NOT NULL
        AND has_injury_mention = 1
        ORDER BY injury_is_negative DESC
        LIMIT 10
    ''', conn)
    for _, row in df.iterrows():
        neg = "CONCERN" if row['injury_is_negative'] else "update"
        print(f"  [{row['key_players_mentioned']}] [{neg}] {row['headline'][:55]}...")
    
    # Positive fitness news
    print("\n[POSITIVE FITNESS NEWS]")
    df = pd.read_sql_query('''
        SELECT headline, key_players_mentioned
        FROM articles
        WHERE injury_is_positive = 1
        LIMIT 5
    ''', conn)
    for _, row in df.iterrows():
        print(f"  {row['headline'][:75]}...")
    
    conn.close()


# =============================================================================
# INJURY FEATURES FOR PREDICTION
# =============================================================================

def calculate_injury_features(team: str, date: datetime, lookback_days: int = 14) -> Dict:
    """
    Calculate injury-related features for a team at a given date.
    
    Features:
    - injury_articles_Xd: Count of injury-related articles
    - negative_injury_Xd: Count of concerning injury news
    - positive_fitness_Xd: Count of positive fitness news
    - key_player_concerns: Count of key player injury mentions
    - injury_severity_score: Weighted severity score
    """
    conn = sqlite3.connect(NEWS_DB_PATH)
    
    start_date = (date - timedelta(days=lookback_days)).isoformat()
    end_date = date.isoformat()
    
    # Query articles mentioning this team with injury info
    query = '''
        SELECT 
            a.has_injury_mention,
            a.injury_is_negative,
            a.injury_is_positive,
            a.injury_severity,
            a.key_players_mentioned
        FROM articles a
        JOIN article_teams t ON a.id = t.article_id
        WHERE t.team = ?
        AND a.published_at >= ?
        AND a.published_at < ?
    '''
    
    df = pd.read_sql_query(query, conn, params=(team.lower(), start_date, end_date))
    conn.close()
    
    features = {
        'injury_articles': (df['has_injury_mention'] == 1).sum() if len(df) > 0 else 0,
        'negative_injury': (df['injury_is_negative'] == 1).sum() if len(df) > 0 else 0,
        'positive_fitness': (df['injury_is_positive'] == 1).sum() if len(df) > 0 else 0,
        'key_player_concerns': df['key_players_mentioned'].notna().sum() if len(df) > 0 else 0,
    }
    
    # Severity score: severe=3, moderate=2, minor=1
    if len(df) > 0:
        severity_map = {'severe': 3, 'moderate': 2, 'minor': 1, 'unknown': 0}
        df['sev_score'] = df['injury_severity'].map(severity_map).fillna(0)
        features['injury_severity_score'] = df['sev_score'].sum()
    else:
        features['injury_severity_score'] = 0
    
    # Net injury concern (negative - positive)
    features['net_injury_concern'] = features['negative_injury'] - features['positive_fitness']
    
    return features


def generate_injury_features():
    """Generate injury features for all historical matches."""
    print("\n" + "=" * 60)
    print("PHASE 2.2: GENERATING INJURY FEATURES")
    print("=" * 60)
    
    # Load match data
    match_file = PROCESSED_DIR / 'rugby_features_with_sentiment.csv'
    if not match_file.exists():
        match_file = PROCESSED_DIR / 'rugby_features_with_opponent.csv'
    
    df_matches = pd.read_csv(match_file)
    print(f"Loaded {len(df_matches)} match records")
    
    # Parse dates
    date_col = 'game_date' if 'game_date' in df_matches.columns else 'date'
    df_matches['date'] = pd.to_datetime(df_matches[date_col])
    
    opp_col = 'team_opp' if 'team_opp' in df_matches.columns else 'opponent'
    
    # Get unique team-date combinations
    team_dates = set()
    for _, row in df_matches.iterrows():
        team_dates.add((row['team'], row['date']))
        team_dates.add((row[opp_col], row['date']))
    
    team_dates = list(team_dates)
    print(f"Calculating injury features for {len(team_dates)} team-date combinations...")
    
    # Calculate features
    injury_features = []
    for i, (team, date) in enumerate(team_dates):
        features = calculate_injury_features(team, date)
        features['team'] = team
        features['date'] = date
        injury_features.append(features)
        
        if (i + 1) % 500 == 0:
            print(f"  Processed {i+1}/{len(team_dates)}...")
    
    df_injury = pd.DataFrame(injury_features)
    
    # Save
    output_path = PROCESSED_DIR / 'team_injury_features.csv'
    df_injury.to_csv(output_path, index=False)
    print(f"\nSaved injury features to: {output_path}")
    
    # Summary
    print("\n[INJURY FEATURE SUMMARY]")
    print(df_injury[['injury_articles', 'negative_injury', 'key_player_concerns', 'injury_severity_score']].describe())
    
    return df_injury


def analyze_injury_correlation():
    """Test if injury news correlates with match performance."""
    print("\n" + "=" * 60)
    print("PHASE 2.3: INJURY CORRELATION WITH PERFORMANCE")
    print("=" * 60)
    
    # Load match data
    match_file = PROCESSED_DIR / 'rugby_features_with_sentiment.csv'
    if not match_file.exists():
        match_file = PROCESSED_DIR / 'rugby_features_with_opponent.csv'
    
    df_matches = pd.read_csv(match_file)
    date_col = 'game_date' if 'game_date' in df_matches.columns else 'date'
    df_matches['date'] = pd.to_datetime(df_matches[date_col])
    
    # Load injury features
    injury_file = PROCESSED_DIR / 'team_injury_features.csv'
    if not injury_file.exists():
        print("Injury features not generated. Run 'features' first.")
        return
    
    df_injury = pd.read_csv(injury_file)
    df_injury['date'] = pd.to_datetime(df_injury['date'])
    
    # Merge
    df = df_matches.merge(df_injury, on=['team', 'date'], how='left')
    
    # Filter to valid tries data
    df_valid = df[df['tries'].notna()].copy()
    print(f"Analyzing {len(df_valid)} matches with valid outcome data...")
    
    # Correlation analysis
    print("\n[CORRELATION: Injury Features vs Tries Scored]")
    injury_cols = ['injury_articles', 'negative_injury', 'positive_fitness', 
                   'key_player_concerns', 'injury_severity_score', 'net_injury_concern']
    
    for col in injury_cols:
        if col in df_valid.columns:
            valid_data = df_valid[[col, 'tries']].dropna()
            if len(valid_data) > 30:
                corr = valid_data[col].corr(valid_data['tries'])
                print(f"  {col:25} : r = {corr:+.4f} (n={len(valid_data)})")
    
    # Does injury concern predict fewer tries?
    print("\n[TRIES BY INJURY CONCERN LEVEL]")
    df_valid['injury_level'] = pd.cut(
        df_valid['net_injury_concern'].fillna(0),
        bins=[-100, -1, 0, 1, 100],
        labels=['Positive Fitness', 'No News', 'Minor Concern', 'Major Concern']
    )
    
    injury_tries = df_valid.groupby('injury_level', observed=True)['tries'].agg(['mean', 'std', 'count'])
    print(injury_tries)
    
    # Save enhanced dataset
    output_path = PROCESSED_DIR / 'rugby_features_with_injuries.csv'
    df.to_csv(output_path, index=False)
    print(f"\nSaved enhanced dataset to: {output_path}")
    
    return df


# =============================================================================
# CLI
# =============================================================================

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    
    command = sys.argv[1].lower()
    
    if command == 'extract':
        extract_all_injury_info()
    
    elif command == 'features':
        generate_injury_features()
    
    elif command == 'correlate':
        analyze_injury_correlation()
    
    elif command == 'all':
        extract_all_injury_info()
        generate_injury_features()
        analyze_injury_correlation()
    
    else:
        print(f"Unknown command: {command}")
        print(__doc__)
