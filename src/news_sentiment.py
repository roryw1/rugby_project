"""
News Sentiment Analysis for Rugby Predictions

This module adds sentiment analysis to the news dataset and creates
features that can be used in the prediction model.

THEORY: Why Sentiment Matters for Predictions
=============================================
1. Media sentiment reflects team morale and public perception
2. Negative coverage often correlates with:
   - Injury crises
   - Coaching instability  
   - Poor recent form
   - Internal conflicts
3. Positive coverage correlates with:
   - Winning momentum
   - Strong squad health
   - Confidence and cohesion

FEATURES CREATED:
- team_sentiment_7d: Average sentiment in last 7 days (recent form)
- team_sentiment_30d: Average sentiment in last 30 days (overall mood)
- team_news_volume_7d: Article count (more coverage = bigger matches/stories)
- sentiment_momentum: Change in sentiment (improving/declining)
- opponent_sentiment_diff: Your sentiment vs opponent's

Usage:
    python src/news_sentiment.py analyze     # Add sentiment to all articles
    python src/news_sentiment.py features    # Generate team sentiment features
    python src/news_sentiment.py correlate   # Test correlation with match results
"""

import sqlite3
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd
import numpy as np

# Try to import sentiment libraries
try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False
    print("TextBlob not installed. Run: pip install textblob")

# Paths
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / 'data'
NEWS_DB_PATH = DATA_DIR / 'news' / 'rugby_news.db'
PROCESSED_DIR = DATA_DIR / 'processed'


# =============================================================================
# SENTIMENT ANALYSIS
# =============================================================================

# Rugby-specific sentiment adjustments
# Some words have different meanings in rugby context
RUGBY_POSITIVE_WORDS = {
    'win', 'victory', 'triumph', 'dominant', 'impressive', 'brilliant',
    'outstanding', 'clinical', 'masterclass', 'champion', 'title',
    'comeback', 'resilient', 'strong', 'powerful', 'unstoppable',
    'unbeaten', 'confident', 'form', 'momentum', 'surge'
}

RUGBY_NEGATIVE_WORDS = {
    'loss', 'defeat', 'beaten', 'crushed', 'humiliated', 'collapse',
    'injury', 'injured', 'sidelined', 'ruled out', 'doubt', 'crisis',
    'sacked', 'fired', 'struggling', 'poor', 'disappointing', 'banned',
    'suspension', 'suspended', 'red card', 'citing', 'dropped', 'axed',
    'blow', 'setback', 'concern', 'worry', 'problem'
}

# Intensity modifiers
INTENSIFIERS = {'very', 'extremely', 'hugely', 'absolutely', 'completely'}
DIMINISHERS = {'slightly', 'somewhat', 'fairly', 'quite'}


def analyze_sentiment_textblob(text: str) -> Dict:
    """
    Analyze sentiment using TextBlob + rugby-specific adjustments.
    
    Returns:
        {
            'polarity': float (-1 to 1),      # negative to positive
            'subjectivity': float (0 to 1),   # factual to opinion
            'rugby_adjusted': float (-1 to 1) # adjusted for rugby context
        }
    """
    if not TEXTBLOB_AVAILABLE or not text:
        return {'polarity': 0.0, 'subjectivity': 0.0, 'rugby_adjusted': 0.0}
    
    # Clean text
    text_clean = text.lower()
    
    # Base sentiment from TextBlob
    blob = TextBlob(text)
    base_polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    
    # Rugby-specific adjustments
    adjustment = 0.0
    words = set(re.findall(r'\b\w+\b', text_clean))
    
    # Count rugby-specific sentiment words
    positive_count = len(words & RUGBY_POSITIVE_WORDS)
    negative_count = len(words & RUGBY_NEGATIVE_WORDS)
    
    # Adjust based on rugby context
    if positive_count > 0 or negative_count > 0:
        rugby_signal = (positive_count - negative_count) / (positive_count + negative_count + 1)
        adjustment = rugby_signal * 0.3  # Weight rugby context at 30%
    
    # Combine base sentiment with rugby adjustment
    rugby_adjusted = base_polarity * 0.7 + adjustment * 0.3
    rugby_adjusted = max(-1.0, min(1.0, rugby_adjusted))  # Clamp to [-1, 1]
    
    return {
        'polarity': round(base_polarity, 4),
        'subjectivity': round(subjectivity, 4),
        'rugby_adjusted': round(rugby_adjusted, 4)
    }


def add_sentiment_column():
    """Add sentiment column to database if not exists."""
    conn = sqlite3.connect(NEWS_DB_PATH)
    cursor = conn.cursor()
    
    # Check if column exists
    cursor.execute("PRAGMA table_info(articles)")
    columns = [col[1] for col in cursor.fetchall()]
    
    if 'sentiment_polarity' not in columns:
        cursor.execute('ALTER TABLE articles ADD COLUMN sentiment_polarity REAL')
    if 'sentiment_subjectivity' not in columns:
        cursor.execute('ALTER TABLE articles ADD COLUMN sentiment_subjectivity REAL')
    if 'sentiment_rugby' not in columns:
        cursor.execute('ALTER TABLE articles ADD COLUMN sentiment_rugby REAL')
    
    conn.commit()
    conn.close()
    print("Sentiment columns added to database.")


def analyze_all_articles():
    """
    Analyze sentiment for all articles in the database.
    """
    print("=" * 60)
    print("PHASE 1.1: SENTIMENT ANALYSIS")
    print("=" * 60)
    print("\nAnalyzing sentiment for all articles...")
    
    add_sentiment_column()
    
    conn = sqlite3.connect(NEWS_DB_PATH)
    cursor = conn.cursor()
    
    # Get articles without sentiment
    cursor.execute('''
        SELECT id, headline, summary 
        FROM articles 
        WHERE sentiment_polarity IS NULL
    ''')
    articles = cursor.fetchall()
    
    print(f"Found {len(articles)} articles to analyze...")
    
    analyzed = 0
    for article_id, headline, summary in articles:
        # Combine headline and summary for analysis
        text = f"{headline or ''} {summary or ''}"
        
        sentiment = analyze_sentiment_textblob(text)
        
        cursor.execute('''
            UPDATE articles 
            SET sentiment_polarity = ?,
                sentiment_subjectivity = ?,
                sentiment_rugby = ?
            WHERE id = ?
        ''', (
            sentiment['polarity'],
            sentiment['subjectivity'],
            sentiment['rugby_adjusted'],
            article_id
        ))
        
        analyzed += 1
        if analyzed % 500 == 0:
            conn.commit()
            print(f"  Analyzed {analyzed}/{len(articles)} articles...")
    
    conn.commit()
    conn.close()
    
    print(f"\nCompleted! Analyzed {analyzed} articles.")
    
    # Show sample results
    show_sentiment_samples()


def show_sentiment_samples():
    """Show sample sentiment results for validation."""
    conn = sqlite3.connect(NEWS_DB_PATH)
    
    print("\n" + "-" * 60)
    print("SAMPLE RESULTS (validating sentiment accuracy)")
    print("-" * 60)
    
    # Most positive articles
    print("\n[TOP 5 MOST POSITIVE ARTICLES]")
    df = pd.read_sql_query('''
        SELECT headline, sentiment_rugby, published_at
        FROM articles
        WHERE sentiment_rugby IS NOT NULL
        ORDER BY sentiment_rugby DESC
        LIMIT 5
    ''', conn)
    for _, row in df.iterrows():
        print(f"  {row['sentiment_rugby']:+.3f} | {row['headline'][:70]}...")
    
    # Most negative articles
    print("\n[TOP 5 MOST NEGATIVE ARTICLES]")
    df = pd.read_sql_query('''
        SELECT headline, sentiment_rugby, published_at
        FROM articles
        WHERE sentiment_rugby IS NOT NULL
        ORDER BY sentiment_rugby ASC
        LIMIT 5
    ''', conn)
    for _, row in df.iterrows():
        print(f"  {row['sentiment_rugby']:+.3f} | {row['headline'][:70]}...")
    
    # Overall distribution
    print("\n[SENTIMENT DISTRIBUTION]")
    df = pd.read_sql_query('''
        SELECT 
            CASE 
                WHEN sentiment_rugby < -0.3 THEN 'Very Negative'
                WHEN sentiment_rugby < -0.1 THEN 'Negative'
                WHEN sentiment_rugby < 0.1 THEN 'Neutral'
                WHEN sentiment_rugby < 0.3 THEN 'Positive'
                ELSE 'Very Positive'
            END as category,
            COUNT(*) as count
        FROM articles
        WHERE sentiment_rugby IS NOT NULL
        GROUP BY category
        ORDER BY 
            CASE category
                WHEN 'Very Negative' THEN 1
                WHEN 'Negative' THEN 2
                WHEN 'Neutral' THEN 3
                WHEN 'Positive' THEN 4
                WHEN 'Very Positive' THEN 5
            END
    ''', conn)
    for _, row in df.iterrows():
        print(f"  {row['category']:15} : {row['count']:,} articles")
    
    conn.close()


# =============================================================================
# TEAM SENTIMENT FEATURES
# =============================================================================

def calculate_team_sentiment_features(
    team: str,
    date: datetime,
    lookback_days: List[int] = [7, 30, 90]
) -> Dict:
    """
    Calculate sentiment features for a team at a given date.
    
    Features:
    - sentiment_Xd: Average sentiment over last X days
    - news_volume_Xd: Number of articles in last X days
    - sentiment_trend: Is sentiment improving or declining?
    """
    conn = sqlite3.connect(NEWS_DB_PATH)
    
    features = {}
    
    for days in lookback_days:
        start_date = (date - timedelta(days=days)).isoformat()
        end_date = date.isoformat()
        
        # Query articles mentioning this team in the period
        query = '''
            SELECT a.sentiment_rugby, a.published_at
            FROM articles a
            JOIN article_teams t ON a.id = t.article_id
            WHERE t.team = ?
            AND a.published_at >= ?
            AND a.published_at < ?
            AND a.sentiment_rugby IS NOT NULL
        '''
        
        df = pd.read_sql_query(query, conn, params=(team.lower(), start_date, end_date))
        
        if len(df) > 0:
            features[f'sentiment_{days}d'] = df['sentiment_rugby'].mean()
            features[f'sentiment_{days}d_std'] = df['sentiment_rugby'].std()
            features[f'news_volume_{days}d'] = len(df)
        else:
            features[f'sentiment_{days}d'] = 0.0
            features[f'sentiment_{days}d_std'] = 0.0
            features[f'news_volume_{days}d'] = 0
    
    # Calculate sentiment momentum (7d vs 30d)
    if features.get('sentiment_7d') and features.get('sentiment_30d'):
        features['sentiment_momentum'] = features['sentiment_7d'] - features['sentiment_30d']
    else:
        features['sentiment_momentum'] = 0.0
    
    conn.close()
    return features


def generate_match_sentiment_features():
    """
    Generate sentiment features for all historical matches.
    This creates a new CSV that can be joined with match data.
    """
    print("\n" + "=" * 60)
    print("PHASE 1.2: GENERATING TEAM SENTIMENT FEATURES")
    print("=" * 60)
    
    # Load match data
    match_file = PROCESSED_DIR / 'rugby_features_with_opponent.csv'
    if not match_file.exists():
        print(f"Match data not found: {match_file}")
        return None
    
    df_matches = pd.read_csv(match_file)
    print(f"Loaded {len(df_matches)} match records")
    
    # Parse dates - column is 'game_date' in this dataset
    date_col = 'game_date' if 'game_date' in df_matches.columns else 'date'
    df_matches['date'] = pd.to_datetime(df_matches[date_col])
    
    # Get opponent column
    opp_col = 'team_opp' if 'team_opp' in df_matches.columns else 'opponent'
    
    # Get unique team-date combinations
    team_dates = []
    for _, row in df_matches.iterrows():
        team_dates.append((row['team'], row['date']))
        team_dates.append((row[opp_col], row['date']))
    
    team_dates = list(set(team_dates))
    print(f"Calculating sentiment for {len(team_dates)} team-date combinations...")
    
    # Calculate features for each
    sentiment_features = []
    for i, (team, date) in enumerate(team_dates):
        features = calculate_team_sentiment_features(team, date)
        features['team'] = team
        features['date'] = date
        sentiment_features.append(features)
        
        if (i + 1) % 500 == 0:
            print(f"  Processed {i+1}/{len(team_dates)}...")
    
    df_sentiment = pd.DataFrame(sentiment_features)
    
    # Save sentiment features
    output_path = PROCESSED_DIR / 'team_sentiment_features.csv'
    df_sentiment.to_csv(output_path, index=False)
    print(f"\nSaved sentiment features to: {output_path}")
    
    # Show summary statistics
    print("\n[SENTIMENT FEATURE SUMMARY]")
    print(df_sentiment.describe())
    
    return df_sentiment


# =============================================================================
# CORRELATION ANALYSIS
# =============================================================================

def analyze_sentiment_correlation():
    """
    Test if sentiment correlates with match outcomes.
    This determines if sentiment should be added to the prediction model.
    """
    print("\n" + "=" * 60)
    print("PHASE 1.3: CORRELATION WITH MATCH OUTCOMES")
    print("=" * 60)
    
    # Load match data
    match_file = PROCESSED_DIR / 'rugby_features_with_opponent.csv'
    df_matches = pd.read_csv(match_file)
    
    # Parse dates - column is 'game_date' in this dataset
    date_col = 'game_date' if 'game_date' in df_matches.columns else 'date'
    df_matches['date'] = pd.to_datetime(df_matches[date_col])
    
    # Get opponent column name
    opp_col = 'team_opp' if 'team_opp' in df_matches.columns else 'opponent'
    df_matches['opponent'] = df_matches[opp_col]
    
    # Load sentiment features
    sentiment_file = PROCESSED_DIR / 'team_sentiment_features.csv'
    if not sentiment_file.exists():
        print("Sentiment features not generated. Run 'features' first.")
        return
    
    df_sentiment = pd.read_csv(sentiment_file)
    df_sentiment['date'] = pd.to_datetime(df_sentiment['date'])
    
    # Merge sentiment with matches
    df = df_matches.merge(
        df_sentiment,
        on=['team', 'date'],
        how='left'
    )
    
    # Also merge opponent sentiment
    df_sentiment_opp = df_sentiment.copy()
    df_sentiment_opp.columns = ['opponent' if c == 'team' else f'opp_{c}' if c != 'date' else c 
                                 for c in df_sentiment_opp.columns]
    
    df = df.merge(
        df_sentiment_opp,
        on=['opponent', 'date'],
        how='left',
        suffixes=('', '_opponent')
    )
    
    # Calculate sentiment differential
    df['sentiment_diff_7d'] = df['sentiment_7d'].fillna(0) - df['opp_sentiment_7d'].fillna(0)
    df['sentiment_diff_30d'] = df['sentiment_30d'].fillna(0) - df['opp_sentiment_30d'].fillna(0)
    
    # Calculate outcome variables
    if 'tries' in df.columns:
        # Filter to rows with valid tries data
        df_valid = df[df['tries'].notna()].copy()
        
        print(f"\nAnalyzing {len(df_valid)} matches with valid outcome data...")
        
        # Correlation with tries scored
        print("\n[CORRELATION: Sentiment vs Tries Scored]")
        sentiment_cols = ['sentiment_7d', 'sentiment_30d', 'sentiment_momentum',
                         'sentiment_diff_7d', 'sentiment_diff_30d', 'news_volume_7d']
        
        for col in sentiment_cols:
            if col in df_valid.columns:
                valid_data = df_valid[[col, 'tries']].dropna()
                if len(valid_data) > 30:
                    corr = valid_data[col].corr(valid_data['tries'])
                    print(f"  {col:25} : r = {corr:+.4f} (n={len(valid_data)})")
        
        # Does positive sentiment predict more tries?
        print("\n[TRIES BY SENTIMENT CATEGORY]")
        df_valid['sentiment_category'] = pd.cut(
            df_valid['sentiment_7d'],
            bins=[-1, -0.1, 0.1, 1],
            labels=['Negative', 'Neutral', 'Positive']
        )
        
        sentiment_tries = df_valid.groupby('sentiment_category')['tries'].agg(['mean', 'std', 'count'])
        print(sentiment_tries)
        
        # Statistical significance test
        from scipy import stats
        
        positive = df_valid[df_valid['sentiment_category'] == 'Positive']['tries'].dropna()
        negative = df_valid[df_valid['sentiment_category'] == 'Negative']['tries'].dropna()
        
        if len(positive) > 10 and len(negative) > 10:
            t_stat, p_value = stats.ttest_ind(positive, negative)
            print(f"\n[T-TEST: Positive vs Negative Sentiment]")
            print(f"  Positive sentiment avg tries: {positive.mean():.2f}")
            print(f"  Negative sentiment avg tries: {negative.mean():.2f}")
            print(f"  Difference: {positive.mean() - negative.mean():+.2f} tries")
            print(f"  t-statistic: {t_stat:.3f}")
            print(f"  p-value: {p_value:.4f}")
            
            if p_value < 0.05:
                print("\n  *** SIGNIFICANT! Sentiment predicts performance ***")
                print("  Recommendation: ADD sentiment features to prediction model")
            else:
                print("\n  Not statistically significant at p<0.05")
                print("  May still be useful as weak signal in ensemble")
    
    # Save merged dataset for model training
    output_path = PROCESSED_DIR / 'rugby_features_with_sentiment.csv'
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
    
    if command == 'analyze':
        analyze_all_articles()
    
    elif command == 'features':
        generate_match_sentiment_features()
    
    elif command == 'correlate':
        analyze_sentiment_correlation()
    
    elif command == 'all':
        # Run full pipeline
        analyze_all_articles()
        generate_match_sentiment_features()
        analyze_sentiment_correlation()
    
    else:
        print(f"Unknown command: {command}")
        print(__doc__)
