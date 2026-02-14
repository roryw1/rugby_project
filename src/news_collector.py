"""
Rugby News Collector - Historical Dataset Builder

Collects rugby news from multiple APIs and stores in a persistent database.
Designed to build a large historical dataset over time.

Sources:
- The Guardian API (FREE - archive back to 1999!)
- NewsAPI.org (FREE tier: 100 req/day, 1 month history)
- GNews API (FREE tier available)
- Web scraping fallback

Usage:
    python src/news_collector.py collect          # Collect today's news
    python src/news_collector.py backfill 30      # Backfill last 30 days
    python src/news_collector.py backfill 365     # Backfill last year (Guardian only)
    python src/news_collector.py stats            # Show dataset statistics
    python src/news_collector.py export           # Export to CSV
"""

import json
import os
import hashlib
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

import requests
import pandas as pd

# =============================================================================
# CONFIGURATION
# =============================================================================

ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / 'data'
NEWS_DB_PATH = DATA_DIR / 'news' / 'rugby_news.db'

# Ensure directory exists
(DATA_DIR / 'news').mkdir(parents=True, exist_ok=True)

# API Keys (set via environment variables)
GUARDIAN_API_KEY = os.getenv('GUARDIAN_API_KEY', 'test')  # 'test' works for basic access!
NEWSAPI_KEY = os.getenv('NEWSAPI_KEY')  # Optional - get free key at newsapi.org
GNEWS_API_KEY = os.getenv('GNEWS_API_KEY')  # Optional - get free key at gnews.io

# Request headers
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
}

# Rugby-related search terms for filtering
RUGBY_KEYWORDS = [
    'rugby', 'six nations', 'premiership rugby', 'top 14', 'urc',
    'all blacks', 'springboks', 'wallabies', 'lions tour',
    'world rugby', 'rugby world cup', 'autumn nations',
    'champions cup', 'challenge cup', 'super rugby'
]

# Team names for tagging
TEAM_NAMES = {
    # National teams
    'ireland': ['ireland', 'irish rugby'],
    'england': ['england', 'english rugby', 'eddie jones'],
    'france': ['france', 'french rugby', 'les bleus'],
    'wales': ['wales', 'welsh rugby'],
    'scotland': ['scotland', 'scottish rugby'],
    'italy': ['italy', 'italian rugby', 'azzurri'],
    'south africa': ['south africa', 'springboks', 'boks'],
    'new zealand': ['new zealand', 'all blacks'],
    'australia': ['australia', 'wallabies'],
    'argentina': ['argentina', 'pumas', 'los pumas'],
    'fiji': ['fiji', 'fijian'],
    'japan': ['japan', 'brave blossoms'],
    # Special - British & Irish Lions (touring team)
    'british irish lions': ['british and irish lions', 'lions tour', 'b&i lions', 'warren gatland'],
    # Club teams - Premiership
    'saracens': ['saracens'],
    'leicester': ['leicester tigers', 'leicester'],
    'bath': ['bath rugby', 'bath'],
    'sale': ['sale sharks'],
    'harlequins': ['harlequins', 'quins'],
    'exeter': ['exeter chiefs'],
    'northampton': ['northampton saints'],
    'bristol': ['bristol bears'],
    'gloucester': ['gloucester rugby', 'gloucester'],
    'newcastle': ['newcastle falcons'],
    # Club teams - URC Irish
    'leinster': ['leinster'],
    'munster': ['munster'],
    'ulster': ['ulster'],
    'connacht': ['connacht'],
    # Club teams - URC South African
    'bulls': ['bulls', 'blue bulls'],
    'stormers': ['stormers', 'wp rugby'],
    'sharks': ['sharks', 'cell c sharks'],
    'lions sa': ['golden lions', 'emirates lions', 'johannesburg lions'],
    # Club teams - URC Welsh
    'ospreys': ['ospreys'],
    'scarlets': ['scarlets'],
    'cardiff': ['cardiff rugby', 'cardiff blues'],
    'dragons': ['dragons'],
    # Club teams - URC Scottish/Italian
    'edinburgh': ['edinburgh rugby', 'edinburgh'],
    'glasgow': ['glasgow warriors'],
    'benetton': ['benetton', 'treviso'],
    'zebre': ['zebre'],
    # Club teams - Top 14
    'toulouse': ['toulouse', 'stade toulousain'],
    'la rochelle': ['la rochelle', 'stade rochelais'],
    'racing 92': ['racing 92', 'racing metro'],
    'toulon': ['toulon', 'rc toulon'],
    'clermont': ['clermont', 'asm clermont'],
    'bordeaux': ['bordeaux', 'union bordeaux'],
    'montpellier': ['montpellier'],
    'stade francais': ['stade francais', 'stade français'],
    'lyon': ['lyon ou', 'lou rugby'],
    'castres': ['castres'],
}


# =============================================================================
# DATABASE SETUP
# =============================================================================

def init_database():
    """Initialize SQLite database with proper schema."""
    conn = sqlite3.connect(NEWS_DB_PATH)
    cursor = conn.cursor()
    
    # Main articles table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS articles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url_hash TEXT UNIQUE,
            url TEXT,
            headline TEXT,
            summary TEXT,
            source TEXT,
            source_api TEXT,
            published_at TEXT,
            collected_at TEXT,
            section TEXT,
            word_count INTEGER,
            raw_json TEXT
        )
    ''')
    
    # Team mentions table (many-to-many)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS article_teams (
            article_id INTEGER,
            team TEXT,
            FOREIGN KEY (article_id) REFERENCES articles(id),
            PRIMARY KEY (article_id, team)
        )
    ''')
    
    # Collection runs log
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS collection_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_at TEXT,
            source TEXT,
            articles_found INTEGER,
            articles_new INTEGER,
            date_from TEXT,
            date_to TEXT
        )
    ''')
    
    # Indexes for faster queries
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_published_at ON articles(published_at)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_source ON articles(source)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_team ON article_teams(team)')
    
    conn.commit()
    conn.close()
    print(f"Database initialized at: {NEWS_DB_PATH}")


def get_url_hash(url: str) -> str:
    """Generate unique hash for URL to prevent duplicates."""
    return hashlib.md5(url.encode()).hexdigest()


def article_exists(conn, url: str) -> bool:
    """Check if article already exists in database."""
    cursor = conn.cursor()
    cursor.execute('SELECT 1 FROM articles WHERE url_hash = ?', (get_url_hash(url),))
    return cursor.fetchone() is not None


def save_article(conn, article: Dict) -> Optional[int]:
    """Save article to database. Returns article ID if new, None if duplicate."""
    url = article.get('url', '')
    if not url:
        return None
    
    url_hash = get_url_hash(url)
    
    cursor = conn.cursor()
    try:
        cursor.execute('''
            INSERT INTO articles (url_hash, url, headline, summary, source, source_api,
                                  published_at, collected_at, section, word_count, raw_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            url_hash,
            url,
            article.get('headline', ''),
            article.get('summary', ''),
            article.get('source', ''),
            article.get('source_api', ''),
            article.get('published_at', ''),
            datetime.now().isoformat(),
            article.get('section', ''),
            article.get('word_count', 0),
            json.dumps(article.get('raw', {}))
        ))
        article_id = cursor.lastrowid
        
        # Save team mentions
        teams = extract_team_mentions(article.get('headline', '') + ' ' + article.get('summary', ''))
        for team in teams:
            try:
                cursor.execute('INSERT INTO article_teams (article_id, team) VALUES (?, ?)',
                             (article_id, team))
            except sqlite3.IntegrityError:
                pass  # Duplicate team mention
        
        conn.commit()
        return article_id
    except sqlite3.IntegrityError:
        return None  # Duplicate article


def extract_team_mentions(text: str) -> List[str]:
    """Extract team names mentioned in text."""
    text_lower = text.lower()
    mentioned_teams = []
    
    for team, keywords in TEAM_NAMES.items():
        for keyword in keywords:
            if keyword in text_lower:
                mentioned_teams.append(team)
                break
    
    return mentioned_teams


# =============================================================================
# THE GUARDIAN API (FREE - Best for historical data!)
# =============================================================================

def fetch_guardian_articles(
    from_date: str = None,
    to_date: str = None,
    page: int = 1,
    page_size: int = 50
) -> Tuple[List[Dict], int]:
    """
    Fetch rugby articles from The Guardian API.
    
    FREE API with:
    - Archive back to 1999
    - 5,000 calls/day
    - Full article text available
    
    Args:
        from_date: Start date (YYYY-MM-DD)
        to_date: End date (YYYY-MM-DD)
        page: Page number
        page_size: Results per page (max 50)
    
    Returns:
        Tuple of (articles list, total pages)
    """
    url = "https://content.guardianapis.com/search"
    
    params = {
        'api-key': GUARDIAN_API_KEY,
        'section': 'sport',
        'tag': 'sport/rugby-union',
        'show-fields': 'headline,trailText,wordcount,byline',
        'page-size': page_size,
        'page': page,
        'order-by': 'newest'
    }
    
    if from_date:
        params['from-date'] = from_date
    if to_date:
        params['to-date'] = to_date
    
    try:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        if data.get('response', {}).get('status') != 'ok':
            print(f"Guardian API error: {data}")
            return [], 0
        
        results = data['response'].get('results', [])
        total_pages = data['response'].get('pages', 0)
        
        articles = []
        for item in results:
            fields = item.get('fields', {})
            articles.append({
                'url': item.get('webUrl', ''),
                'headline': fields.get('headline', item.get('webTitle', '')),
                'summary': fields.get('trailText', ''),
                'source': 'The Guardian',
                'source_api': 'guardian',
                'published_at': item.get('webPublicationDate', ''),
                'section': item.get('sectionName', ''),
                'word_count': int(fields.get('wordcount', 0) or 0),
                'raw': item
            })
        
        return articles, total_pages
        
    except Exception as e:
        print(f"Guardian API error: {e}")
        return [], 0


def collect_guardian_range(from_date: str, to_date: str) -> int:
    """Collect all Guardian articles in date range. Returns count of new articles."""
    print(f"Collecting Guardian articles from {from_date} to {to_date}...")
    
    conn = sqlite3.connect(NEWS_DB_PATH)
    new_count = 0
    
    # First request to get total pages
    articles, total_pages = fetch_guardian_articles(from_date, to_date, page=1)
    
    for article in articles:
        if save_article(conn, article):
            new_count += 1
    
    print(f"  Page 1/{total_pages}: {len(articles)} articles ({new_count} new)")
    
    # Fetch remaining pages
    for page in range(2, min(total_pages + 1, 100)):  # Limit to 100 pages per run
        time.sleep(0.2)  # Rate limiting
        articles, _ = fetch_guardian_articles(from_date, to_date, page=page)
        
        page_new = 0
        for article in articles:
            if save_article(conn, article):
                page_new += 1
                new_count += 1
        
        print(f"  Page {page}/{total_pages}: {len(articles)} articles ({page_new} new)")
    
    # Log the run
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO collection_runs (run_at, source, articles_found, articles_new, date_from, date_to)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (datetime.now().isoformat(), 'guardian', total_pages * 50, new_count, from_date, to_date))
    conn.commit()
    conn.close()
    
    return new_count


# =============================================================================
# NEWSAPI.ORG (FREE tier: 100 req/day, 1 month history)
# =============================================================================

def fetch_newsapi_articles(
    query: str = 'rugby',
    from_date: str = None,
    to_date: str = None,
    page: int = 1
) -> List[Dict]:
    """
    Fetch articles from NewsAPI.org.
    
    FREE tier:
    - 100 requests/day
    - 1 month history
    - 100 articles per request
    """
    if not NEWSAPI_KEY:
        return []
    
    url = "https://newsapi.org/v2/everything"
    
    params = {
        'apiKey': NEWSAPI_KEY,
        'q': query,
        'language': 'en',
        'sortBy': 'publishedAt',
        'pageSize': 100,
        'page': page
    }
    
    if from_date:
        params['from'] = from_date
    if to_date:
        params['to'] = to_date
    
    try:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        if data.get('status') != 'ok':
            print(f"NewsAPI error: {data.get('message', 'Unknown error')}")
            return []
        
        articles = []
        for item in data.get('articles', []):
            # Filter for rugby content
            title = item.get('title', '').lower()
            desc = item.get('description', '').lower()
            
            if not any(kw in title or kw in desc for kw in RUGBY_KEYWORDS):
                continue
            
            articles.append({
                'url': item.get('url', ''),
                'headline': item.get('title', ''),
                'summary': item.get('description', ''),
                'source': item.get('source', {}).get('name', 'Unknown'),
                'source_api': 'newsapi',
                'published_at': item.get('publishedAt', ''),
                'section': 'sport',
                'word_count': 0,
                'raw': item
            })
        
        return articles
        
    except Exception as e:
        print(f"NewsAPI error: {e}")
        return []


def collect_newsapi() -> int:
    """Collect rugby articles from NewsAPI (last month)."""
    if not NEWSAPI_KEY:
        print("NewsAPI key not set. Skipping...")
        return 0
    
    print("Collecting from NewsAPI...")
    conn = sqlite3.connect(NEWS_DB_PATH)
    new_count = 0
    
    # Search for different rugby terms
    search_terms = ['rugby union', 'six nations rugby', 'premiership rugby', 'all blacks']
    
    for term in search_terms:
        articles = fetch_newsapi_articles(query=term)
        
        term_new = 0
        for article in articles:
            if save_article(conn, article):
                term_new += 1
                new_count += 1
        
        print(f"  '{term}': {len(articles)} articles ({term_new} new)")
        time.sleep(1)  # Rate limiting
    
    conn.close()
    return new_count


# =============================================================================
# GNEWS API (FREE tier available)
# =============================================================================

def fetch_gnews_articles(query: str = 'rugby') -> List[Dict]:
    """
    Fetch articles from GNews API.
    
    FREE tier:
    - 100 requests/day
    - 10 articles per request
    """
    if not GNEWS_API_KEY:
        return []
    
    url = "https://gnews.io/api/v4/search"
    
    params = {
        'token': GNEWS_API_KEY,
        'q': query,
        'lang': 'en',
        'max': 10
    }
    
    try:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        articles = []
        for item in data.get('articles', []):
            articles.append({
                'url': item.get('url', ''),
                'headline': item.get('title', ''),
                'summary': item.get('description', ''),
                'source': item.get('source', {}).get('name', 'Unknown'),
                'source_api': 'gnews',
                'published_at': item.get('publishedAt', ''),
                'section': 'sport',
                'word_count': 0,
                'raw': item
            })
        
        return articles
        
    except Exception as e:
        print(f"GNews error: {e}")
        return []


# =============================================================================
# WEB SCRAPING FALLBACK
# =============================================================================

def collect_from_scraper() -> int:
    """Collect news using existing web scraper as fallback."""
    try:
        from data_pipeline import fetch_all_sources_headlines
        
        print("Collecting from web scrapers (ESPN, BBC, etc.)...")
        conn = sqlite3.connect(NEWS_DB_PATH)
        new_count = 0
        
        headlines = fetch_all_sources_headlines()
        
        for h in headlines:
            article = {
                'url': h.get('url', ''),
                'headline': h.get('headline', ''),
                'summary': '',
                'source': h.get('source', 'Unknown'),
                'source_api': 'scraper',
                'published_at': h.get('fetched_at', datetime.now().isoformat()),
                'section': 'sport',
                'word_count': 0,
                'raw': h
            }
            if save_article(conn, article):
                new_count += 1
        
        print(f"  Web scrapers: {len(headlines)} articles ({new_count} new)")
        conn.close()
        return new_count
        
    except Exception as e:
        print(f"Scraper error: {e}")
        return 0


# =============================================================================
# MAIN COLLECTION FUNCTIONS
# =============================================================================

def collect_today() -> Dict:
    """Collect today's news from all sources."""
    print(f"\n{'='*60}")
    print(f"RUGBY NEWS COLLECTION - {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*60}\n")
    
    init_database()
    
    today = datetime.now().strftime('%Y-%m-%d')
    yesterday = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
    
    results = {
        'guardian': 0,
        'newsapi': 0,
        'gnews': 0,
        'scraper': 0
    }
    
    # The Guardian (FREE, most reliable)
    results['guardian'] = collect_guardian_range(yesterday, today)
    
    # NewsAPI (if key available)
    results['newsapi'] = collect_newsapi()
    
    # GNews (if key available)
    if GNEWS_API_KEY:
        print("Collecting from GNews...")
        conn = sqlite3.connect(NEWS_DB_PATH)
        articles = fetch_gnews_articles('rugby union')
        for article in articles:
            if save_article(conn, article):
                results['gnews'] += 1
        conn.close()
        print(f"  GNews: {results['gnews']} new articles")
    
    # Web scraper fallback
    results['scraper'] = collect_from_scraper()
    
    total = sum(results.values())
    print(f"\n{'='*60}")
    print(f"COLLECTION COMPLETE: {total} new articles")
    print(f"{'='*60}\n")
    
    return results


def backfill_guardian(days: int = 30) -> int:
    """
    Backfill historical articles from The Guardian.
    
    The Guardian API has archives back to 1999!
    """
    print(f"\n{'='*60}")
    print(f"BACKFILLING {days} DAYS FROM THE GUARDIAN")
    print(f"{'='*60}\n")
    
    init_database()
    
    total_new = 0
    
    # Process in weekly chunks
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    
    current = start_date
    while current < end_date:
        chunk_end = min(current + timedelta(days=7), end_date)
        
        from_str = current.strftime('%Y-%m-%d')
        to_str = chunk_end.strftime('%Y-%m-%d')
        
        new_count = collect_guardian_range(from_str, to_str)
        total_new += new_count
        
        current = chunk_end
        time.sleep(1)  # Be nice to the API
    
    print(f"\n{'='*60}")
    print(f"BACKFILL COMPLETE: {total_new} new articles")
    print(f"{'='*60}\n")
    
    return total_new


def get_stats() -> Dict:
    """Get statistics about the collected dataset."""
    init_database()
    conn = sqlite3.connect(NEWS_DB_PATH)
    cursor = conn.cursor()
    
    stats = {}
    
    # Total articles
    cursor.execute('SELECT COUNT(*) FROM articles')
    stats['total_articles'] = cursor.fetchone()[0]
    
    # Articles by source
    cursor.execute('SELECT source_api, COUNT(*) FROM articles GROUP BY source_api')
    stats['by_api'] = dict(cursor.fetchall())
    
    cursor.execute('SELECT source, COUNT(*) FROM articles GROUP BY source ORDER BY COUNT(*) DESC LIMIT 20')
    stats['by_source'] = dict(cursor.fetchall())
    
    # Date range
    cursor.execute('SELECT MIN(published_at), MAX(published_at) FROM articles')
    min_date, max_date = cursor.fetchone()
    stats['date_range'] = {'from': min_date, 'to': max_date}
    
    # Articles by month
    cursor.execute('''
        SELECT strftime('%Y-%m', published_at) as month, COUNT(*) 
        FROM articles 
        WHERE published_at IS NOT NULL AND published_at != ''
        GROUP BY month 
        ORDER BY month DESC
        LIMIT 12
    ''')
    stats['by_month'] = dict(cursor.fetchall())
    
    # Team mentions
    cursor.execute('SELECT team, COUNT(*) FROM article_teams GROUP BY team ORDER BY COUNT(*) DESC LIMIT 20')
    stats['team_mentions'] = dict(cursor.fetchall())
    
    conn.close()
    return stats


def export_to_csv(output_path: str = None) -> str:
    """Export dataset to CSV."""
    init_database()
    
    if output_path is None:
        output_path = DATA_DIR / 'news' / f'rugby_news_export_{datetime.now().strftime("%Y%m%d")}.csv'
    
    conn = sqlite3.connect(NEWS_DB_PATH)
    
    # Export articles with team mentions
    query = '''
        SELECT 
            a.url,
            a.headline,
            a.summary,
            a.source,
            a.source_api,
            a.published_at,
            a.collected_at,
            a.section,
            a.word_count,
            GROUP_CONCAT(t.team, ', ') as teams_mentioned
        FROM articles a
        LEFT JOIN article_teams t ON a.id = t.article_id
        GROUP BY a.id
        ORDER BY a.published_at DESC
    '''
    
    df = pd.read_sql_query(query, conn)
    df.to_csv(output_path, index=False)
    
    conn.close()
    print(f"Exported {len(df)} articles to {output_path}")
    
    return str(output_path)


def print_stats():
    """Print formatted statistics."""
    stats = get_stats()
    
    print(f"\n{'='*60}")
    print("RUGBY NEWS DATASET STATISTICS")
    print(f"{'='*60}\n")
    
    print(f"Total Articles: {stats['total_articles']:,}")
    date_from = stats['date_range']['from'][:10] if stats['date_range']['from'] else 'N/A'
    date_to = stats['date_range']['to'][:10] if stats['date_range']['to'] else 'N/A'
    print(f"Date Range: {date_from} to {date_to}")
    
    print(f"\nBy API Source:")
    for api, count in stats['by_api'].items():
        print(f"   {api}: {count:,}")
    
    print(f"\nTop News Sources:")
    for source, count in list(stats['by_source'].items())[:10]:
        print(f"   {source}: {count:,}")
    
    print(f"\nTop Team Mentions:")
    for team, count in list(stats['team_mentions'].items())[:15]:
        print(f"   {team}: {count:,}")
    
    print(f"\nArticles by Month (last 12):")
    for month, count in stats['by_month'].items():
        print(f"   {month}: {count:,}")
    
    print()


def retag_all_articles():
    """Re-tag all existing articles with updated team names."""
    print("Re-tagging all articles with updated team names...")
    
    conn = sqlite3.connect(NEWS_DB_PATH)
    cursor = conn.cursor()
    
    # Clear existing team tags
    cursor.execute('DELETE FROM article_teams')
    conn.commit()
    
    # Get all articles
    cursor.execute('SELECT id, headline, summary FROM articles')
    articles = cursor.fetchall()
    
    total_tags = 0
    for article_id, headline, summary in articles:
        text = (headline or '') + ' ' + (summary or '')
        teams = extract_team_mentions(text)
        
        for team in teams:
            try:
                cursor.execute('INSERT INTO article_teams (article_id, team) VALUES (?, ?)',
                             (article_id, team))
                total_tags += 1
            except sqlite3.IntegrityError:
                pass
    
    conn.commit()
    conn.close()
    
    print(f"Re-tagged {len(articles)} articles with {total_tags} team mentions")


# =============================================================================
# CLI INTERFACE
# =============================================================================

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    
    command = sys.argv[1].lower()
    
    if command == 'collect':
        collect_today()
    
    elif command == 'backfill':
        days = int(sys.argv[2]) if len(sys.argv) > 2 else 30
        backfill_guardian(days)
    
    elif command == 'stats':
        print_stats()
    
    elif command == 'export':
        output = sys.argv[2] if len(sys.argv) > 2 else None
        export_to_csv(output)
    
    elif command == 'init':
        init_database()
    
    elif command == 'retag':
        retag_all_articles()
    
    else:
        print(f"Unknown command: {command}")
        print(__doc__)
