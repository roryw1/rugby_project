"""
Rugby Data Pipeline.

Fetches and updates rugby data from various sources:
- ESPN Rugby news and team updates
- BBC Sport Rugby
- RugbyPass
- Planet Rugby  
- The Guardian Rugby
- World Rugby official
- Sky Sports Rugby

Can be run manually or scheduled via cron/GitHub Actions.
"""

import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from bs4 import BeautifulSoup
import pandas as pd

# Paths
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / 'data'
NEWS_DIR = DATA_DIR / 'news'
RAW_DIR = DATA_DIR / 'raw'

# Ensure directories exist
NEWS_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# NEWS SOURCES CONFIGURATION
# =============================================================================

NEWS_SOURCES = {
    'espn': {
        'name': 'ESPN',
        'url': 'https://www.espn.com/rugby',
        'enabled': True,
    },
    'bbc': {
        'name': 'BBC Sport',
        'url': 'https://www.bbc.com/sport/rugby-union',
        'enabled': True,
    },
    'rugbypass': {
        'name': 'RugbyPass',
        'url': 'https://www.rugbypass.com/news/',
        'enabled': True,
    },
    'guardian': {
        'name': 'The Guardian',
        'url': 'https://www.theguardian.com/sport/rugby-union',
        'enabled': True,
    },
    'planetrugby': {
        'name': 'Planet Rugby',
        'url': 'https://www.planetrugby.com/news/',
        'enabled': True,
    },
    'skysports': {
        'name': 'Sky Sports',
        'url': 'https://www.skysports.com/rugby-union/news',
        'enabled': True,
    },
    'worldrugby': {
        'name': 'World Rugby',
        'url': 'https://www.world.rugby/news',
        'enabled': True,
    },
}


# ESPN URLs
ESPN_RUGBY_BASE = "https://www.espn.com/rugby"
ESPN_NEWS_URL = f"{ESPN_RUGBY_BASE}/story"
ESPN_TEAMS = {
    # Six Nations (National Teams)
    'ireland': 'https://www.espn.com/rugby/team/_/id/1205/ireland',
    'france': 'https://www.espn.com/rugby/team/_/id/1204/france',
    'england': 'https://www.espn.com/rugby/team/_/id/1203/england',
    'wales': 'https://www.espn.com/rugby/team/_/id/1207/wales',
    'scotland': 'https://www.espn.com/rugby/team/_/id/1206/scotland',
    'italy': 'https://www.espn.com/rugby/team/_/id/1228/italy',
    # Southern Hemisphere (National Teams)
    'south africa': 'https://www.espn.com/rugby/team/_/id/1220/south-africa',
    'new zealand': 'https://www.espn.com/rugby/team/_/id/1218/new-zealand',
    'australia': 'https://www.espn.com/rugby/team/_/id/1200/australia',
    'argentina': 'https://www.espn.com/rugby/team/_/id/1196/argentina',
    'fiji': 'https://www.espn.com/rugby/team/_/id/1211/fiji',
    'japan': 'https://www.espn.com/rugby/team/_/id/1215/japan',
    # URC - Irish
    'leinster': 'https://www.espn.com/rugby/team/_/id/1190/leinster',
    'munster': 'https://www.espn.com/rugby/team/_/id/1192/munster',
    'ulster': 'https://www.espn.com/rugby/team/_/id/1194/ulster',
    'connacht': 'https://www.espn.com/rugby/team/_/id/1188/connacht',
    # URC - South African
    'bulls': 'https://www.espn.com/rugby/team/_/id/1234/bulls',
    'stormers': 'https://www.espn.com/rugby/team/_/id/1237/stormers',
    'sharks': 'https://www.espn.com/rugby/team/_/id/1236/sharks',
    'lions': 'https://www.espn.com/rugby/team/_/id/1235/lions',
    # URC - Welsh
    'ospreys': 'https://www.espn.com/rugby/team/_/id/1193/ospreys',
    'scarlets': 'https://www.espn.com/rugby/team/_/id/1195/scarlets',
    'cardiff': 'https://www.espn.com/rugby/team/_/id/1187/cardiff-rugby',
    'dragons': 'https://www.espn.com/rugby/team/_/id/1189/dragons',
    # URC - Scottish/Italian
    'edinburgh': 'https://www.espn.com/rugby/team/_/id/1180/edinburgh',
    'glasgow warriors': 'https://www.espn.com/rugby/team/_/id/1181/glasgow-warriors',
    'benetton': 'https://www.espn.com/rugby/team/_/id/1175/benetton',
    'zebre': 'https://www.espn.com/rugby/team/_/id/1186/zebre',
    # Premiership
    'saracens': 'https://www.espn.com/rugby/team/_/id/1172/saracens',
    'leicester tigers': 'https://www.espn.com/rugby/team/_/id/1169/leicester-tigers',
    'bath rugby': 'https://www.espn.com/rugby/team/_/id/1163/bath-rugby',
    'sale sharks': 'https://www.espn.com/rugby/team/_/id/1171/sale-sharks',
    'harlequins': 'https://www.espn.com/rugby/team/_/id/1167/harlequins',
    'exeter chiefs': 'https://www.espn.com/rugby/team/_/id/1165/exeter-chiefs',
    'northampton saints': 'https://www.espn.com/rugby/team/_/id/1170/northampton-saints',
    'bristol bears': 'https://www.espn.com/rugby/team/_/id/1164/bristol-bears',
    'newcastle falcons': 'https://www.espn.com/rugby/team/_/id/1253/newcastle-falcons',
    'gloucester rugby': 'https://www.espn.com/rugby/team/_/id/1166/gloucester-rugby',
    # Top 14
    'toulouse': 'https://www.espn.com/rugby/team/_/id/1159/toulouse',
    'la rochelle': 'https://www.espn.com/rugby/team/_/id/1152/la-rochelle',
    'bordeaux-begles': 'https://www.espn.com/rugby/team/_/id/1148/bordeaux-begles',
    'racing 92': 'https://www.espn.com/rugby/team/_/id/1156/racing-92',
    'toulon': 'https://www.espn.com/rugby/team/_/id/1158/toulon',
    'clermont': 'https://www.espn.com/rugby/team/_/id/1149/clermont-auvergne',
    'stade francais': 'https://www.espn.com/rugby/team/_/id/1157/stade-francais',
    'lyon': 'https://www.espn.com/rugby/team/_/id/1153/lyon',
    'montpellier': 'https://www.espn.com/rugby/team/_/id/1154/montpellier',
    'castres': 'https://www.espn.com/rugby/team/_/id/2197/castres',
}

# Headers to mimic browser
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
}


# =============================================================================
# MULTI-SOURCE SCRAPERS
# =============================================================================

def fetch_bbc_rugby_news() -> List[Dict]:
    """Fetch rugby news from BBC Sport."""
    try:
        url = NEWS_SOURCES['bbc']['url']
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        headlines = []
        
        # BBC uses various article containers
        articles = soup.find_all(['article', 'div'], class_=re.compile(r'media|promo|story', re.I))
        for article in articles[:15]:
            # Find headline
            headline_elem = article.find(['h3', 'h2', 'a', 'span'], class_=re.compile(r'title|headline', re.I))
            if not headline_elem:
                headline_elem = article.find('a')
            
            if headline_elem:
                text = headline_elem.get_text(strip=True)
                if text and len(text) > 15:
                    link = headline_elem.get('href') or article.find('a', href=True)
                    href = link if isinstance(link, str) else (link.get('href') if link else '')
                    if href and not href.startswith('http'):
                        href = f"https://www.bbc.com{href}"
                    
                    headlines.append({
                        'headline': text,
                        'url': href,
                        'source': 'BBC Sport',
                        'fetched_at': datetime.now().isoformat()
                    })
        
        # Deduplicate
        seen = set()
        unique = []
        for h in headlines:
            if h['headline'] not in seen:
                seen.add(h['headline'])
                unique.append(h)
        
        return unique[:10]
    except Exception as e:
        print(f"Error fetching BBC news: {e}")
        return []


def fetch_guardian_rugby_news() -> List[Dict]:
    """Fetch rugby news from The Guardian."""
    try:
        url = NEWS_SOURCES['guardian']['url']
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        headlines = []
        
        # Guardian uses data-link-name or specific containers
        # Try finding all links with rugby-union in href
        articles = soup.find_all('a', {'data-link-name': True})
        if not articles:
            articles = soup.find_all('a', href=re.compile(r'rugby-union'))
        
        for article in articles[:30]:
            href = article.get('href', '')
            if 'rugby-union' not in href:
                continue
                
            text = article.get_text(strip=True)
            
            if text and len(text) > 20 and href:
                if not href.startswith('http'):
                    href = f"https://www.theguardian.com{href}"
                
                # Skip navigation links
                if '/rugby-union/all' in href or text.lower() in ['rugby union', 'news', 'more']:
                    continue
                
                headlines.append({
                    'headline': text,
                    'url': href,
                    'source': 'The Guardian',
                    'fetched_at': datetime.now().isoformat()
                })
        
        # Deduplicate
        seen = set()
        unique = []
        for h in headlines:
            if h['headline'] not in seen:
                seen.add(h['headline'])
                unique.append(h)
        
        return unique[:10]
    except Exception as e:
        print(f"Error fetching Guardian news: {e}")
        return []


def fetch_rugbypass_news() -> List[Dict]:
    """Fetch rugby news from RugbyPass."""
    try:
        # Try main news page and alternate URLs
        urls_to_try = [
            'https://www.rugbypass.com/news/',
            'https://www.rugbypass.com/international/',
        ]
        
        headlines = []
        
        for url in urls_to_try:
            try:
                response = requests.get(url, headers=HEADERS, timeout=10)
                response.raise_for_status()
                
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # Try multiple selectors
                articles = soup.find_all('a', href=re.compile(r'/news/'))
                for article in articles[:20]:
                    text = article.get_text(strip=True)
                    href = article.get('href', '')
                    
                    if text and len(text) > 25 and href:
                        if not href.startswith('http'):
                            href = f"https://www.rugbypass.com{href}"
                        
                        headlines.append({
                            'headline': text,
                            'url': href,
                            'source': 'RugbyPass',
                            'fetched_at': datetime.now().isoformat()
                        })
            except:
                continue
        
        # Deduplicate
        seen = set()
        unique = []
        for h in headlines:
            if h['headline'] not in seen:
                seen.add(h['headline'])
                unique.append(h)
        
        return unique[:10]
    except Exception as e:
        print(f"Error fetching RugbyPass news: {e}")
        return []


def fetch_planetrugby_news() -> List[Dict]:
    """Fetch rugby news from Planet Rugby."""
    try:
        url = NEWS_SOURCES['planetrugby']['url']
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        headlines = []
        
        # Find article links
        articles = soup.find_all('a', href=re.compile(r'/news/'))
        for article in articles[:20]:
            text = article.get_text(strip=True)
            href = article.get('href', '')
            
            if text and len(text) > 20:
                if href and not href.startswith('http'):
                    href = f"https://www.planetrugby.com{href}"
                
                headlines.append({
                    'headline': text,
                    'url': href,
                    'source': 'Planet Rugby',
                    'fetched_at': datetime.now().isoformat()
                })
        
        # Deduplicate
        seen = set()
        unique = []
        for h in headlines:
            if h['headline'] not in seen:
                seen.add(h['headline'])
                unique.append(h)
        
        return unique[:10]
    except Exception as e:
        print(f"Error fetching Planet Rugby news: {e}")
        return []


def fetch_skysports_rugby_news() -> List[Dict]:
    """Fetch rugby news from Sky Sports."""
    try:
        url = NEWS_SOURCES['skysports']['url']
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        headlines = []
        
        # Sky Sports news items
        articles = soup.find_all(['article', 'div'], class_=re.compile(r'news-list|sdc-site-tile', re.I))
        for article in articles[:15]:
            headline_elem = article.find(['h3', 'h4', 'a', 'span'], class_=re.compile(r'headline|title', re.I))
            if not headline_elem:
                headline_elem = article.find('a')
            
            if headline_elem:
                text = headline_elem.get_text(strip=True)
                if text and len(text) > 15:
                    link = article.find('a', href=True)
                    href = link.get('href', '') if link else ''
                    if href and not href.startswith('http'):
                        href = f"https://www.skysports.com{href}"
                    
                    headlines.append({
                        'headline': text,
                        'url': href,
                        'source': 'Sky Sports',
                        'fetched_at': datetime.now().isoformat()
                    })
        
        # Deduplicate
        seen = set()
        unique = []
        for h in headlines:
            if h['headline'] not in seen:
                seen.add(h['headline'])
                unique.append(h)
        
        return unique[:10]
    except Exception as e:
        print(f"Error fetching Sky Sports news: {e}")
        return []


def fetch_worldrugby_news() -> List[Dict]:
    """Fetch rugby news from World Rugby official site."""
    try:
        # World Rugby has dynamic content, try multiple approaches
        urls_to_try = [
            'https://www.world.rugby/news',
            'https://www.world.rugby/tournaments/mens-rugby-world-cup/news',
        ]
        
        headlines = []
        
        for url in urls_to_try:
            try:
                response = requests.get(url, headers=HEADERS, timeout=10)
                response.raise_for_status()
                
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # Try finding links with /news/ in href
                articles = soup.find_all('a', href=re.compile(r'/news/'))
                for article in articles[:20]:
                    text = article.get_text(strip=True)
                    href = article.get('href', '')
                    
                    if text and len(text) > 20:
                        if not href.startswith('http'):
                            href = f"https://www.world.rugby{href}"
                        
                        headlines.append({
                            'headline': text,
                            'url': href,
                            'source': 'World Rugby',
                            'fetched_at': datetime.now().isoformat()
                        })
            except:
                continue
        
        # Deduplicate
        seen = set()
        unique = []
        for h in headlines:
            if h['headline'] not in seen:
                seen.add(h['headline'])
                unique.append(h)
        
        return unique[:10]
    except Exception as e:
        print(f"Error fetching World Rugby news: {e}")
        return []


def fetch_all_sources_headlines() -> List[Dict]:
    """
    Fetch headlines from all enabled news sources in parallel.
    Returns combined list of headlines from all sources.
    """
    all_headlines = []
    
    # Map source keys to their fetch functions
    source_fetchers = {
        'espn': fetch_espn_headlines,
        'bbc': fetch_bbc_rugby_news,
        'guardian': fetch_guardian_rugby_news,
        'rugbypass': fetch_rugbypass_news,
        'planetrugby': fetch_planetrugby_news,
        'skysports': fetch_skysports_rugby_news,
        'worldrugby': fetch_worldrugby_news,
    }
    
    # Fetch from all enabled sources in parallel
    with ThreadPoolExecutor(max_workers=7) as executor:
        futures = {}
        for source_key, fetcher in source_fetchers.items():
            if NEWS_SOURCES.get(source_key, {}).get('enabled', False):
                futures[executor.submit(fetcher)] = source_key
        
        for future in as_completed(futures):
            source_key = futures[future]
            try:
                headlines = future.result()
                print(f"  {NEWS_SOURCES[source_key]['name']}: {len(headlines)} headlines")
                all_headlines.extend(headlines)
            except Exception as e:
                print(f"  {source_key}: Error - {e}")
    
    # Sort by fetched_at (most recent first) and deduplicate
    all_headlines.sort(key=lambda x: x.get('fetched_at', ''), reverse=True)
    
    seen = set()
    unique = []
    for h in all_headlines:
        # Normalize headline for deduplication
        norm = h['headline'].lower()[:50]
        if norm not in seen:
            seen.add(norm)
            unique.append(h)
    
    return unique


def fetch_espn_team_news(team_name: str, team_url: str) -> Dict:
    """
    Fetch latest news for a team from ESPN.

    Returns dict with news items, injuries, and last updated timestamp.
    """
    try:
        response = requests.get(team_url, headers=HEADERS, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, 'html.parser')

        news_items = []

        # Find news headlines
        headlines = soup.find_all(['h1', 'h2', 'h3'], class_=re.compile(r'headline|title', re.I))
        for h in headlines[:10]:
            text = h.get_text(strip=True)
            if text and len(text) > 20:
                link = h.find_parent('a')
                news_items.append({
                    'headline': text,
                    'url': link.get('href') if link else None,
                    'source': 'ESPN'
                })

        # Look for injury information
        injuries = []
        injury_section = soup.find(text=re.compile(r'injur|out|doubt|unavailable', re.I))
        if injury_section:
            injuries.append(str(injury_section)[:200])

        return {
            'team': team_name,
            'news': news_items[:5],
            'injuries': injuries,
            'last_updated': datetime.now().isoformat(),
            'source_url': team_url
        }

    except Exception as e:
        return {
            'team': team_name,
            'error': str(e),
            'last_updated': datetime.now().isoformat()
        }


def fetch_espn_headlines() -> List[Dict]:
    """Fetch general rugby headlines from ESPN."""
    try:
        response = requests.get(ESPN_RUGBY_BASE, headers=HEADERS, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, 'html.parser')

        headlines = []

        # Find article links
        articles = soup.find_all('a', href=re.compile(r'/rugby/story'))
        for article in articles[:20]:
            text = article.get_text(strip=True)
            href = article.get('href', '')

            if text and len(text) > 20 and href:
                # Make URL absolute
                if href.startswith('/'):
                    href = f"https://www.espn.com{href}"

                headlines.append({
                    'headline': text,
                    'url': href,
                    'source': 'ESPN',
                    'fetched_at': datetime.now().isoformat()
                })

        # Deduplicate
        seen = set()
        unique = []
        for h in headlines:
            if h['headline'] not in seen:
                seen.add(h['headline'])
                unique.append(h)

        return unique[:10]

    except Exception as e:
        print(f"Error fetching ESPN headlines: {e}")
        return []


def extract_team_mentions(headlines: List[Dict], teams: List[str]) -> Dict[str, List[Dict]]:
    """
    Extract headlines relevant to specific teams.
    """
    team_news = {team: [] for team in teams}

    for headline in headlines:
        text = headline['headline'].lower()
        for team in teams:
            if team.lower() in text:
                team_news[team].append(headline)

    return team_news


def fetch_all_team_news() -> Dict:
    """
    Fetch news for all tracked teams.
    """
    all_news = {
        'last_updated': datetime.now().isoformat(),
        'teams': {},
        'general_headlines': []
    }

    # Fetch general headlines
    print("Fetching ESPN headlines...")
    all_news['general_headlines'] = fetch_espn_headlines()

    # Fetch team-specific news
    for team_name, team_url in ESPN_TEAMS.items():
        print(f"Fetching news for {team_name}...")
        all_news['teams'][team_name] = fetch_espn_team_news(team_name, team_url)

    return all_news


def save_news_data(news_data: Dict, filename: str = 'latest_news.json'):
    """Save news data to JSON file."""
    filepath = NEWS_DIR / filename
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(news_data, f, indent=2, ensure_ascii=False)
    print(f"Saved news to {filepath}")


def load_news_data(filename: str = 'latest_news.json') -> Optional[Dict]:
    """Load news data from JSON file."""
    filepath = NEWS_DIR / filename
    if filepath.exists():
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None


def get_team_context(team_name: str) -> Dict:
    """
    Get contextual information for a team from cached news.

    Returns relevant news, injury updates, and recent headlines.
    """
    news_data = load_news_data()

    if news_data is None:
        return {'error': 'No news data available. Run update_all() first.'}

    # Try multiple key formats for matching
    team_lower = team_name.lower()
    team_no_space = team_lower.replace(' ', '')
    
    # Common name variations
    name_variations = [
        team_lower,
        team_no_space,
        team_lower.replace('-', ' '),
        team_lower.replace(' rugby', ''),
        team_lower.replace(' bears', ''),
        team_lower.replace(' tigers', ''),
        team_lower.replace(' sharks', ''),
        team_lower.replace(' saints', ''),
        team_lower.replace(' falcons', ''),
        team_lower.replace(' chiefs', ''),
        team_lower.replace(' warriors', ''),
    ]

    context = {
        'team': team_name,
        'news': [],
        'injuries': [],
        'general_mentions': [],
        'data_freshness': news_data.get('last_updated', 'Unknown')
    }

    # Get team-specific news - try different key formats
    teams_data = news_data.get('teams', {})
    for variation in name_variations:
        if variation in teams_data:
            team_data = teams_data[variation]
            context['news'] = team_data.get('news', [])
            context['injuries'] = team_data.get('injuries', [])
            break
    
    # Also check if any key contains the team name
    if not context['news']:
        for key, team_data in teams_data.items():
            if team_lower in key or key in team_lower:
                context['news'] = team_data.get('news', [])
                context['injuries'] = team_data.get('injuries', [])
                break

    # Find mentions in general headlines
    for headline in news_data.get('general_headlines', []):
        headline_text = headline.get('headline', '').lower()
        if team_lower in headline_text or any(v in headline_text for v in name_variations[:3]):
            context['general_mentions'].append(headline)

    return context


def update_all():
    """
    Run full data pipeline update.

    This is the main entry point for scheduled runs.
    Fetches news from ALL enabled sources (ESPN, BBC, Guardian, RugbyPass, etc.)
    """
    print(f"Starting data pipeline update at {datetime.now()}")
    print("=" * 50)
    
    # Show enabled sources
    enabled_sources = [v['name'] for k, v in NEWS_SOURCES.items() if v.get('enabled', False)]
    print(f"\nEnabled sources: {', '.join(enabled_sources)}")

    # 1. Fetch headlines from all sources
    print("\n1. Fetching headlines from all sources...")
    all_headlines = fetch_all_sources_headlines()
    print(f"   Total: {len(all_headlines)} unique headlines")
    
    # 2. Fetch team-specific news from ESPN (still primary source for team pages)
    print("\n2. Fetching team-specific news from ESPN...")
    team_news_data = fetch_all_team_news()
    
    # 3. Combine all news data
    news_data = {
        'fetched_at': datetime.now().isoformat(),
        'general_headlines': all_headlines,  # Now from ALL sources
        'teams': team_news_data.get('teams', {}),
        'sources': {
            source_key: {
                'name': source_info['name'],
                'url': source_info['url'],
                'enabled': source_info['enabled'],
            }
            for source_key, source_info in NEWS_SOURCES.items()
        }
    }
    
    # Add source breakdown to news data
    source_counts = {}
    for h in all_headlines:
        source = h.get('source', 'Unknown')
        source_counts[source] = source_counts.get(source, 0) + 1
    news_data['source_breakdown'] = source_counts
    
    save_news_data(news_data)

    print(f"\nFetched {len(news_data['general_headlines'])} headlines total")
    print("Headlines by source:")
    for source, count in sorted(source_counts.items()):
        print(f"  - {source}: {count}")
    print(f"Fetched team news for {len(news_data['teams'])} teams")

    # 4. Create summary
    summary = {
        'last_run': datetime.now().isoformat(),
        'headlines_count': len(news_data['general_headlines']),
        'teams_updated': list(news_data['teams'].keys()),
        'sources_used': enabled_sources,
        'source_breakdown': source_counts,
        'status': 'success'
    }

    with open(NEWS_DIR / 'pipeline_status.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 50)
    print("Pipeline update complete!")

    return summary


def get_news_freshness() -> Dict:
    """Check how fresh the news data is."""
    filepath = NEWS_DIR / 'latest_news.json'

    if not filepath.exists():
        return {'status': 'no_data', 'message': 'No news data found. Run pipeline first.'}

    data = load_news_data()
    
    # Support both 'fetched_at' (new) and 'last_updated' (old) keys
    timestamp_str = data.get('fetched_at') or data.get('last_updated')
    if not timestamp_str:
        return {'status': 'no_data', 'message': 'News data missing timestamp.'}
    
    last_updated = datetime.fromisoformat(timestamp_str)
    age = datetime.now() - last_updated

    if age < timedelta(hours=1):
        freshness = 'fresh'
    elif age < timedelta(hours=24):
        freshness = 'recent'
    else:
        freshness = 'stale'

    return {
        'status': freshness,
        'last_updated': timestamp_str,
        'age_hours': age.total_seconds() / 3600,
        'message': f"Data is {age.total_seconds() / 3600:.1f} hours old"
    }


if __name__ == '__main__':
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == 'update':
        # Run full update
        update_all()
    else:
        # Show status
        print("Rugby Data Pipeline")
        print("=" * 50)

        freshness = get_news_freshness()
        print(f"Data status: {freshness['status']}")
        print(f"Message: {freshness['message']}")

        print("\nUsage:")
        print("  python data_pipeline.py update  - Run full update")
        print("  python data_pipeline.py         - Show status")
