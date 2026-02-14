"""
LLM-Powered Match Preview Generator.

Uses Claude or a local Ollama model to generate natural language match previews
from statistical data. Enhanced with news context, sentiment, and injury information.
"""

import os
import json
import sqlite3
import requests
from datetime import datetime, timedelta
from typing import Dict, Optional, List
from pathlib import Path

# Try to import anthropic, handle if not installed
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

# Ollama config
OLLAMA_BASE_URL = os.environ.get('OLLAMA_URL', 'http://localhost:11434')
OLLAMA_MODEL = os.environ.get('OLLAMA_MODEL', 'phi3:mini')

# Paths
ROOT_DIR = Path(__file__).parent.parent
NEWS_DB_PATH = ROOT_DIR / 'data' / 'news' / 'rugby_news.db'


PREVIEW_SYSTEM_PROMPT = """You are an expert rugby analyst providing match previews.
You have deep knowledge of rugby tactics, team dynamics, and statistical analysis.

Your previews should be:
- Engaging and readable for rugby fans
- Data-driven but not overwhelmed with numbers
- Balanced, covering both teams fairly
- Include specific tactical insights
- Reference recent news and injury concerns where relevant
- Mention key factors that could decide the match

Structure your preview with:
1. A compelling headline
2. Match overview (2-3 sentences, reference any big news stories)
3. Team A analysis (form, strengths, xTries performance, any injury concerns)
4. Team B analysis (form, strengths, xTries performance, any injury concerns)
5. Key battles to watch
6. Prediction with confidence level
"""


REVIEW_SYSTEM_PROMPT = """You are an expert rugby analyst reviewing a match that has already been played.
You have deep knowledge of rugby tactics, team dynamics, and statistical analysis.

You are given:
- The actual tries scored by each team
- The model's predicted tries (xTries) for each team
- Elo ratings and pre-match win probabilities
- Team profiles with historical averages

Your review should be:
- Focused on what actually happened vs what the model expected
- Highlight where teams over/underperformed their xTries
- Explain likely reasons for any surprises (form, tactics, matchup)
- Reference the Elo prediction — did the favourite win?
- Concise and insightful, not just restating numbers

Structure your review with:
1. A headline summarising the result
2. Result summary (2-3 sentences — who won, was it expected?)
3. Performance vs model (did each team beat or miss their xTries? by how much?)
4. Key takeaways (what does this mean for each team going forward?)
"""


# =============================================================================
# NEWS CONTEXT FUNCTIONS
# =============================================================================

def get_team_news_context(team: str, days: int = 14) -> Dict:
    """
    Get recent news context for a team including headlines, sentiment, and injuries.
    
    Args:
        team: Team name
        days: Number of days to look back
    
    Returns:
        Dictionary with news context
    """
    if not NEWS_DB_PATH.exists():
        return {'available': False}
    
    conn = sqlite3.connect(NEWS_DB_PATH)
    
    start_date = (datetime.now() - timedelta(days=days)).isoformat()
    
    context = {
        'available': True,
        'headlines': [],
        'sentiment_avg': None,
        'injury_concerns': [],
        'positive_news': [],
        'article_count': 0
    }
    
    try:
        # Get recent headlines for the team
        headlines_query = """
            SELECT a.headline, a.sentiment_rugby, a.has_injury_mention, 
                   a.injury_is_negative, a.key_players_mentioned, a.published_at
            FROM articles a
            JOIN article_teams t ON a.id = t.article_id
            WHERE t.team = ?
            AND a.published_at >= ?
            ORDER BY a.published_at DESC
            LIMIT 10
        """
        
        import pandas as pd
        df = pd.read_sql_query(headlines_query, conn, params=(team.lower(), start_date))
        
        context['article_count'] = len(df)
        
        if len(df) > 0:
            # Get top headlines
            context['headlines'] = df['headline'].tolist()[:5]
            
            # Average sentiment
            if 'sentiment_rugby' in df.columns and df['sentiment_rugby'].notna().any():
                context['sentiment_avg'] = df['sentiment_rugby'].mean()
            
            # Injury concerns
            injury_df = df[df['injury_is_negative'] == 1]
            for _, row in injury_df.iterrows():
                if row['key_players_mentioned']:
                    context['injury_concerns'].append({
                        'players': row['key_players_mentioned'],
                        'headline': row['headline'][:80]
                    })
            
            # Positive fitness news
            positive_df = df[df['sentiment_rugby'] > 0.2] if 'sentiment_rugby' in df.columns else pd.DataFrame()
            if len(positive_df) > 0:
                context['positive_news'] = positive_df['headline'].tolist()[:3]
    
    except Exception as e:
        context['error'] = str(e)
    
    conn.close()
    return context


def format_news_context(team_a: str, team_b: str) -> str:
    """
    Format news context for both teams into a prompt section.
    """
    context_a = get_team_news_context(team_a)
    context_b = get_team_news_context(team_b)
    
    if not context_a.get('available') and not context_b.get('available'):
        return ""
    
    news_section = "\n## Recent News Context\n\n"
    
    # Team A news
    news_section += f"### {team_a} News\n"
    if context_a.get('article_count', 0) > 0:
        news_section += f"- Articles in last 2 weeks: {context_a['article_count']}\n"
        
        if context_a.get('sentiment_avg') is not None:
            sentiment = context_a['sentiment_avg']
            if sentiment > 0.1:
                news_section += f"- Media sentiment: Positive ({sentiment:.2f})\n"
            elif sentiment < -0.1:
                news_section += f"- Media sentiment: Negative ({sentiment:.2f})\n"
            else:
                news_section += f"- Media sentiment: Neutral ({sentiment:.2f})\n"
        
        if context_a.get('injury_concerns'):
            news_section += "- **Injury concerns:**\n"
            for injury in context_a['injury_concerns'][:3]:
                news_section += f"  - {injury['players']}: {injury['headline']}\n"
        
        if context_a.get('headlines'):
            news_section += "- Recent headlines:\n"
            for headline in context_a['headlines'][:3]:
                news_section += f"  - {headline[:70]}...\n"
    else:
        news_section += "- No recent news coverage found\n"
    
    # Team B news
    news_section += f"\n### {team_b} News\n"
    if context_b.get('article_count', 0) > 0:
        news_section += f"- Articles in last 2 weeks: {context_b['article_count']}\n"
        
        if context_b.get('sentiment_avg') is not None:
            sentiment = context_b['sentiment_avg']
            if sentiment > 0.1:
                news_section += f"- Media sentiment: Positive ({sentiment:.2f})\n"
            elif sentiment < -0.1:
                news_section += f"- Media sentiment: Negative ({sentiment:.2f})\n"
            else:
                news_section += f"- Media sentiment: Neutral ({sentiment:.2f})\n"
        
        if context_b.get('injury_concerns'):
            news_section += "- **Injury concerns:**\n"
            for injury in context_b['injury_concerns'][:3]:
                news_section += f"  - {injury['players']}: {injury['headline']}\n"
        
        if context_b.get('headlines'):
            news_section += "- Recent headlines:\n"
            for headline in context_b['headlines'][:3]:
                news_section += f"  - {headline[:70]}...\n"
    else:
        news_section += "- No recent news coverage found\n"
    
    return news_section


def format_preview_data(preview_data: Dict, include_news: bool = True) -> str:
    """Format preview data into a prompt for the LLM."""
    match = preview_data['match']
    elo = preview_data['elo']
    profiles = preview_data['profiles']
    form = preview_data['form']
    h2h = preview_data['head_to_head']

    team_a = match['team_a']
    team_b = match['team_b']

    prompt = f"""Generate a match preview for:

**{team_a} vs {team_b}**
{"(Home: " + match['home_team'] + ")" if match.get('home_team') else ""}

## Elo Ratings & Prediction
- {team_a} Elo: {elo['elo_a']:.0f}
- {team_b} Elo: {elo['elo_b']:.0f}
- Win probability: {team_a} {elo['prob_a']*100:.1f}% vs {team_b} {elo['prob_b']*100:.1f}%
- Predicted favorite: {elo['favorite']} ({elo['favorite_prob']*100:.1f}%)

## Team Profiles

### {team_a}
"""
    if team_a in profiles:
        p = profiles[team_a]
        xt_a = f"{p['avg_xTries']:.2f}" if p.get('avg_xTries') else 'N/A'
        cb_a = f"{p['avg_clean_breaks']:.1f}" if p.get('avg_clean_breaks') else 'N/A'
        lo_a = f"{p['avg_lineout_success_rate']*100:.1f}%" if p.get('avg_lineout_success_rate') else 'N/A'
        prompt += f"""- Matches played: {p.get('matches', 'N/A')}
- Average tries: {p.get('avg_tries', 0):.2f}
- Expected tries (xTries): {xt_a}
- Over/Under performance: {p.get('over_under', 'N/A')} (diff: {p.get('avg_tries_diff', 0):.2f})
- Clean breaks per game: {cb_a}
- Lineout success: {lo_a}
- Recent form: {p.get('recent_form', 'N/A')}
"""

    prompt += f"\n### {team_b}\n"
    if team_b in profiles:
        p = profiles[team_b]
        xt_b = f"{p['avg_xTries']:.2f}" if p.get('avg_xTries') else 'N/A'
        cb_b = f"{p['avg_clean_breaks']:.1f}" if p.get('avg_clean_breaks') else 'N/A'
        lo_b = f"{p['avg_lineout_success_rate']*100:.1f}%" if p.get('avg_lineout_success_rate') else 'N/A'
        prompt += f"""- Matches played: {p.get('matches', 'N/A')}
- Average tries: {p.get('avg_tries', 0):.2f}
- Expected tries (xTries): {xt_b}
- Over/Under performance: {p.get('over_under', 'N/A')} (diff: {p.get('avg_tries_diff', 0):.2f})
- Clean breaks per game: {cb_b}
- Lineout success: {lo_b}
- Recent form: {p.get('recent_form', 'N/A')}
"""

    prompt += f"\n## Recent Form\n"
    prompt += f"- {team_a}: {form.get(team_a, {}).get('form', 'Unknown')} (Elo trend: {form.get(team_a, {}).get('elo_trend', 0):+.0f})\n"
    prompt += f"- {team_b}: {form.get(team_b, {}).get('form', 'Unknown')} (Elo trend: {form.get(team_b, {}).get('elo_trend', 0):+.0f})\n"

    if h2h.get('matches', 0) > 0:
        prompt += f"\n## Head-to-Head\n"
        prompt += f"- Record: {h2h.get('summary', 'N/A')}\n"
        prompt += f"- Average tries: {team_a} {h2h.get('avg_tries_a', 0):.1f} vs {team_b} {h2h.get('avg_tries_b', 0):.1f}\n"

    # Add news context if available
    if include_news:
        news_context = format_news_context(team_a, team_b)
        if news_context:
            prompt += news_context

    return prompt


def is_ollama_available(base_url: str = None) -> bool:
    """Check if Ollama is running locally."""
    url = base_url or OLLAMA_BASE_URL
    try:
        resp = requests.get(f"{url}/api/tags", timeout=2)
        return resp.status_code == 200
    except Exception:
        return False


def get_ollama_models(base_url: str = None) -> List[str]:
    """Get list of models available in Ollama."""
    url = base_url or OLLAMA_BASE_URL
    try:
        resp = requests.get(f"{url}/api/tags", timeout=2)
        if resp.status_code == 200:
            data = resp.json()
            return [m['name'] for m in data.get('models', [])]
    except Exception:
        pass
    return []


def generate_preview_with_ollama(
    preview_data: Dict,
    model: str = None,
    base_url: str = None
) -> str:
    """
    Generate a match preview using a local Ollama model.

    Args:
        preview_data: Dictionary from generate_match_preview_data()
        model: Ollama model name (defaults to OLLAMA_MODEL env var or 'llama3.1')
        base_url: Ollama API URL (defaults to http://localhost:11434)

    Returns:
        Generated preview text
    """
    url = base_url or OLLAMA_BASE_URL
    model = model or OLLAMA_MODEL
    prompt = format_preview_data(preview_data)

    try:
        resp = requests.post(
            f"{url}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": PREVIEW_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                "stream": False
            },
            timeout=120
        )
        resp.raise_for_status()
        return resp.json()['message']['content']

    except Exception as e:
        print(f"Ollama generation failed: {e}")
        return generate_preview_fallback(preview_data)


def generate_preview_with_llm(
    preview_data: Dict,
    api_key: Optional[str] = None,
    backend: str = "auto",
    ollama_model: str = None
) -> str:
    """
    Generate a natural language match preview using an LLM.

    Args:
        preview_data: Dictionary from generate_match_preview_data()
        api_key: Anthropic API key (uses ANTHROPIC_API_KEY env var if not provided)
        backend: "ollama", "anthropic", or "auto" (try ollama first, then anthropic)
        ollama_model: Ollama model name override

    Returns:
        Generated preview text
    """
    # Ollama backend
    if backend == "ollama" or (backend == "auto" and is_ollama_available()):
        if backend == "auto" or is_ollama_available():
            return generate_preview_with_ollama(preview_data, model=ollama_model)

    # Anthropic backend
    if backend in ("anthropic", "auto"):
        if not ANTHROPIC_AVAILABLE:
            if backend == "anthropic":
                print("anthropic package not installed")
            return generate_preview_fallback(preview_data)

        api_key = api_key or os.environ.get('ANTHROPIC_API_KEY')

        if not api_key:
            if backend == "anthropic":
                print("No API key found, using template-based preview")
            return generate_preview_fallback(preview_data)

        client = anthropic.Anthropic(api_key=api_key)
        prompt = format_preview_data(preview_data)

        try:
            message = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=1024,
                system=PREVIEW_SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            return message.content[0].text

        except Exception as e:
            print(f"Anthropic generation failed: {e}")
            return generate_preview_fallback(preview_data)

    return generate_preview_fallback(preview_data)


def format_review_data(review_data: Dict) -> str:
    """Format match review data into a prompt for the LLM."""
    match = review_data['match']
    actual = review_data['actual']
    predicted = review_data.get('predicted', {})
    elo = review_data['elo']
    profiles = review_data.get('profiles', {})
    form = review_data.get('form', {})

    team_a = match['team_a']
    team_b = match['team_b']

    prompt = f"""Review this completed match:

**{team_a} vs {team_b}**
{"(Home: " + match['home_team'] + ")" if match.get('home_team') else ""}

## Actual Result
- {team_a}: {actual.get('tries_a', 'N/A')} tries
- {team_b}: {actual.get('tries_b', 'N/A')} tries
"""

    if predicted.get('tries_a') is not None and predicted.get('tries_b') is not None:
        diff_a = actual['tries_a'] - predicted['tries_a'] if actual.get('tries_a') is not None else None
        diff_b = actual['tries_b'] - predicted['tries_b'] if actual.get('tries_b') is not None else None
        prompt += f"""
## Model Predictions (xTries)
- {team_a}: predicted {predicted['tries_a']:.2f} tries{f" (actual was {diff_a:+.2f} vs predicted)" if diff_a is not None else ""}
- {team_b}: predicted {predicted['tries_b']:.2f} tries{f" (actual was {diff_b:+.2f} vs predicted)" if diff_b is not None else ""}
"""

    prompt += f"""
## Pre-Match Elo Ratings
- {team_a} Elo: {elo['elo_a']:.0f}
- {team_b} Elo: {elo['elo_b']:.0f}
- Pre-match win probability: {team_a} {elo['prob_a']*100:.1f}% vs {team_b} {elo['prob_b']*100:.1f}%
- Pre-match favourite: {elo['favorite']} ({elo['favorite_prob']*100:.1f}%)
"""

    for team_name in [team_a, team_b]:
        if team_name in profiles:
            p = profiles[team_name]
            prompt += f"""
### {team_name} Profile
- Average tries: {p.get('avg_tries', 0):.2f}
- Over/Under trend: {p.get('over_under', 'N/A')} (diff: {p.get('avg_tries_diff', 0):.2f})
- Recent form: {p.get('recent_form', 'N/A')}
"""

    if form:
        prompt += "\n## Form Going In\n"
        prompt += f"- {team_a}: {form.get(team_a, {}).get('form', 'Unknown')} (Elo trend: {form.get(team_a, {}).get('elo_trend', 0):+.0f})\n"
        prompt += f"- {team_b}: {form.get(team_b, {}).get('form', 'Unknown')} (Elo trend: {form.get(team_b, {}).get('elo_trend', 0):+.0f})\n"

    return prompt


def generate_review_with_llm(
    review_data: Dict,
    api_key: Optional[str] = None,
    backend: str = "auto",
    ollama_model: str = None
) -> str:
    """
    Generate a match review using an LLM (Ollama or Anthropic).

    Args:
        review_data: Dictionary with actual results, predictions, elo, profiles
        api_key: Anthropic API key (optional)
        backend: "ollama", "anthropic", or "auto"
        ollama_model: Ollama model name override

    Returns:
        Generated review text
    """
    prompt = format_review_data(review_data)

    # Ollama backend
    if backend == "ollama" or (backend == "auto" and is_ollama_available()):
        if is_ollama_available():
            url = OLLAMA_BASE_URL
            model = ollama_model or OLLAMA_MODEL
            try:
                resp = requests.post(
                    f"{url}/api/chat",
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
                            {"role": "user", "content": prompt}
                        ],
                        "stream": False
                    },
                    timeout=120
                )
                resp.raise_for_status()
                return resp.json()['message']['content']
            except Exception as e:
                print(f"Ollama review generation failed: {e}")
                if backend == "ollama":
                    return f"*Ollama generation failed: {e}*"

    # Anthropic backend
    if backend in ("anthropic", "auto"):
        if ANTHROPIC_AVAILABLE:
            api_key = api_key or os.environ.get('ANTHROPIC_API_KEY')
            if api_key:
                try:
                    client = anthropic.Anthropic(api_key=api_key)
                    message = client.messages.create(
                        model="claude-sonnet-4-20250514",
                        max_tokens=1024,
                        system=REVIEW_SYSTEM_PROMPT,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    return message.content[0].text
                except Exception as e:
                    print(f"Anthropic review generation failed: {e}")

    return "*No LLM backend available for review generation.*"


def generate_preview_fallback(preview_data: Dict) -> str:
    """
    Generate a template-based preview when LLM is not available.
    Enhanced with news context.
    """
    match = preview_data['match']
    elo = preview_data['elo']
    profiles = preview_data['profiles']
    form = preview_data['form']

    team_a = match['team_a']
    team_b = match['team_b']

    preview = f"""
# {team_a} vs {team_b} - Match Preview

## Overview

{'Home advantage for ' + match['home_team'] + '.' if match.get('home_team') else 'Neutral venue.'}
Based on Elo ratings, **{elo['favorite']}** are favorites with a {elo['favorite_prob']*100:.0f}% win probability.

## {team_a}

"""
    if team_a in profiles:
        p = profiles[team_a]
        if p.get('over_under') == 'Over':
            preview += f"{team_a} have been **overperforming** their expected tries, scoring {p.get('avg_tries_diff', 0):.2f} more tries per game than their stats suggest. "
        elif p.get('over_under') == 'Under':
            preview += f"{team_a} have been **underperforming**, scoring {abs(p.get('avg_tries_diff', 0)):.2f} fewer tries than expected. "

        preview += f"They average {p.get('avg_tries', 0):.1f} tries per game"
        if p.get('avg_clean_breaks'):
            preview += f" with {p.get('avg_clean_breaks'):.1f} clean breaks"
        preview += f". Recent form: {p.get('recent_form', 'N/A')}.\n"
    
    # Add news context for team A
    context_a = get_team_news_context(team_a)
    if context_a.get('injury_concerns'):
        preview += f"\n**Injury concerns:** "
        for injury in context_a['injury_concerns'][:2]:
            preview += f"{injury['players']} - "
        preview = preview.rstrip(' - ') + "\n"
    preview += "\n"

    preview += f"## {team_b}\n\n"
    if team_b in profiles:
        p = profiles[team_b]
        if p.get('over_under') == 'Over':
            preview += f"{team_b} have been **overperforming** their expected tries, scoring {p.get('avg_tries_diff', 0):.2f} more tries per game than their stats suggest. "
        elif p.get('over_under') == 'Under':
            preview += f"{team_b} have been **underperforming**, scoring {abs(p.get('avg_tries_diff', 0)):.2f} fewer tries than expected. "

        preview += f"They average {p.get('avg_tries', 0):.1f} tries per game"
        if p.get('avg_clean_breaks'):
            preview += f" with {p.get('avg_clean_breaks'):.1f} clean breaks"
        preview += f". Recent form: {p.get('recent_form', 'N/A')}.\n"
    
    # Add news context for team B
    context_b = get_team_news_context(team_b)
    if context_b.get('injury_concerns'):
        preview += f"\n**Injury concerns:** "
        for injury in context_b['injury_concerns'][:2]:
            preview += f"{injury['players']} - "
        preview = preview.rstrip(' - ') + "\n"
    preview += "\n"

    # Recent news section
    if context_a.get('headlines') or context_b.get('headlines'):
        preview += "## Recent News\n\n"
        if context_a.get('headlines'):
            preview += f"**{team_a}:** {context_a['headlines'][0][:80]}...\n\n"
        if context_b.get('headlines'):
            preview += f"**{team_b}:** {context_b['headlines'][0][:80]}...\n\n"

    preview += f"""## Prediction

**{elo['favorite']}** to win.

- Elo ratings: {team_a} ({elo['elo_a']:.0f}) vs {team_b} ({elo['elo_b']:.0f})
- Win probability: {team_a} {elo['prob_a']*100:.1f}% | {team_b} {elo['prob_b']*100:.1f}%
- Expected margin: {abs(elo['expected_margin']):.0f} points to {elo['favorite']}

---
*Generated by Rugby xTries Model (with news context from 5-year archive)*
"""

    return preview


def preview_match(
    team_a: str,
    team_b: str,
    home_team: Optional[str] = None,
    use_llm: bool = True
) -> str:
    """
    High-level function to generate a match preview.

    Args:
        team_a: First team name
        team_b: Second team name
        home_team: Which team has home advantage (optional)
        use_llm: Whether to use LLM for generation

    Returns:
        Generated preview text
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    from analysis import load_data_and_model, calculate_expected_tries, generate_match_preview_data

    # Load data
    df = load_data_and_model()
    df = calculate_expected_tries(df)

    # Generate preview data
    preview_data = generate_match_preview_data(df, team_a, team_b, home_team)

    # Generate preview text
    if use_llm:
        return generate_preview_with_llm(preview_data)
    else:
        return generate_preview_fallback(preview_data)


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    print('Generating match preview...\n')

    # Example: Ireland vs France
    preview = preview_match('Ireland', 'France', home_team='Ireland', use_llm=False)
    print(preview)
