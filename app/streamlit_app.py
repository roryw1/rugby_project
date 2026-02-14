"""
Rugby xTries — Betting Dashboard

Interactive Streamlit app for rugby match predictions and betting analytics.
Run from repo root: streamlit run app/streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime
import sys

# Add src to path for imports
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR / 'src'))

from elo import (
    build_elo_ratings_by_type, predict_match,
    get_rankings, get_team_form, get_competition_type, get_teams_by_type,
    INITIAL_ELO, K_FACTOR, HOME_ADVANTAGE, MARGIN_MULTIPLIER,
)
from analysis import (
    calculate_expected_tries,
    get_team_profile, get_head_to_head,
)
from future_predictions import (
    predict_future_match, get_team_historical_stats,
    get_all_teams, TEAM_NAME_MAP as FUTURE_TEAM_MAP,
)
from world_rugby_rankings import get_team_ranking
from data_pipeline import get_team_context, get_news_freshness
from betting import (
    poisson_outcomes, poisson_exact_score_probs, poisson_try_distribution,
    odds_table, find_value, prob_to_decimal,
    calibration_analysis, backtest_elo_predictions,
    get_upcoming_fixtures,
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Rugby xTries — Betting Dashboard",
    page_icon="🏉",
    layout="wide",
)

st.markdown("""
<style>
    .big-font { font-size: 24px !important; font-weight: bold; }
    .metric-card { background-color: #f0f2f6; padding: 20px; border-radius: 10px; margin: 10px 0; }
    .stMetric { background-color: #f8f9fa; padding: 10px; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# Team name standardization mapping
TEAM_NAME_MAP = {
    'Bath': 'Bath Rugby', 'Bristol': 'Bristol Bears', 'Bristol Rugby': 'Bristol Bears',
    'Gloucester': 'Gloucester Rugby', 'Leicester': 'Leicester Tigers',
    'Newcastle': 'Newcastle Falcons', 'Northampton': 'Northampton Saints',
    'Sale': 'Sale Sharks',
    'Bordeaux': 'Bordeaux-Bègles', 'Bordeaux Begles': 'Bordeaux-Bègles',
    'Castres Olympique': 'Castres', 'Clermont Auvergne': 'Clermont',
    'Montpellier Herault': 'Montpellier', 'Stade Francais': 'Stade Français',
    'Stade Francais Paris': 'Stade Français', 'Stade Toulousain': 'Toulouse',
    'Benetton Treviso': 'Benetton', 'Gwent Dragons': 'Dragons',
    'Glasgow': 'Glasgow Warriors',
}


# ── Data loading ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    """Load and cache the data with standardized team names."""
    data_path = ROOT_DIR / 'data' / 'processed' / 'rugby_features_with_opponent.csv'
    df = pd.read_csv(data_path)
    df['game_date'] = pd.to_datetime(df['game_date'])
    df['team'] = df['team'].replace(TEAM_NAME_MAP)
    df['team_vs'] = df['team_vs'].replace(TEAM_NAME_MAP)
    return df


@st.cache_data
def get_calculated_data(_df):
    """Calculate xTries and separate Elo ratings for national/club teams."""
    df = calculate_expected_tries(_df)
    elo_by_type = build_elo_ratings_by_type(_df)
    return df, elo_by_type


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    st.title("🏉 Rugby xTries — Betting Dashboard")
    st.caption("Elo-powered predictions, Poisson models & value finder")

    try:
        df_raw = load_data()
        df, elo_by_type = get_calculated_data(df_raw)
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.info("Run from the project root directory: `streamlit run app/streamlit_app.py`")
        return

    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["📅 This Weekend", "🔮 Match Analysis", "📊 Team Form", "🔒 Model Trust"]
    )

    if page == "📅 This Weekend":
        this_weekend_page(df_raw, elo_by_type)
    elif page == "🔮 Match Analysis":
        match_analysis_page(df, elo_by_type)
    elif page == "📊 Team Form":
        team_form_page(df, elo_by_type)
    elif page == "🔒 Model Trust":
        model_trust_page(df, elo_by_type)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — This Weekend
# ═════════════════════════════════════════════════════════════════════════════
def this_weekend_page(df, elo_by_type):
    """Landing page: auto-show upcoming fixture predictions."""
    st.header("📅 This Weekend")

    fixtures = get_upcoming_fixtures()
    if not fixtures:
        st.info("No upcoming fixtures scheduled. Update `UPCOMING_FIXTURES` in `src/betting.py`.")
        return

    # Filter to only future fixtures (stale-date protection)
    today = datetime.now().date()
    future_fixtures = [f for f in fixtures if pd.to_datetime(f['date']).date() >= today]

    if not future_fixtures:
        st.warning("All scheduled fixtures are in the past. Update `UPCOMING_FIXTURES` in `src/betting.py`.")
        # Fall back to showing all fixtures anyway
        future_fixtures = fixtures

    # Competition filter
    comp_options = sorted(set(f['competition'] for f in future_fixtures))
    sel_comp = st.selectbox("Filter by competition", ["All"] + comp_options, key="wknd_comp")
    if sel_comp != "All":
        future_fixtures = [f for f in future_fixtures if f['competition'] == sel_comp]

    # Build predictions for every fixture (re-using pre-built Elo)
    fixture_rows = []
    fixture_predictions = []

    for fix in future_fixtures:
        try:
            pred = predict_future_match(
                df, fix['team_a'], fix['team_b'],
                home_team=fix.get('home'), competition=fix['competition'],
                elo_by_type=elo_by_type,
            )
            elo = pred['elo']
            tries = pred['expected_tries']
            score = pred['expected_score']
            xt_a = tries.get(fix['team_a'], 0)
            xt_b = tries.get(fix['team_b'], 0)
            total = xt_a + xt_b
            sc_a = score.get(fix['team_a'], 0)
            sc_b = score.get(fix['team_b'], 0)
            poisson = poisson_outcomes(xt_a, xt_b) if xt_a > 0 and xt_b > 0 else None
            ou_45 = poisson['over_under'].get(4.5, {}).get('over', None) if poisson and 4.5 in poisson.get('over_under', {}) else None

            fixture_rows.append({
                'Date': fix['date'],
                'Home': fix['team_a'],
                'Away': fix['team_b'],
                'Home Win%': f"{elo['prob_a']*100:.0f}%",
                'Away Win%': f"{elo['prob_b']*100:.0f}%",
                'Score': f"{sc_a:.0f}-{sc_b:.0f}",
                'xTries H': f"{xt_a:.1f}",
                'xTries A': f"{xt_b:.1f}",
                'Total Tries': f"{total:.1f}",
                'O/U 4.5': f"{ou_45*100:.0f}% Over" if ou_45 is not None else "—",
                'Tip': fix['team_a'] if elo['prob_a'] > elo['prob_b'] else fix['team_b'],
            })
            fixture_predictions.append((fix, pred, poisson))
        except Exception:
            fixture_rows.append({
                'Date': fix['date'],
                'Home': fix['team_a'],
                'Away': fix['team_b'],
                'Home Win%': "—", 'Away Win%': "—", 'Score': "—",
                'xTries H': "—", 'xTries A': "—",
                'Total Tries': "—", 'O/U 4.5': "—", 'Tip': "—",
            })
            fixture_predictions.append((fix, None, None))

    # Summary table
    if fixture_rows:
        st.dataframe(pd.DataFrame(fixture_rows), use_container_width=True, hide_index=True)

    # Stacked bar chart of win probabilities
    valid = [(r, fp) for r, fp in zip(fixture_rows, fixture_predictions) if r['Home Win%'] != "—"]
    if valid:
        chart_data = []
        for r, _ in valid:
            hw = float(r['Home Win%'].replace('%', ''))
            aw = float(r['Away Win%'].replace('%', ''))
            chart_data.append({'Match': f"{r['Home']} v {r['Away']}", 'Home Win %': hw, 'Away Win %': aw})

        chart_df = pd.DataFrame(chart_data)
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=chart_df['Match'], x=chart_df['Home Win %'],
            orientation='h', name='Home', marker_color='#2ecc71',
            text=[f"{v:.0f}%" for v in chart_df['Home Win %']], textposition='inside',
        ))
        fig.add_trace(go.Bar(
            y=chart_df['Match'], x=chart_df['Away Win %'],
            orientation='h', name='Away', marker_color='#e74c3c',
            text=[f"{v:.0f}%" for v in chart_df['Away Win %']], textposition='inside',
        ))
        fig.update_layout(
            barmode='stack', title="Win Probability by Fixture",
            xaxis_title="Win Probability (%)", yaxis_title="",
            height=max(350, len(chart_data) * 40),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Expandable per-fixture Poisson detail
    st.markdown("---")
    st.subheader("Per-Fixture Detail")

    for fix, pred, poisson in fixture_predictions:
        if pred is None:
            continue
        label = f"{fix['date']} — {fix['team_a']} vs {fix['team_b']} ({fix['competition']})"
        with st.expander(label):
            elo = pred['elo']
            tries = pred['expected_tries']
            exp_score = pred['expected_score']
            xt_a = tries.get(fix['team_a'], 0)
            xt_b = tries.get(fix['team_b'], 0)
            sc_a = exp_score.get(fix['team_a'], 0)
            sc_b = exp_score.get(fix['team_b'], 0)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(f"{fix['team_a']} Win", f"{elo['prob_a']*100:.1f}%")
                st.metric("xTries", f"{xt_a:.1f}")
                st.metric("Expected Pts", f"{sc_a:.0f}")
            with col2:
                st.metric("Draw (Poisson)", f"{poisson['draw']*100:.1f}%" if poisson else "—")
                st.metric("Most Likely Scoreline",
                          f"{poisson['most_likely_score'][0]}-{poisson['most_likely_score'][1]} tries" if poisson else "—")
            with col3:
                st.metric(f"{fix['team_b']} Win", f"{elo['prob_b']*100:.1f}%")
                st.metric("xTries", f"{xt_b:.1f}")
                st.metric("Expected Pts", f"{sc_b:.0f}")

            if poisson:
                ou = poisson['over_under']
                ou_rows = []
                for line, data in sorted(ou.items()):
                    ou_rows.append({
                        'Line': f"{line} tries",
                        'Over %': f"{data['over']*100:.1f}%",
                        'Under %': f"{data['under']*100:.1f}%",
                        'Over Odds': data['over_odds'],
                        'Under Odds': data['under_odds'],
                    })
                st.dataframe(pd.DataFrame(ou_rows), use_container_width=True, hide_index=True)

    st.caption("Fixtures are manually maintained — update `UPCOMING_FIXTURES` in `src/betting.py` as schedules are announced.")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Match Analysis
# ═════════════════════════════════════════════════════════════════════════════
def match_analysis_page(df, elo_by_type):
    """Pick any two teams for a deep prediction + betting analytics."""
    st.header("🔮 Match Analysis")

    # Get all available teams
    all_teams = get_all_teams(df)

    # Competition/Team type selection
    col1, col2 = st.columns(2)

    with col1:
        match_type = st.radio(
            "Match Type",
            ["🏆 Club Match", "🌍 International"],
            horizontal=True,
            help="Club teams (Premiership, Top 14, URC) or National teams (Six Nations)",
        )

    is_international = "International" in match_type

    if is_international:
        available_teams = all_teams['national']
        competitions = ['Six Nations', 'Rugby World Cup', 'Autumn Internationals']
    else:
        available_teams = all_teams['club']
        competitions = ['Premiership', 'Top 14', 'URC', 'Champions Cup']

    with col2:
        competition = st.selectbox("Competition Context", competitions)

    st.markdown("---")

    # Team selection
    col1, col2, col3 = st.columns([2, 1, 2])

    with col1:
        st.subheader("Home Team")
        team_a = st.selectbox("Select Home Team", available_teams, key="fixture_team_a")

        stats_a = get_team_historical_stats(df, team_a, n_matches=10)
        if 'error' not in stats_a:
            st.metric("Avg Tries (Last 10)", f"{stats_a.get('avg_tries', 0):.2f}")
            st.metric("Recent Record", stats_a.get('recent_record', 'N/A'))
        else:
            st.caption(f"No historical data found for {team_a}")

        if is_international:
            wr_rank_a = get_team_ranking(team_a)
            if wr_rank_a:
                st.metric("World Rugby Rank", f"#{wr_rank_a['rank']} ({wr_rank_a['points']:.1f} pts)")

    with col2:
        st.markdown("<h2 style='text-align: center; padding-top: 50px;'>vs</h2>", unsafe_allow_html=True)

    with col3:
        st.subheader("Away Team")
        away_options = [t for t in available_teams if t != team_a]
        team_b = st.selectbox("Select Away Team", away_options, key="fixture_team_b")

        stats_b = get_team_historical_stats(df, team_b, n_matches=10)
        if 'error' not in stats_b:
            st.metric("Avg Tries (Last 10)", f"{stats_b.get('avg_tries', 0):.2f}")
            st.metric("Recent Record", stats_b.get('recent_record', 'N/A'))
        else:
            st.caption(f"No historical data found for {team_b}")

        if is_international:
            wr_rank_b = get_team_ranking(team_b)
            if wr_rank_b:
                st.metric("World Rugby Rank", f"#{wr_rank_b['rank']} ({wr_rank_b['points']:.1f} pts)")

    st.markdown("---")

    # Generate prediction
    if st.button("🔮 Generate Prediction", type="primary", use_container_width=True):
        with st.spinner("Analysing historical data..."):
            prediction = predict_future_match(
                df, team_a=team_a, team_b=team_b,
                home_team=team_a, competition=competition,
                n_matches=10, elo_by_type=elo_by_type,
            )

            elo = prediction['elo']
            tries = prediction['expected_tries']
            score = prediction['expected_score']
            form_a = prediction['form'].get(team_a, {})
            form_b = prediction['form'].get(team_b, {})

            # ── Win probability ──────────────────────────────────────────
            col1, col2, col3 = st.columns([2, 1, 2])

            prob_a = elo['prob_a'] * 100
            prob_b = elo['prob_b'] * 100

            with col1:
                st.markdown(f"### {team_a}")
                st.metric("Win Probability", f"{prob_a:.1f}%")
                st.metric("Elo Rating", f"{elo['elo_a']:.0f}", delta="+50 (Home)")
                st.metric("Form", form_a.get('form', 'N/A'))

            with col2:
                st.markdown("<h1 style='text-align: center; padding-top: 40px;'>vs</h1>", unsafe_allow_html=True)

            with col3:
                st.markdown(f"### {team_b}")
                st.metric("Win Probability", f"{prob_b:.1f}%")
                st.metric("Elo Rating", f"{elo['elo_b']:.0f}")
                st.metric("Form", form_b.get('form', 'N/A'))

            # Win probability bar
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=[prob_a], y=['Win Probability'], orientation='h',
                name=team_a, marker_color='#3498db',
                text=f"{team_a}: {prob_a:.1f}%", textposition='inside',
            ))
            fig.add_trace(go.Bar(
                x=[prob_b], y=['Win Probability'], orientation='h',
                name=team_b, marker_color='#e74c3c',
                text=f"{team_b}: {prob_b:.1f}%", textposition='inside',
            ))
            fig.update_layout(
                barmode='stack', height=100, showlegend=False,
                xaxis_title="Probability (%)", yaxis_visible=False,
                margin=dict(l=0, r=0, t=10, b=30),
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("---")

            # ── Expected outcome ─────────────────────────────────────────
            st.markdown("## Expected Outcome")

            col1, col2, col3 = st.columns([2, 1, 2])

            with col1:
                tries_a = tries.get(team_a, 0)
                score_a = score.get(team_a, 0)
                if not pd.isna(tries_a):
                    st.metric("Expected Tries", f"{tries_a:.1f}")
                    st.metric("Expected Score", f"{score_a:.0f} pts")
                else:
                    st.warning("Insufficient data")

            with col2:
                st.markdown("<h2 style='text-align: center; padding-top: 30px;'>-</h2>", unsafe_allow_html=True)

            with col3:
                tries_b = tries.get(team_b, 0)
                score_b = score.get(team_b, 0)
                if not pd.isna(tries_b):
                    st.metric("Expected Tries", f"{tries_b:.1f}")
                    st.metric("Expected Score", f"{score_b:.0f} pts")
                else:
                    st.warning("Insufficient data")

            # ── Head-to-head ─────────────────────────────────────────────
            h2h = get_head_to_head(df, team_a, team_b)
            if h2h.get('matches', 0) > 0:
                st.markdown("---")
                st.markdown(f"### Head-to-Head History")
                st.markdown(f"**Record:** {h2h.get('summary', 'N/A')} ({h2h['matches']} matches)")
                if h2h.get('recent_matches'):
                    st.markdown("**Recent Meetings:**")
                    for match in h2h['recent_matches']:
                        st.markdown(f"- {match['date']}: {match['score']} tries")

            # ── Betting analytics ────────────────────────────────────────
            st.markdown("---")
            st.markdown("## Betting Analytics")

            tries_a_val = tries.get(team_a, 0)
            tries_b_val = tries.get(team_b, 0)

            if not pd.isna(tries_a_val) and not pd.isna(tries_b_val) and tries_a_val > 0 and tries_b_val > 0:
                bet_tab1, bet_tab2, bet_tab3, bet_tab4 = st.tabs([
                    "Poisson Model", "Implied Odds", "Value Finder", "Over/Under"
                ])

                poisson = poisson_outcomes(tries_a_val, tries_b_val)

                with bet_tab1:
                    st.markdown("### Poisson Try Distribution")
                    st.caption("Models each team's try-scoring as independent Poisson processes")

                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.metric(f"{team_a} Win", f"{poisson['home_win']*100:.1f}%")
                    with c2:
                        st.metric("Draw", f"{poisson['draw']*100:.1f}%")
                    with c3:
                        st.metric(f"{team_b} Win", f"{poisson['away_win']*100:.1f}%")

                    st.markdown(f"**Most likely scoreline:** {team_a} {poisson['most_likely_score'][0]} - {poisson['most_likely_score'][1]} {team_b} ({poisson['most_likely_prob']*100:.1f}%)")

                    c1, c2 = st.columns(2)
                    with c1:
                        dist_a = poisson_try_distribution(tries_a_val)
                        fig = go.Figure(go.Bar(
                            x=list(range(len(dist_a))), y=dist_a, marker_color='#3498db',
                            text=[f"{p*100:.1f}%" for p in dist_a], textposition='outside',
                        ))
                        fig.update_layout(title=f"{team_a} — P(tries = k)", xaxis_title="Tries",
                                          yaxis_title="Probability", height=300, margin=dict(t=40, b=30))
                        st.plotly_chart(fig, use_container_width=True)

                    with c2:
                        dist_b = poisson_try_distribution(tries_b_val)
                        fig = go.Figure(go.Bar(
                            x=list(range(len(dist_b))), y=dist_b, marker_color='#e74c3c',
                            text=[f"{p*100:.1f}%" for p in dist_b], textposition='outside',
                        ))
                        fig.update_layout(title=f"{team_b} — P(tries = k)", xaxis_title="Tries",
                                          yaxis_title="Probability", height=300, margin=dict(t=40, b=30))
                        st.plotly_chart(fig, use_container_width=True)

                    st.markdown("### Top 10 Most Likely Scorelines")
                    score_probs = poisson_exact_score_probs(tries_a_val, tries_b_val)
                    score_probs.columns = [f'{team_a} Tries', f'{team_b} Tries', 'Probability']
                    st.dataframe(score_probs, use_container_width=True, hide_index=True)

                    matrix = poisson['matrix']
                    fig = go.Figure(data=go.Heatmap(
                        z=matrix[:8, :8] * 100,
                        x=[str(i) for i in range(8)], y=[str(i) for i in range(8)],
                        colorscale='Blues',
                        text=np.round(matrix[:8, :8] * 100, 1), texttemplate="%{text}%",
                        hovertemplate=f"{team_a}: %{{y}} tries<br>{team_b}: %{{x}} tries<br>Probability: %{{z:.1f}}%<extra></extra>",
                    ))
                    fig.update_layout(
                        title="Scoreline Probability Matrix (%)",
                        xaxis_title=f"{team_b} Tries", yaxis_title=f"{team_a} Tries", height=400,
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with bet_tab2:
                    st.markdown("### Implied Odds")
                    st.caption("Model probabilities converted to betting odds formats")

                    odds_df = odds_table(poisson['home_win'], poisson['away_win'], team_a, team_b)
                    st.dataframe(odds_df, use_container_width=True, hide_index=True)

                    st.markdown("#### Elo-Based Odds (for comparison)")
                    elo_odds_df = odds_table(elo['prob_a'], elo['prob_b'], team_a, team_b)
                    st.dataframe(elo_odds_df, use_container_width=True, hide_index=True)

                    st.info("Compare these implied odds with bookmaker prices. If the bookmaker offers higher odds than our implied price, that's a potential value bet.")

                with bet_tab3:
                    st.markdown("### Value Bet Finder")
                    st.caption("Enter bookmaker odds to find edges")

                    vc1, vc2 = st.columns(2)
                    with vc1:
                        bookie_odds_a = st.number_input(
                            f"Bookmaker odds for {team_a} win (decimal)",
                            min_value=1.01, max_value=50.0, value=prob_to_decimal(poisson['home_win']),
                            step=0.05, key="bookie_a",
                        )
                    with vc2:
                        bookie_odds_b = st.number_input(
                            f"Bookmaker odds for {team_b} win (decimal)",
                            min_value=1.01, max_value=50.0, value=prob_to_decimal(poisson['away_win']),
                            step=0.05, key="bookie_b",
                        )

                    val_a = find_value(poisson['home_win'], bookie_odds_a)
                    val_b = find_value(poisson['away_win'], bookie_odds_b)

                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown(f"#### {team_a}")
                        edge_color = "🟢" if val_a['is_value'] else "🔴"
                        st.markdown(f"{edge_color} **{val_a['recommendation']}**")
                        st.metric("Model Edge", val_a['edge_pct'])
                        st.metric("Kelly Stake", val_a['kelly_pct'])
                        st.caption(f"Model: {val_a['model_prob']*100:.1f}% | Implied: {val_a['implied_prob']*100:.1f}%")

                    with c2:
                        st.markdown(f"#### {team_b}")
                        edge_color = "🟢" if val_b['is_value'] else "🔴"
                        st.markdown(f"{edge_color} **{val_b['recommendation']}**")
                        st.metric("Model Edge", val_b['edge_pct'])
                        st.metric("Kelly Stake", val_b['kelly_pct'])
                        st.caption(f"Model: {val_b['model_prob']*100:.1f}% | Implied: {val_b['implied_prob']*100:.1f}%")

                    with st.expander("How Kelly Criterion Works"):
                        st.markdown("""
                        The **Kelly Criterion** calculates the optimal fraction of your bankroll to wager:

                        ```
                        f* = (b * p - q) / b
                        ```

                        Where:
                        - `b` = decimal odds - 1 (net payout)
                        - `p` = model's win probability
                        - `q` = 1 - p (loss probability)

                        **Key points:**
                        - Kelly maximises long-term growth rate
                        - Most bettors use **fractional Kelly** (1/4 or 1/2) to reduce variance
                        - A Kelly of 0% means no edge — don't bet
                        - Never bet more than Kelly suggests
                        """)

                with bet_tab4:
                    st.markdown("### Over/Under Total Tries")
                    st.caption(f"Combined expected tries: {tries_a_val + tries_b_val:.1f}")

                    ou = poisson['over_under']
                    ou_rows = []
                    for line, data in sorted(ou.items()):
                        ou_rows.append({
                            'Line': f"{line} tries",
                            'Over %': f"{data['over']*100:.1f}%",
                            'Under %': f"{data['under']*100:.1f}%",
                            'Over Odds': data['over_odds'],
                            'Under Odds': data['under_odds'],
                        })
                    st.dataframe(pd.DataFrame(ou_rows), use_container_width=True, hide_index=True)

                    lines = sorted(ou.keys())
                    over_probs = [ou[l]['over'] * 100 for l in lines]

                    fig = go.Figure(go.Bar(
                        x=[f"O {l}" for l in lines], y=over_probs,
                        marker_color=['#2ecc71' if p > 50 else '#e74c3c' for p in over_probs],
                        text=[f"{p:.0f}%" for p in over_probs], textposition='outside',
                    ))
                    fig.update_layout(
                        title="Probability of Over on Each Line",
                        yaxis_title="Probability (%)", height=350, yaxis_range=[0, 100],
                    )
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.caption("Insufficient try data for betting analytics")

            # ── Inline news ──────────────────────────────────────────────
            st.markdown("---")
            st.markdown("## Latest News & Context")

            news_freshness = get_news_freshness()
            if news_freshness['status'] == 'no_data':
                st.info("No news data available. Run `python src/data_pipeline.py update` to fetch latest news.")
            else:
                st.caption(f"News data: {news_freshness['message']}")

                c1, c2 = st.columns(2)

                with c1:
                    st.markdown(f"**{team_a} News**")
                    context_a = get_team_context(team_a)
                    if context_a.get('news'):
                        for item in context_a['news'][:3]:
                            st.markdown(f"- [{item['headline'][:60]}...]({item.get('url', '#')})")
                    elif context_a.get('general_mentions'):
                        for item in context_a['general_mentions'][:3]:
                            st.markdown(f"- [{item['headline'][:60]}...]({item.get('url', '#')})")
                    else:
                        st.caption("No recent news found")

                with c2:
                    st.markdown(f"**{team_b} News**")
                    context_b = get_team_context(team_b)
                    if context_b.get('news'):
                        for item in context_b['news'][:3]:
                            st.markdown(f"- [{item['headline'][:60]}...]({item.get('url', '#')})")
                    elif context_b.get('general_mentions'):
                        for item in context_b['general_mentions'][:3]:
                            st.markdown(f"- [{item['headline'][:60]}...]({item.get('url', '#')})")
                    else:
                        st.caption("No recent news found")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Team Form
# ═════════════════════════════════════════════════════════════════════════════
def team_form_page(df, elo_by_type):
    """Team Form page — Elo trend, xTries, recent form, news."""
    st.header("📊 Team Form")

    teams_by_type = get_teams_by_type(df)

    col1, col2 = st.columns(2)

    with col1:
        team_type = st.selectbox(
            "Team Type",
            ["Club Teams", "National Teams"],
            help="National teams and club teams are tracked separately",
        )

    type_key = 'club' if team_type == "Club Teams" else 'national'
    ratings, history = elo_by_type[type_key]
    available_teams = teams_by_type[type_key]

    with col2:
        selected_team = st.selectbox("Select Team", sorted(available_teams))

    if not selected_team:
        return

    # ── Form summary metrics at top ──────────────────────────────────────
    current_elo = ratings.get(selected_team, 1500)
    profile = get_team_profile(df, selected_team)
    form = get_team_form(history, selected_team)

    # Compute win rate last 5
    team_history = history[history['team'] == selected_team].copy()
    if len(team_history) >= 5:
        last5 = team_history.sort_values('date').tail(5)
        win_rate_5 = (last5['result'] == 'W').mean()
    else:
        win_rate_5 = None

    # Tries per game trend direction
    team_df = df[df['team'] == selected_team].copy()
    if len(team_df) >= 6 and 'tries' in team_df.columns:
        recent_tries = team_df.sort_values('game_date').tail(5)['tries'].mean()
        older_tries = team_df.sort_values('game_date').tail(10).head(5)['tries'].mean()
        tries_trend = "Rising" if recent_tries > older_tries + 0.1 else ("Falling" if recent_tries < older_tries - 0.1 else "Stable")
    else:
        tries_trend = "N/A"

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Current Elo", f"{current_elo:.0f}")
    with col2:
        st.metric("Win Rate (Last 5)", f"{win_rate_5*100:.0f}%" if win_rate_5 is not None else "N/A")
    with col3:
        st.metric("Avg Tries", f"{profile.get('avg_tries', 0):.2f}")
    with col4:
        diff = profile.get('avg_tries_diff', 0)
        st.metric("Over/Under", f"{diff:+.2f}" if diff else "N/A",
                   delta=profile.get('over_under', ''))
    with col5:
        st.metric("Tries Trend", tries_trend)

    st.markdown("---")

    # ── Elo over time ────────────────────────────────────────────────────
    st.subheader("Elo Rating Over Time")

    if len(team_history) > 0:
        team_history = team_history.sort_values('date')

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=team_history['date'], y=team_history['elo_after'],
            mode='lines+markers', name='Elo Rating',
            line=dict(color='#3498db', width=2),
            marker=dict(size=8, color=team_history['result'].map({'W': '#2ecc71', 'L': '#e74c3c', 'D': '#f39c12'})),
        ))
        fig.add_hline(y=1500, line_dash="dash", line_color="gray", annotation_text="Starting Elo (1500)")
        fig.update_layout(
            title=f"{selected_team} Elo History",
            xaxis_title="Date", yaxis_title="Elo Rating", hovermode='x unified',
        )
        st.plotly_chart(fig, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Recent Form (Last 5)", form.get('form', 'N/A'))
        with c2:
            st.metric("Elo Trend", f"{form.get('elo_trend', 0):+.0f}")
        with c3:
            st.metric("W-D-L", f"{form.get('wins', 0)}-{form.get('draws', 0)}-{form.get('losses', 0)}")
    else:
        st.info("No Elo history available for this team")

    st.markdown("---")

    # ── xTries trend ─────────────────────────────────────────────────────
    st.subheader("Actual vs Expected Tries Trend")

    if 'xTries' in team_df.columns and len(team_df) > 0:
        team_df = team_df.sort_values('game_date')

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=team_df['game_date'], y=team_df['tries'],
            name='Actual Tries', mode='lines+markers', line=dict(color='#2ecc71'),
        ))
        fig.add_trace(go.Scatter(
            x=team_df['game_date'], y=team_df['xTries'],
            name='Expected Tries (xTries)', mode='lines', line=dict(color='#e74c3c', dash='dash'),
        ))
        fig.update_layout(
            title=f"{selected_team} — Tries vs xTries Over Time",
            xaxis_title="Date", yaxis_title="Tries", hovermode='x unified',
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Cumulative O/U
        team_df['cumulative_diff'] = team_df['tries_diff'].cumsum()

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=team_df['game_date'], y=team_df['cumulative_diff'],
            fill='tozeroy', name='Cumulative Over/Under', line=dict(color='#3498db'),
        ))
        fig2.add_hline(y=0, line_dash="dash", line_color="gray")
        fig2.update_layout(
            title=f"{selected_team} — Cumulative Over/Under Performance",
            xaxis_title="Date", yaxis_title="Cumulative Tries vs Expected", hovermode='x unified',
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No xTries data available for this team")

    # ── Recent matches ───────────────────────────────────────────────────
    st.subheader("Recent Matches")
    display_cols = ['game_date', 'team_vs', 'competition', 'tries']
    if 'tries_opp' in team_df.columns:
        display_cols.append('tries_opp')
    if 'xTries' in team_df.columns:
        display_cols.append('xTries')

    st.dataframe(
        team_df[display_cols].sort_values('game_date', ascending=False).head(10),
        use_container_width=True, hide_index=True,
    )

    # ── Inline news ──────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Latest News")

    news_freshness = get_news_freshness()
    if news_freshness['status'] == 'no_data':
        st.caption("No news data available. Run `python src/data_pipeline.py update` to fetch.")
    else:
        st.caption(f"News updated: {news_freshness['message']}")

        context = get_team_context(selected_team)

        if context.get('news'):
            for item in context['news'][:5]:
                url = item.get('url', '#')
                if url and url != '#':
                    st.markdown(f"- [{item['headline']}]({url})")
                else:
                    st.markdown(f"- {item['headline']}")
        elif context.get('general_mentions'):
            st.markdown("**Mentions in general rugby news:**")
            for item in context['general_mentions'][:3]:
                url = item.get('url', '#')
                if url and url != '#':
                    st.markdown(f"- [{item['headline']}]({url})")
                else:
                    st.markdown(f"- {item['headline']}")
        else:
            st.caption(f"No recent news found for {selected_team}")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Model Trust
# ═════════════════════════════════════════════════════════════════════════════
def model_trust_page(df, elo_by_type):
    """Model Trust page — calibration, backtesting P&L, Elo rankings."""
    st.header("🔒 Model Trust")

    mt_tab1, mt_tab2, mt_tab3 = st.tabs([
        "Calibration", "Backtesting", "Elo Rankings"
    ])

    # ── Calibration ──────────────────────────────────────────────────────
    with mt_tab1:
        st.subheader("Model Calibration")
        st.markdown(
            "How well do the Elo win-probability predictions match reality? "
            "A perfectly calibrated model's dots sit on the diagonal."
        )

        cal = calibration_analysis(df, elo_by_type, n_bins=10)

        if cal.get('empty'):
            st.warning("Not enough match data with Elo predictions for calibration analysis.")
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Brier Score", f"{cal['brier_score']:.4f}",
                          help="Lower is better. 0 = perfect, 0.25 = coin-flip baseline.")
            with c2:
                st.metric("ECE", f"{cal['ece']:.4f}",
                          help="Expected Calibration Error — avg gap between predicted and actual probability.")
            with c3:
                st.metric("Predictions Evaluated", f"{cal['n_predictions']:,}")

            bins_df = cal['bins']

            fig_cal = go.Figure()
            fig_cal.add_trace(go.Scatter(
                x=bins_df['avg_predicted'], y=bins_df['avg_actual'],
                mode='markers+lines',
                marker=dict(size=bins_df['count'] / bins_df['count'].max() * 30 + 6, color='#3498db'),
                name='Model',
                text=[f"n={c}" for c in bins_df['count']],
                hovertemplate='Predicted: %{x:.2f}<br>Actual: %{y:.2f}<br>%{text}',
            ))
            fig_cal.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                mode='lines', line=dict(dash='dash', color='red'),
                name='Perfect calibration',
            ))
            fig_cal.update_layout(
                title="Reliability Diagram",
                xaxis_title="Mean Predicted Probability",
                yaxis_title="Observed Win Rate",
                xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]),
                height=500,
            )
            st.plotly_chart(fig_cal, use_container_width=True)

            with st.expander("Calibration bin details"):
                show_bins = bins_df.copy()
                show_bins.columns = ['Bin', 'Avg Predicted', 'Avg Actual', 'Count']
                st.dataframe(show_bins, use_container_width=True, hide_index=True)

            st.markdown("""
            **Interpreting the reliability diagram:**
            - Points **above** the diagonal: model is **under-confident** (actual win rate > predicted)
            - Points **below** the diagonal: model is **over-confident** (actual win rate < predicted)
            - Dot size reflects the number of predictions in each bin
            """)

    # ── Backtesting ──────────────────────────────────────────────────────
    with mt_tab2:
        st.subheader("Backtesting P&L")
        st.markdown(
            "Simulated betting results using Elo-based win probabilities on historical matches. "
            "Flat stake at fair-value odds (no bookmaker margin)."
        )

        bt_col1, bt_col2 = st.columns(2)
        with bt_col1:
            min_conf = st.slider(
                "Minimum confidence to bet",
                min_value=0.50, max_value=0.80, value=0.55, step=0.05,
                format="%.0f%%",
                help="Only place bets when the model's win probability exceeds this threshold",
                key="bt_confidence",
            )
        with bt_col2:
            bt_stake = st.number_input(
                "Stake per bet (\u00a3)", min_value=1.0, max_value=100.0,
                value=10.0, step=5.0, key="bt_stake",
            )

        bt = backtest_elo_predictions(df, elo_by_type, stake=bt_stake, min_confidence=min_conf)

        if bt.get('empty'):
            st.warning("Not enough data to run the backtest.")
        else:
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                st.metric("Total Bets", bt['total_bets'])
            with c2:
                st.metric("Hit Rate", f"{bt['hit_rate']*100:.1f}%")
            with c3:
                colour = "normal" if bt['total_profit'] >= 0 else "inverse"
                st.metric("Net Profit", f"\u00a3{bt['total_profit']:.2f}",
                          delta=f"{bt['roi']:+.1f}% ROI", delta_color=colour)
            with c4:
                st.metric("Peak Profit", f"\u00a3{bt['peak_profit']:.2f}")
            with c5:
                st.metric("Max Drawdown", f"\u00a3{bt['max_drawdown']:.2f}")

            results_df = bt['results']

            fig_pl = go.Figure()
            fig_pl.add_trace(go.Scatter(
                x=results_df['bet_number'], y=results_df['cumulative_profit'],
                mode='lines',
                line=dict(color='#2ecc71' if bt['total_profit'] >= 0 else '#e74c3c', width=2),
                fill='tozeroy',
                fillcolor='rgba(46,204,113,0.15)' if bt['total_profit'] >= 0 else 'rgba(231,76,60,0.15)',
                name='Cumulative P&L',
            ))
            fig_pl.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_pl.update_layout(
                title="Cumulative Profit & Loss",
                xaxis_title="Bet Number",
                yaxis_title="Cumulative Profit (\u00a3)",
                height=450,
            )
            st.plotly_chart(fig_pl, use_container_width=True)

            # Profit by confidence band (dynamic based on threshold)
            band_edges = sorted(set([min_conf, 0.60, 0.65, 0.70, 0.80, 1.0]))
            band_edges = [e for e in band_edges if e >= min_conf]
            if len(band_edges) < 2:
                band_edges = [min_conf, 1.0]
            band_labels = [f"{int(band_edges[i]*100)}-{int(band_edges[i+1]*100)}%" for i in range(len(band_edges)-1)]
            results_df['conf_band'] = pd.cut(
                results_df['model_prob'],
                bins=band_edges,
                labels=band_labels,
            )
            band_stats = results_df.groupby('conf_band', observed=True).agg(
                bets=('profit', 'count'),
                total_profit=('profit', 'sum'),
                hit_rate=('actual_win', 'mean'),
            ).reset_index()
            band_stats['roi'] = (band_stats['total_profit'] / (band_stats['bets'] * bt_stake) * 100).round(1)

            fig_band = px.bar(
                band_stats, x='conf_band', y='roi',
                color='roi',
                color_continuous_scale=['#e74c3c', '#f39c12', '#2ecc71'],
                title="ROI by Confidence Band",
                labels={'conf_band': 'Model Confidence', 'roi': 'ROI (%)'},
            )
            fig_band.add_hline(y=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig_band, use_container_width=True)

            with st.expander("View individual bet results"):
                show_df = results_df[['date', 'team', 'opponent', 'model_prob', 'odds', 'actual_win', 'profit', 'cumulative_profit']].copy()
                show_df.columns = ['Date', 'Team', 'Opponent', 'Model Prob', 'Fair Odds', 'Won?', 'Profit (\u00a3)', 'Running Total (\u00a3)']
                show_df['Model Prob'] = show_df['Model Prob'].apply(lambda x: f"{x*100:.1f}%")
                st.dataframe(show_df, use_container_width=True, hide_index=True)

            st.caption(
                "This is a simulation using fair-value odds (1/probability). "
                "Real-world results would be worse due to bookmaker margins (overround)."
            )

    # ── Elo Rankings ─────────────────────────────────────────────────────
    with mt_tab3:
        st.info("National teams (Six Nations) and club teams (Premiership, Top 14, URC) are tracked separately since they don't play each other.")

        team_type = st.radio(
            "Select Team Category",
            ["Club Teams", "National Teams"],
            horizontal=True,
            help="Club teams compete in league/European competitions; National teams in international tournaments",
            key="elo_type",
        )

        type_key = 'club' if "Club" in team_type else 'national'
        ratings, history = elo_by_type[type_key]

        if not ratings:
            st.warning(f"No {type_key} team data available.")
        else:
            category_label = "Club" if type_key == 'club' else "National"
            st.subheader(f"Current {category_label} Team Rankings")

            rankings_df = get_rankings(ratings, top_n=100)

            for idx, row in rankings_df.iterrows():
                team = row['team']
                form_data = get_team_form(history, team)
                rankings_df.loc[idx, 'form'] = form_data.get('form', '')
                rankings_df.loc[idx, 'elo_trend'] = form_data.get('elo_trend', 0)

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric(f"{category_label} Teams Ranked", len(ratings))
            with c2:
                top_team = rankings_df.iloc[0]
                st.metric("Top Team", top_team['team'], delta=f"{top_team['elo']:.0f} Elo")
            with c3:
                avg_elo = sum(ratings.values()) / len(ratings)
                st.metric("Average Elo", f"{avg_elo:.0f}")
            with c4:
                elo_std = pd.Series(list(ratings.values())).std()
                st.metric("Elo Spread (σ)", f"{elo_std:.0f}")

            st.markdown("---")

            tier_filter = st.multiselect(
                "Filter by Tier",
                options=['Tier 1', 'Tier 2', 'Tier 3', 'Tier 4', 'Tier 5'],
                default=['Tier 1', 'Tier 2', 'Tier 3'],
                key="elo_tier_filter",
            )

            filtered_df = rankings_df[rankings_df['tier'].isin(tier_filter)] if tier_filter else rankings_df

            display_df = filtered_df[['rank', 'team', 'elo', 'tier', 'form', 'elo_trend']].copy()
            display_df['elo'] = display_df['elo'].round(0).astype(int)
            display_df['elo_trend'] = display_df['elo_trend'].round(0).astype(int)
            display_df.columns = ['Rank', 'Team', 'Elo', 'Tier', 'Form (Last 5)', 'Elo Trend']

            st.dataframe(display_df, use_container_width=True, hide_index=True)

            st.subheader(f"Top 20 {category_label} Teams by Elo")
            top20 = rankings_df.head(20)

            fig = px.bar(
                top20, x='elo', y='team', orientation='h',
                color='tier',
                color_discrete_map={
                    'Tier 1': '#2ecc71', 'Tier 2': '#3498db',
                    'Tier 3': '#f39c12', 'Tier 4': '#e74c3c', 'Tier 5': '#95a5a6',
                },
                title=f"{category_label} Team Elo Ratings",
            )
            fig.update_layout(
                yaxis={'categoryorder': 'total ascending'},
                xaxis_title="Elo Rating", yaxis_title="",
            )
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("Elo Methodology"):
                st.markdown("""
                The Elo rating system was originally developed for chess and has been adapted for rugby.
                It provides a dynamic measure of team strength that updates after each match.

                ### Configuration
                """)

                config_df = pd.DataFrame({
                    'Parameter': ['Initial Elo', 'K-Factor', 'Home Advantage', 'Margin Multiplier'],
                    'Value': [INITIAL_ELO, K_FACTOR, HOME_ADVANTAGE, MARGIN_MULTIPLIER],
                    'Description': [
                        'Starting rating for new teams',
                        'How much ratings change per match (higher = more volatile)',
                        'Elo points added to home team',
                        'Bonus multiplier for margin of victory',
                    ],
                })
                st.dataframe(config_df, use_container_width=True, hide_index=True)

                st.markdown("""
                ### Key Formulas

                **1. Win Probability**
                ```
                P(A wins) = 1 / (1 + 10^((Elo_B - Elo_A) / 400))
                ```

                A 100-point Elo difference = ~64% win probability for the higher-rated team.

                **2. Rating Change After Match**
                ```
                Change = K * (1 + 0.01 * margin) * (1 - expected)
                ```

                - Winner gains points, loser loses the same amount (zero-sum)
                - Bigger upsets = bigger rating changes
                - Larger margins = slightly bigger changes

                ### Interpreting Elo Differences

                | Elo Difference | Higher-Rated Win % | Interpretation |
                |----------------|-------------------|----------------|
                | 0 | 50% | Even match |
                | 50 | 57% | Slight favourite |
                | 100 | 64% | Clear favourite |
                | 150 | 70% | Strong favourite |
                | 200 | 76% | Heavy favourite |
                | 300 | 85% | Dominant favourite |
                | 400 | 91% | Overwhelming favourite |

                ### Limitations

                - **No squad changes:** Doesn't account for injuries, suspensions, or player transfers
                - **No context:** Treats all matches equally (pool stage vs knockout)
                - **Lag effect:** Takes time to reflect recent form changes
                """)


if __name__ == '__main__':
    main()
