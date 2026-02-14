# Feature Comparison: RugbyPy vs Academic Paper

## Martinez-Arastey et al. (2025) - "Foundations of Expected Points in Rugby Union"

### Their Data
- **Source**: Opta phase-level data
- **Volume**: 35,199 phases from 132 Premiership matches
- **Granularity**: Phase-by-phase (each play/possession)

### Their Features
| Feature | Description |
|---------|-------------|
| Field X/Y | Exact coordinates on the pitch |
| Zone | Categorical field position (own 22, midfield, opp 22) |
| Play Type | Set piece, open play, turnover, restart |
| Score Difference | Point differential at that moment |
| Time Remaining | Seconds left in match |
| Previous Phase Outcome | What happened on prior possession |
| Possession Number | Sequential count of possessions |

### Their Results
- 39.7% accuracy predicting scoring outcomes
- Below 44.3% baseline (always predict most common class)
- Challenge: severe class imbalance (scoring is rare)

---

## Our Data (RugbyPy)

### Data Available
- **Source**: RugbyPy public API
- **Volume**: 984 team-match records (492 matches)
  - Premiership: 433 matches (2022-2025)
  - Six Nations: 59 matches (2022-2025)
- **Granularity**: Match-level aggregates

### Available Features (59 columns)

#### Scoring
- `tries` - Total tries scored
- `conversion_goals` - Successful conversions
- `penalty_goals` - Penalty kicks scored

#### Territory/Possession
- `possession` - % of possession
- `territory` - % of territory
- `pc_possession_first` / `pc_possession_second` - Possession by half
- `pc_territory_first` / `pc_territory_second` - Territory by half

#### Attack Quality
- `clean_breaks` - Line breaks beating defenders
- `defenders_beaten` - Individual defenders beaten
- `line_breaks` - Defensive line penetrations
- `meters_run` / `metres_carried` - Ground gained
- `passes` - Total passes
- `offload` - Offloads in contact
- `runs` / `carries` - Ball carries

#### Set Pieces
- `lineouts_won` / `total_lineouts` - Lineout success
- `lineout_won_steal` - Opposition lineout steals
- `scrums_won` / `scrums_total` - Scrum success
- `mauls_won` / `mauls_total` - Maul success

#### Defense
- `tackles` / `tackles_made` - Total tackles
- `missed_tackles` / `tackles_missed` - Missed tackles
- `dominant_tackles` - Dominant/driving tackles

#### Breakdown
- `rucks_won` / `rucks_total` - Ruck success
- `turnovers_conceded` / `turnovers_won` - Turnover stats
- `tackle_turnover` - Turnovers at tackle
- `turnover_knock_on` - Knock-on turnovers

#### Discipline
- `penalties_conceded` - Penalties given away
- `yellow_cards` / `red_cards` - Cards received

#### Kicking
- `kicks` / `kicks_from_hand` - Kicks made
- `kick_percent_success` - Kick success rate

---

## Gap Analysis

| Aspect | Academic Paper | RugbyPy | Gap |
|--------|---------------|---------|-----|
| **Spatial Data** | X/Y coordinates | Territory % only | Cannot locate events on pitch |
| **Temporal Data** | Time remaining | None | Cannot track game state |
| **Sequence Data** | Phase-by-phase | Match aggregates | Cannot model play sequences |
| **Score State** | Live score difference | Final score only | Cannot track momentum |
| **Granularity** | 35,199 phases | 30 match records | 1000x less granular |
| **Play Types** | Set piece, turnover, etc. | Aggregate counts | Cannot classify individual plays |

---

## What We CAN Build

Despite limitations, we can create a meaningful xP model:

### Possible Approaches

1. **Match-Level xTries Model**
   - Predict tries scored per match from team metrics
   - Features: possession, territory, clean breaks, set piece success
   - Target: tries scored (0-7 typical range)

2. **Team Performance Analysis**
   - Compare actual tries vs expected tries
   - Identify over/under-performing teams
   - Analyze what metrics drive scoring

3. **Feature Importance Study**
   - Which metrics best predict try scoring?
   - Can we create composite "attack quality" metrics?
   - How does set piece efficiency relate to scoring?

### Honest Limitations

- Cannot replicate phase-level xP methodology
- Cannot track in-game scoring probability
- Cannot model field position impact
- Sample size limits statistical power

### Value Proposition

- Demonstrates understanding of xP concepts
- Works with publicly available data
- Creates interpretable, coach-friendly insights
- Honest about constraints while maximizing value

---

## Data Leakage Warning

The following features must be **EXCLUDED from modeling** as they are directly dependent on tries scored:

| Feature | Reason |
|---------|--------|
| `conversion_goals` | Can only attempt after scoring a try (r=0.86 with tries) |
| `penalty_goals` | Scoring outcome, not a predictor |
| `score` | Final result (includes tries × 5 + conversions × 2 + penalties × 3) |
| `team_vs_score` | Opponent's final result |

These are **outcomes**, not **predictive features**.
