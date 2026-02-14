# Rugby Expected Points (xP) Project Brief for Claude Code

## Project Overview

I'm building an Expected Points model for rugby union as a portfolio project for Forward Deployed Data Scientist roles. This implements recent academic research (Martinez-Arastey et al. 2025) in a practical, accessible way.

## Context & Research

**Key Academic Paper:**
- Martinez-Arastey et al. (2025) "Foundations of Expected Points in Rugby Union"
- They achieved 39.7% accuracy predicting scoring outcomes (below 44.3% baseline)
- Used 132 Premiership matches, 35,199 phases
- Key challenge: severe class imbalance (scoring is rare)

**Their Features:**
- Field location/zones
- Play type (set piece, turnover, etc.)
- Score difference
- Time remaining
- Previous outcomes

**What I Have Access To:**
- RugbyPy library: provides match-level aggregate statistics
- Data available: 2022-2024 seasons, major competitions
- Statistics per match: possession%, territory%, metres, clean breaks, defenders beaten, line breaks, rucks won, lineouts, scrums, tries scored, etc.

**Key Limitation:**
- I have MATCH-LEVEL aggregates, not PHASE-LEVEL data
- No X/Y coordinates or temporal sequence data
- Need to work with what's available while acknowledging limitations

## Project Goals

**Primary Goal:**
Implement rugby xP methodology using publicly available data, focusing on practical application rather than beating academic benchmarks.

**Deliverables:**
1. Data collection pipeline (rugbypy)
2. Feature engineering from aggregate stats
3. Baseline model (predict tries/points per match)
4. Interactive visualization/dashboard
5. Documentation and blog post

**Success Criteria:**
- Working model that demonstrates xP concepts
- Clean, professional code
- Honest about limitations
- Accessible to non-technical audiences

## Technical Approach

**Phase 1: Data Collection & Exploration**
- Collect 2023-2024 Six Nations + Premiership data using rugbypy
- Explore data quality and coverage
- Map available features to Martinez-Arastey's approach
- Identify class imbalance issues

**Phase 2: Feature Engineering**
- Create features from aggregate statistics
- Territory% as field position proxy
- Possession quality metrics
- Set piece performance indicators
- Historical team performance

**Phase 3: Modeling**
- Start with simple baseline (always predict median)
- Logistic regression for tries scored (0, 1, 2, 3+)
- Handle class imbalance (SMOTE, class weights)
- Try Random Forest, XGBoost
- Focus on interpretability

**Phase 4: Deployment**
- Streamlit dashboard showing xP by team/match
- Visualizations of key features
- Comparison of actual vs expected tries
- Team performance analysis

## Project Structure

```
rugby-xp/
├── data/
│   ├── raw/              # Raw rugbypy downloads
│   └── processed/        # Cleaned data
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_validation.ipynb
├── src/
│   ├── data_collection.py
│   ├── features.py
│   ├── models.py
│   └── utils.py
├── app/                  # Streamlit app
├── requirements.txt
└── README.md
```

## Key Requirements

**Python Libraries:**
```
rugbypy
pandas
numpy
scikit-learn
xgboost
imbalanced-learn
matplotlib
seaborn
plotly
streamlit
jupyter
```

**Data Collection:**
```python
import rugbypy as prg

# Collect matches for a date
matches = prg.fetch_matches(date="20230101")

# Get team stats
team_stats = prg.fetch_team_stats(team_id="25907")

# Get player stats
player_stats = prg.fetch_player_stats(player_id="16004")
```

## Expected Challenges

1. **Class Imbalance**: Most matches have 2-4 tries, but range is 0-10+
2. **Data Granularity**: Match-level vs phase-level (what academics had)
3. **Feature Engineering**: Creating meaningful features from aggregates
4. **Limited Context**: No in-game temporal information
5. **Model Accuracy**: May not reach high accuracy due to rugby's chaotic nature

## What Success Looks Like

**Not Success:**
- ❌ Claiming to beat academic research
- ❌ Achieving unrealistic accuracy
- ❌ Overselling the model's capabilities

**Success:**
- ✅ Working implementation of xP concepts
- ✅ Clean, documented code
- ✅ Honest discussion of limitations
- ✅ Practical tool for exploration/learning
- ✅ Clear visualization of results
- ✅ Demonstrates understanding of problem space

## Specific Tasks for Claude Code

**Immediate (This Week):**
1. Set up project structure and dependencies
2. Create data collection script for Six Nations 2023-2024
3. Build initial exploration notebook
4. Generate summary statistics and visualizations
5. Map rugbypy features to xP framework

**Next Steps (Week 2):**
1. Feature engineering pipeline
2. Baseline model implementation
3. Handle class imbalance
4. Model evaluation metrics

**Final Steps (Week 3-4):**
1. Model iterations and improvements
2. Streamlit dashboard
3. Documentation and README
4. Blog post draft

## Important Notes

- **Be realistic about limitations**: This is implementing research, not inventing new methods
- **Focus on clean code**: Quality > novelty for this project
- **Prioritize interpretability**: Coaches need to understand the model
- **Document decisions**: Why certain approaches were chosen
- **Acknowledge academic work**: Properly cite Martinez-Arastey et al.

## Questions to Explore

1. Can we predict tries scored per match with reasonable accuracy?
2. What features are most predictive of scoring?
3. How does territory% relate to actual scoring?
4. Which teams over/under-perform their xP?
5. Can we identify tactical patterns from aggregate stats?

## Background Context

I'm Rory Wilson:
- MIT MBAn graduate (5.0 GPA)
- Data Scientist at Taxwell
- Irish, played rugby at UCD
- Building portfolio for Forward Deployed Data Scientist roles
- Website: rorywilson.ai

This project demonstrates:
- Research literacy (understanding academic papers)
- Practical implementation skills
- Working with real-world constraints
- Communication to technical and non-technical audiences
- Honest assessment of what's possible

## References

1. Martinez-Arastey, G. et al. (2025) "Foundations of Expected Points in Rugby Union: A Methodological Approach" - Journal of Sports Analytics
2. Fitzpatrick, B. & Nolan (2024) "The application of expected points in rugby union: proposal of a novel framework"
3. Kempton et al. (2016) "The expected value of possession in professional rugby league match-play"
4. Stats Perform/Opta - Commercial xP implementations

## Getting Started

Start with Phase 1:
1. Install rugbypy: `pip install rugbypy`
2. Collect sample data for Six Nations 2023
3. Explore what features are available
4. Create initial visualizations
5. Compare to Martinez-Arastey's approach

Focus on getting something working quickly, then iterate.
