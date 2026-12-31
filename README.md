# PitchIQ — IPL Match Analytics & Win-Probability Engine

An end-to-end Data Science & interactive analytics platform analyzing ball-by-ball IPL data, phase-wise run rates, player matchups, and live 2nd-innings chase win probabilities.

## Key Highlights
- **Data Engineering:** Normalized historical franchise renames and joined ball-by-ball deliveries with match metadata; excluded wides/no-balls when computing legal balls faced/bowled.
- **ML Model:** Trained a Logistic Regression pipeline (`OneHotEncoder` + `ColumnTransformer`) on 2nd-innings chase states with **match-level splitting (`GroupShuffleSplit`)** to prevent data leakage.
  - **ROC-AUC:** `0.8713`
  - **Log Loss:** `0.4408`
- **Dashboard:** Interactive Streamlit + Plotly app featuring global season/team filters, toss impact, Powerplay/Middle/Death run rates, batter vs. bowler head-to-head matchups, and a live win-probability simulator.

## Run Locally
```bash
pip install -r requirements.txt
python src/train_model.py
streamlit run app.py