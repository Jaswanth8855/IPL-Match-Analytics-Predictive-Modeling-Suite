import os
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from src.data_loader import load_data
from src.metrics import (
    compute_batter_stats,
    compute_bowler_stats,
    compute_head_to_head,
    compute_phase_run_rates,
    get_column,
)

st.set_page_config(page_title="IPL Analytics & Win Probability", layout="wide")
st.title("IPL Match Analytics & Predictive Modeling Suite")

matches, deliveries, df = load_data()

st.sidebar.header("Global Filters")
seasons = sorted(matches["season"].dropna().astype(str).unique())
selected_seasons = st.sidebar.multiselect("Season", seasons, default=seasons)

teams = sorted(matches["team1"].dropna().unique())
selected_team = st.sidebar.selectbox("Team", ["All"] + teams)

filtered_matches = matches[matches["season"].astype(str).isin(selected_seasons)].copy()
filtered_df = df[df["season"].astype(str).isin(selected_seasons)].copy()

if selected_team != "All":
    filtered_matches = filtered_matches[
        (filtered_matches["team1"] == selected_team)
        | (filtered_matches["team2"] == selected_team)
    ]
    filtered_df = filtered_df[
        (filtered_df["batting_team"] == selected_team)
        | (filtered_df["bowling_team"] == selected_team)
    ]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Matches", len(filtered_matches))
toss_win_pct = (filtered_matches["toss_winner"] == filtered_matches["winner"]).mean() * 100
c2.metric("Toss-Win → Match-Win %", f"{toss_win_pct:.1f}%")
c3.metric("Teams", filtered_matches["team1"].nunique())
c4.metric("Deliveries Analyzed", f"{len(filtered_df):,}")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Overview & Toss", "Phase & Death Overs", "Player Deep-Dive", "Win Probability"]
)

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        toss_summary = (
            filtered_matches.assign(won=lambda x: x["toss_winner"] == x["winner"])
            .groupby("toss_decision")["won"]
            .mean()
            .mul(100)
            .reset_index()
        )
        fig = px.bar(
            toss_summary,
            x="toss_decision",
            y="won",
            text_auto=".1f",
            labels={"toss_decision": "Toss Decision", "won": "Win %"},
            title="Win % by Toss Decision",
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        season_counts = filtered_matches.groupby("season").size().reset_index(name="matches")
        fig2 = px.line(
            season_counts,
            x="season",
            y="matches",
            markers=True,
            title="Matches per Season",
        )
        st.plotly_chart(fig2, use_container_width=True)

with tab2:
    if "over_num" in filtered_df.columns:
        phase_df = compute_phase_run_rates(filtered_df)
        fig_phase = px.bar(
            phase_df,
            x="batting_team",
            y="run_rate",
            color="phase",
            barmode="group",
            title="Phase-Wise Run Rate (Powerplay / Middle / Death)",
            labels={"batting_team": "Team", "run_rate": "Run Rate"},
        )
        st.plotly_chart(fig_phase, use_container_width=True)

with tab3:
    min_balls = st.slider("Minimum Balls Faced / Bowled", 30, 500, 100, step=10)
    b_col1, b_col2 = st.columns(2)

    with b_col1:
        batter_stats = compute_batter_stats(filtered_df, min_balls=min_balls)
        batter_col = get_column(filtered_df, ["batter", "batsman"])
        fig_bat = px.scatter(
            batter_stats.head(40),
            x="balls",
            y="runs",
            size="strike_rate",
            color="strike_rate",
            hover_name=batter_col,
            title="Top Batters: Runs vs Balls (Color/Size = Strike Rate)",
        )
        st.plotly_chart(fig_bat, use_container_width=True)

    with b_col2:
        bowler_stats = compute_bowler_stats(filtered_df, min_balls=min_balls)
        bowler_col = get_column(filtered_df, ["bowler"])
        y_col = "wickets" if "wickets" in bowler_stats.columns else "runs_conceded"
        fig_bowl = px.scatter(
            bowler_stats.head(40),
            x="economy",
            y=y_col,
            hover_name=bowler_col,
            color="economy",
            title="Top Bowlers: Economy vs Wickets",
        )
        st.plotly_chart(fig_bowl, use_container_width=True)

    st.subheader("Head-to-Head Matchup")
    batter_col = get_column(df, ["batter", "batsman"])
    bowler_col = get_column(df, ["bowler"])
    h1, h2 = st.columns(2)
    sel_batter = h1.selectbox("Batter", sorted(df[batter_col].dropna().unique()))
    sel_bowler = h2.selectbox("Bowler", sorted(df[bowler_col].dropna().unique()))
    h2h = compute_head_to_head(df, sel_batter, sel_bowler)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Runs", h2h["runs"])
    m2.metric("Balls", h2h["balls"])
    m3.metric("Strike Rate", h2h["strike_rate"])
    m4.metric("Dismissals", h2h["dismissals"])

with tab4:
    model_path = "models/win_prob_model.pkl"
    if not os.path.exists(model_path):
        st.warning("Model not trained yet. Run `python src/train_model.py` in your terminal first.")
    else:
        model = joblib.load(model_path)
        venues = sorted(matches["venue"].dropna().unique())
        r1, r2, r3 = st.columns(3)
        batting_team = r1.selectbox("Batting Team (Chasing)", teams, index=0)
        bowling_team = r2.selectbox("Bowling Team (Defending)", teams, index=1 if len(teams) > 1 else 0)
        venue = r3.selectbox("Venue", venues)

        s1, s2, s3, s4 = st.columns(4)
        target = s1.number_input("Target Score", min_value=50, max_value=300, value=180)
        score = s2.number_input("Current Score", min_value=0, max_value=299, value=90)
        overs = s3.number_input("Overs Completed", min_value=1.0, max_value=19.5, value=10.0, step=0.1)
        wickets = s4.number_input("Wickets Fallen", min_value=0, max_value=9, value=2)

        if st.button("Predict Win Probability"):
            completed_overs = int(overs)
            extra_balls = int(round((overs - completed_overs) * 10))
            balls_bowled = completed_overs * 6 + extra_balls
            balls_left = max(1, 120 - balls_bowled)
            runs_left = max(0, target - score)
            wickets_left = 10 - wickets
            crr = (score * 6) / max(1, balls_bowled)
            rrr = (runs_left * 6) / balls_left

            input_df = pd.DataFrame(
                [
                    {
                        "batting_team": batting_team,
                        "bowling_team": bowling_team,
                        "venue": venue,
                        "runs_left": runs_left,
                        "balls_left": balls_left,
                        "wickets_left": wickets_left,
                        "target": target,
                        "crr": crr,
                        "rrr": rrr,
                    }
                ]
            )
            win_prob = model.predict_proba(input_df)[0][1] * 100
            st.success(f"{batting_team} Win Probability: **{win_prob:.1f}%**")
            st.info(f"{bowling_team} Win Probability: **{100 - win_prob:.1f}%**")