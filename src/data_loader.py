import pandas as pd
import streamlit as st

TEAM_MAPPING = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Deccan Chargers": "Sunrisers Hyderabad",
}

@st.cache_data
def load_data():
    matches = pd.read_csv("data/matches.csv")
    deliveries = pd.read_csv("data/deliveries.csv")

    for col in ["team1", "team2", "toss_winner", "winner"]:
        if col in matches.columns:
            matches[col] = matches[col].replace(TEAM_MAPPING)

    for col in ["batting_team", "bowling_team"]:
        if col in deliveries.columns:
            deliveries[col] = deliveries[col].replace(TEAM_MAPPING)

    match_key = "id" if "id" in matches.columns else "match_id"
    deliv_key = "match_id" if "match_id" in deliveries.columns else "id"

    merged = deliveries.merge(
        matches,
        left_on=deliv_key,
        right_on=match_key,
        how="left",
        suffixes=("", "_match"),
    )

    if "over" in merged.columns and merged["over"].min() == 0:
        merged["over_num"] = merged["over"] + 1
    elif "over" in merged.columns:
        merged["over_num"] = merged["over"]

    return matches, deliveries, merged