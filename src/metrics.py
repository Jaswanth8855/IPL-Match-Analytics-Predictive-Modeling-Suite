import pandas as pd

def get_column(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    raise KeyError(f"None of {candidates} found in columns: {list(df.columns)}")

def phase_label(over_num):
    if over_num <= 6:
        return "Powerplay (1-6)"
    if over_num <= 15:
        return "Middle (7-15)"
    return "Death (16-20)"

def compute_batter_stats(df, min_balls=100):
    batter_col = get_column(df, ["batter", "batsman"])
    runs_col = get_column(df, ["batsman_runs", "runs_off_bat"])

    if "extras_type" in df.columns:
        legal_df = df[df["extras_type"] != "wides"].copy()
    elif "wide_runs" in df.columns:
        legal_df = df[df["wide_runs"] == 0].copy()
    else:
        legal_df = df.copy()

    stats = (
        legal_df.groupby(batter_col, as_index=False)
        .agg(runs=(runs_col, "sum"), balls=(runs_col, "count"))
    )
    stats = stats[stats["balls"] >= min_balls].copy()
    stats["strike_rate"] = (stats["runs"] / stats["balls"]) * 100
    return stats.sort_values("runs", ascending=False)

def compute_bowler_stats(df, min_balls=100):
    bowler_col = get_column(df, ["bowler"])
    total_runs_col = get_column(df, ["total_runs"])
    wicket_col = "is_wicket" if "is_wicket" in df.columns else None

    if "extras_type" in df.columns:
        legal_df = df[~df["extras_type"].isin(["wides", "noballs"])].copy()
        conceded_df = df[~df["extras_type"].isin(["byes", "legbyes"])].copy()
    else:
        legal_df = df.copy()
        conceded_df = df.copy()

    balls = legal_df.groupby(bowler_col).size().rename("legal_balls")
    runs = conceded_df.groupby(bowler_col)[total_runs_col].sum().rename("runs_conceded")

    stats = pd.concat([balls, runs], axis=1).fillna(0).reset_index()
    stats = stats[stats["legal_balls"] >= min_balls].copy()
    stats["economy"] = stats["runs_conceded"] / (stats["legal_balls"] / 6)

    if wicket_col:
        wickets = df.groupby(bowler_col)[wicket_col].sum().rename("wickets")
        stats = stats.merge(wickets, on=bowler_col, how="left")

    return stats.sort_values("economy", ascending=True)

def compute_phase_run_rates(df):
    total_runs_col = get_column(df, ["total_runs"])
    temp = df.copy()
    temp["phase"] = temp["over_num"].apply(phase_label)

    if "extras_type" in temp.columns:
        legal_mask = ~temp["extras_type"].isin(["wides", "noballs"])
    else:
        legal_mask = pd.Series(True, index=temp.index)

    phase_runs = temp.groupby(["batting_team", "phase"])[total_runs_col].sum()
    phase_balls = temp[legal_mask].groupby(["batting_team", "phase"]).size()

    summary = pd.concat([phase_runs.rename("runs"), phase_balls.rename("balls")], axis=1).reset_index()
    summary["run_rate"] = summary["runs"] / (summary["balls"] / 6)
    return summary

def compute_head_to_head(df, batter, bowler):
    batter_col = get_column(df, ["batter", "batsman"])
    bowler_col = get_column(df, ["bowler"])
    runs_col = get_column(df, ["batsman_runs", "runs_off_bat"])

    h2h = df[(df[batter_col] == batter) & (df[bowler_col] == bowler)].copy()
    if h2h.empty:
        return {"runs": 0, "balls": 0, "strike_rate": 0.0, "dismissals": 0}

    if "extras_type" in h2h.columns:
        legal = h2h[h2h["extras_type"] != "wides"]
    else:
        legal = h2h

    runs = int(legal[runs_col].sum())
    balls = int(len(legal))
    sr = (runs / balls * 100) if balls > 0 else 0.0
    dismissals = int(h2h["is_wicket"].sum()) if "is_wicket" in h2h.columns else 0

    return {"runs": runs, "balls": balls, "strike_rate": round(sr, 2), "dismissals": dismissals}