import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TEAM_MAPPING = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Deccan Chargers": "Sunrisers Hyderabad",
}

def main():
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

    first_innings = (
        deliveries[deliveries["inning"] == 1]
        .groupby(deliv_key, as_index=False)["total_runs"]
        .sum()
        .rename(columns={"total_runs": "target"})
    )
    first_innings["target"] = first_innings["target"] + 1

    match_df = matches[[match_key, "venue", "winner"]].merge(
        first_innings, left_on=match_key, right_on=deliv_key, how="inner"
    )

    second_innings = deliveries[deliveries["inning"] == 2].copy()
    df = second_innings.merge(
        match_df[[match_key, "venue", "winner", "target"]],
        left_on=deliv_key,
        right_on=match_key,
        how="inner",
    )

    df = df.dropna(subset=["winner", "venue", "batting_team", "bowling_team"])
    df["current_score"] = df.groupby(deliv_key)["total_runs"].cumsum()
    df["runs_left"] = df["target"] - df["current_score"]

    over_col = df["over"] + 1 if df["over"].min() == 0 else df["over"]
    ball_col = df["ball"]
    df["balls_bowled"] = (over_col - 1) * 6 + ball_col
    df["balls_left"] = 120 - df["balls_bowled"]

    wicket_col = "is_wicket" if "is_wicket" in df.columns else None
    if wicket_col:
        df["wickets_fallen"] = df.groupby(deliv_key)[wicket_col].cumsum()
    else:
        df["wickets_fallen"] = 0
    df["wickets_left"] = 10 - df["wickets_fallen"]

    df = df[(df["balls_left"] > 0) & (df["runs_left"] >= 0) & (df["balls_bowled"] > 0)].copy()

    df["crr"] = (df["current_score"] * 6) / df["balls_bowled"]
    df["rrr"] = (df["runs_left"] * 6) / df["balls_left"]
    df["result"] = (df["batting_team"] == df["winner"]).astype(int)

    feature_cols = [
        "batting_team",
        "bowling_team",
        "venue",
        "runs_left",
        "balls_left",
        "wickets_left",
        "target",
        "crr",
        "rrr",
    ]

    X = df[feature_cols]
    y = df["result"]
    groups = df[deliv_key]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", drop="first"),
                ["batting_team", "bowling_team", "venue"],
            )
        ],
        remainder="passthrough",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(solver="liblinear", max_iter=1000)),
        ]
    )

    pipeline.fit(X_train, y_train)
    probs = pipeline.predict_proba(X_test)[:, 1]

    print(f"ROC-AUC: {roc_auc_score(y_test, probs):.4f}")
    print(f"Log Loss: {log_loss(y_test, probs):.4f}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, "models/win_prob_model.pkl")
    print("Saved model to models/win_prob_model.pkl")

if __name__ == "__main__":
    main()