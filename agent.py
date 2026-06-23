import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def add_protein_feature(df, random_state=42):
    df = df.copy()
    rng = np.random.default_rng(random_state)

    base_protein = rng.normal(loc=60, scale=8, size=len(df))

    activity_effect = (
        df["VeryActiveMinutes"] * 0.35
        + df["FairlyActiveMinutes"] * 0.15
    )

    calorie_effect = df["Calories"] * 0.012
    random_noise = rng.normal(loc=0, scale=5, size=len(df))

    df["ProteinGrams"] = (
        base_protein
        + activity_effect
        + calorie_effect
        + random_noise
    )

    df["ProteinGrams"] = df["ProteinGrams"].clip(
        lower=40,
        upper=160
    ).round(1)

    return df


def prepare_user_features(df):
    user_features = df.groupby("Id").agg({
        "TotalSteps": "mean",
        "Calories": "mean",
        "VeryActiveMinutes": "mean",
        "FairlyActiveMinutes": "mean",
        "LightlyActiveMinutes": "mean",
        "SedentaryMinutes": "mean",
        "ProteinGrams": "mean"
    }).reset_index()

    return user_features


def train_kmeans(user_features, n_clusters=3):
    features = [
        "TotalSteps",
        "Calories",
        "VeryActiveMinutes",
        "FairlyActiveMinutes",
        "LightlyActiveMinutes",
        "SedentaryMinutes",
        "ProteinGrams"
    ]

    X = user_features[features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    user_features["Cluster"] = model.fit_predict(X_scaled)

    return user_features, model, scaler


def label_clusters(user_features):
    cluster_summary = user_features.groupby("Cluster").agg({
        "TotalSteps": "mean",
        "VeryActiveMinutes": "mean",
        "SedentaryMinutes": "mean",
        "Calories": "mean",
        "ProteinGrams": "mean"
    })

    cluster_labels = {}

    for cluster_id, row in cluster_summary.iterrows():

        if (
            row["TotalSteps"] >= 9000
            and row["VeryActiveMinutes"] >= 25
        ):
            cluster_labels[cluster_id] = "Highly Active User"

        elif row["SedentaryMinutes"] >= 700:
            cluster_labels[cluster_id] = "Sedentary User"

        else:
            cluster_labels[cluster_id] = "Moderately Active User"

    user_features["ClusterLabel"] = user_features["Cluster"].map(
        cluster_labels
    )

    return user_features, cluster_labels


def agent_recommendation(row):
    suggestions = []

    if row["ClusterLabel"] == "Highly Active User":
        suggestions.append("Maintain your current activity level.")

    elif row["ClusterLabel"] == "Moderately Active User":
        suggestions.append("Try to increase daily steps and active minutes.")

    elif row["ClusterLabel"] == "Sedentary User":
        suggestions.append(
            "Reduce sedentary time and add short walking sessions.")

    if row["SedentaryMinutes"] > 700:
        suggestions.append("Your sedentary time is high.")

    if row["VeryActiveMinutes"] < 20:
        suggestions.append("Increase high-intensity activity minutes.")

    if row["ProteinGrams"] < 60:
        suggestions.append("Your estimated protein intake is relatively low.")

    elif row["ProteinGrams"] > 130:
        suggestions.append("Your estimated protein intake is relatively high.")

    return suggestions


def benchmark_tool_agent(all_users):
    best_user = all_users.loc[
        all_users["VeryActiveMinutes"].idxmax()
    ]

    return {
        "BestUserId": int(best_user["Id"]),
        "BenchmarkSteps": round(best_user["TotalSteps"]),
        "BenchmarkVeryActiveMinutes": round(
            best_user["VeryActiveMinutes"], 1
        )
    }


def evaluation_agent(current_steps, final_goal, risk_level):
    increase_percent = (
        (final_goal - current_steps)
        / max(current_steps, 1)
    ) * 100

    if risk_level == "Low" and increase_percent <= 25:
        return {
            "Result": "Success",
            "Reason": "The goal is realistic, safe, and achievable."
        }

    return {
        "Result": "Needs Revision",
        "Reason": "The goal may be too aggressive and should be adjusted."
    }


def goal_negotiation_agent(row, all_users):
    current_steps = row["TotalSteps"]
    cluster_label = row["ClusterLabel"]
    sedentary_minutes = row["SedentaryMinutes"]
    very_active_minutes = row["VeryActiveMinutes"]

    debate_log = []

    benchmark = benchmark_tool_agent(all_users)

    debate_log.append(
        "🛠️ Benchmark Tool Agent: Searching user activity database..."
    )

    debate_log.append(
        f"🛠️ Benchmark Tool Agent: Best performer is User "
        f"{benchmark['BestUserId']} with "
        f"{benchmark['BenchmarkSteps']} average steps."
    )

    if cluster_label == "Sedentary User":
        proposed_goal = current_steps * 1.30
        difficulty = "Medium"

        debate_log.append(
            "🎯 Goal Setter Agent: User is sedentary, so I propose a 30% step increase."
        )

    elif cluster_label == "Moderately Active User":
        proposed_goal = current_steps * 1.20
        difficulty = "Medium"

        debate_log.append(
            "🎯 Goal Setter Agent: User is moderately active, so I propose a 20% step increase."
        )

    else:
        proposed_goal = current_steps * 1.10
        difficulty = "Low"

        debate_log.append(
            "🎯 Goal Setter Agent: User is highly active, so I propose a 10% improvement goal."
        )

    max_safe_increase = 25

    if sedentary_minutes > 750:
        max_safe_increase = 20
        debate_log.append(
            "🩺 Health Guardian Agent: Sedentary time is high, so maximum safe increase is set to 20%."
        )
    else:
        debate_log.append(
            "🩺 Health Guardian Agent: Maximum safe increase is set to 25%."
        )

    loop_count = 0

    while True:
        increase_percent = (
            (proposed_goal - current_steps)
            / max(current_steps, 1)
        ) * 100

        debate_log.append(
            f"🔁 Autonomous Loop: Checking proposed increase = {increase_percent:.1f}%."
        )

        if increase_percent <= max_safe_increase:
            risk_level = "Low"

            debate_log.append(
                "🩺 Health Guardian Agent: The goal is safe and realistic."
            )
            break

        debate_log.append(
            "🩺 Health Guardian Agent: Goal is too aggressive. Reducing target..."
        )

        proposed_goal = current_steps * (
            1 + max_safe_increase / 100
        )

        loop_count += 1

        if loop_count >= 3:
            risk_level = "Medium"

            debate_log.append(
                "🩺 Health Guardian Agent: Goal adjusted after multiple checks."
            )
            break

    final_goal = round(proposed_goal)

    if very_active_minutes < 20:
        plan = (
            f"Aim for {final_goal} steps per day and add 10 minutes of brisk walking."
        )

    elif sedentary_minutes > 700:
        plan = (
            f"Aim for {final_goal} steps per day and reduce sedentary time with short walking breaks."
        )

    else:
        plan = (
            f"Maintain current activity and aim for {final_goal} steps per day."
        )

    debate_log.append(
        f"📋 Planning Agent: Final plan created: {plan}"
    )

    evaluation = evaluation_agent(
        current_steps,
        final_goal,
        risk_level
    )

    debate_log.append(
        f"🧪 Evaluation Agent: {evaluation['Result']}"
    )

    debate_log.append(
        f"🧪 Evaluation Agent: {evaluation['Reason']}"
    )

    if risk_level == "Low":
        confidence = 90
    else:
        confidence = 78

    return {
        "CurrentSteps": round(current_steps),
        "ProposedGoal": round(proposed_goal),
        "FinalGoal": final_goal,
        "IncreasePercent": round(
            ((final_goal - current_steps) / max(current_steps, 1)) * 100,
            1
        ),
        "RiskLevel": risk_level,
        "Difficulty": difficulty,
        "Confidence": confidence,
        "Plan": plan,
        "DebateLog": debate_log,
        "Benchmark": benchmark,
        "Evaluation": evaluation
    }


def run_agent(df):
    df = add_protein_feature(df)

    user_features = prepare_user_features(df)

    user_features, model, scaler = train_kmeans(user_features)

    user_features, cluster_labels = label_clusters(user_features)

    user_features["Recommendations"] = user_features.apply(
        agent_recommendation,
        axis=1
    )

    user_features["GoalNegotiation"] = user_features.apply(
        lambda row: goal_negotiation_agent(row, user_features),
        axis=1
    )

    return user_features, cluster_labels


def find_best_user(user_features):
    best_user = user_features.loc[
        user_features["VeryActiveMinutes"].idxmax()
    ]

    return best_user
