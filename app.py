from agent import find_best_user, run_agent

import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Fitness Data Analyzer",
    page_icon="🏃",
    layout="wide"
)

st.title("🏃 Agentic AI Fitness Data Analyzer")

uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        results, cluster_labels = run_agent(df)

        st.success("CSV file analyzed successfully.")

        st.subheader("User Analysis Table")

        display_columns = [
            "Id",
            "TotalSteps",
            "Calories",
            "VeryActiveMinutes",
            "SedentaryMinutes",
            "ProteinGrams",
            "Cluster",
            "ClusterLabel"
        ]

        st.dataframe(
            results[display_columns],
            use_container_width=True
        )

        st.subheader("Individual User Analysis")

        for _, row in results.iterrows():

            with st.expander(
                f"User {int(row['Id'])} — {row['ClusterLabel']}"
            ):

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Average Steps",
                    f"{row['TotalSteps']:.0f}"
                )

                col2.metric(
                    "Average Calories",
                    f"{row['Calories']:.0f} kcal"
                )

                col3.metric(
                    "Estimated Protein",
                    f"{row['ProteinGrams']:.1f} g"
                )

                col4, col5, col6 = st.columns(3)

                col4.metric(
                    "Very Active Minutes",
                    f"{row['VeryActiveMinutes']:.1f}"
                )

                col5.metric(
                    "Sedentary Minutes",
                    f"{row['SedentaryMinutes']:.1f}"
                )

                col6.metric(
                    "Cluster",
                    int(row["Cluster"])
                )

                st.write(
                    f"**Activity Category:** "
                    f"{row['ClusterLabel']}"
                )

                st.write("**Agent Recommendations:**")

                recommendations = row["Recommendations"]

                if isinstance(recommendations, list):
                    for recommendation in recommendations:
                        st.write(f"- {recommendation}")
                else:
                    st.write(recommendations)

                st.write("### 🧠 Multi-Agent Goal Negotiation")

                goal = row["GoalNegotiation"]

                goal_col1, goal_col2, goal_col3 = st.columns(3)

                goal_col1.metric(
                    "Current Steps",
                    f"{goal['CurrentSteps']}"
                )

                goal_col2.metric(
                    "Final Agreed Goal",
                    f"{goal['FinalGoal']}"
                )

                goal_col3.metric(
                    "Increase Percent",
                    f"{goal['IncreasePercent']}%"
                )

                goal_col4, goal_col5, goal_col6 = st.columns(3)

                goal_col4.metric(
                    "Risk Level",
                    goal["RiskLevel"]
                )

                goal_col5.metric(
                    "Agent Confidence",
                    f"{goal['Confidence']}%"
                )

                goal_col6.metric(
                    "Evaluation",
                    goal["Evaluation"]["Result"]
                )

                st.write(f"**Goal Difficulty:** {goal['Difficulty']}")
                st.write(f"**Final Plan:** {goal['Plan']}")

                st.write("**Tool Usage Result:**")
                st.write(
                    f"Benchmark Tool Agent found User "
                    f"{goal['Benchmark']['BestUserId']} "
                    f"as the best performer with "
                    f"{goal['Benchmark']['BenchmarkSteps']} average steps."
                )

                st.write("**Evaluation Reason:**")
                st.write(goal["Evaluation"]["Reason"])

                with st.expander("🤖 Show Multi-Agent Conversation"):
                    for log in goal["DebateLog"]:
                        st.write(log)

        best_user = find_best_user(results)

        st.subheader("🏆 Best Performing User")

        st.success(
            f"User {int(best_user['Id'])} is the most active user "
            f"with an average of "
            f"{best_user['VeryActiveMinutes']:.1f} very active "
            f"minutes per day."
        )

        best_col1, best_col2, best_col3 = st.columns(3)

        best_col1.metric(
            "Average Steps",
            f"{best_user['TotalSteps']:.0f}"
        )

        best_col2.metric(
            "Very Active Minutes",
            f"{best_user['VeryActiveMinutes']:.1f}"
        )

        best_col3.metric(
            "Estimated Protein",
            f"{best_user['ProteinGrams']:.1f} g"
        )

        st.subheader("Cluster Labels")

        for cluster_id, label in cluster_labels.items():
            st.write(f"**Cluster {cluster_id}:** {label}")

        st.subheader("Cluster Distribution")

        cluster_distribution = (
            results["ClusterLabel"]
            .value_counts()
            .rename_axis("Activity Category")
            .to_frame("Number of Users")
        )

        st.bar_chart(cluster_distribution)

        st.subheader("Protein and Activity Comparison")

        protein_chart_data = (
            results[
                ["VeryActiveMinutes", "ProteinGrams"]
            ]
            .sort_values("VeryActiveMinutes")
        )

        st.scatter_chart(
            protein_chart_data,
            x="VeryActiveMinutes",
            y="ProteinGrams"
        )

        st.caption(
            "ProteinGrams is a synthetic estimated feature and "
            "does not represent real measured protein consumption."
        )

    except KeyError as error:
        st.error(
            f"The uploaded CSV is missing a required column: {error}"
        )

    except Exception as error:
        st.error(f"An error occurred: {error}")

else:
    st.info("Upload the Fitbit daily activity CSV file to begin.")
