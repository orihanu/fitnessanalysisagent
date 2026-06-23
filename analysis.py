import matplotlib.pyplot as plt
import pandas as pd
from agent import run_agent

df = pd.read_csv("data/dailyActivity_merged.csv")

results, cluster_labels = run_agent(df)

print("Cluster Labels:")
print(cluster_labels)

print("\nUser Results:")

for _, row in results.iterrows():
    print("\nUser ID:", int(row["Id"]))
    print("Cluster:", int(row["Cluster"]))
    print("Label:", row["ClusterLabel"])

    print("Average Steps:", round(row["TotalSteps"], 2))
    print("Average Calories:", round(row["Calories"], 2))

    print(
        "Average Very Active Minutes:",
        round(row["VeryActiveMinutes"], 2)
    )

    print(
        "Average Sedentary Minutes:",
        round(row["SedentaryMinutes"], 2)
    )

    print(
        "Average Protein:",
        round(row["ProteinGrams"], 2),
        "g"
    )

    print("Recommendations:")

    for recommendation in row["Recommendations"]:
        print("-", recommendation)

    goal = row["GoalNegotiation"]

    print("\nMulti-Agent Goal Negotiation:")
    print("Current Steps:", goal["CurrentSteps"])
    print("Final Goal:", goal["FinalGoal"])
    print("Increase Percent:", goal["IncreasePercent"], "%")
    print("Risk Level:", goal["RiskLevel"])
    print("Difficulty:", goal["Difficulty"])
    print("Confidence:", goal["Confidence"], "%")
    print("Plan:", goal["Plan"])

    print("\nTool Usage Result:")
    print(
        "Benchmark User:",
        goal["Benchmark"]["BestUserId"]
    )
    print(
        "Benchmark Steps:",
        goal["Benchmark"]["BenchmarkSteps"]
    )

    print("\nEvaluation:")
    print("Result:", goal["Evaluation"]["Result"])
    print("Reason:", goal["Evaluation"]["Reason"])

    print("\nAgent Conversation:")
    for log in goal["DebateLog"]:
        print("-", log)


plt.figure(figsize=(8, 5))

scatter = plt.scatter(
    results["TotalSteps"],
    results["Calories"],
    c=results["Cluster"]
)

plt.xlabel("Average Steps")
plt.ylabel("Average Calories")
plt.title("User Clusters")

plt.colorbar(
    scatter,
    label="Cluster"
)

plt.tight_layout()
plt.show()
