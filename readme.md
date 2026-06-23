# Agentic AI Fitness Data Analyzer

## Overview

Agentic AI Fitness Data Analyzer is an intelligent fitness analytics system that processes Fitbit activity data and generates personalized fitness recommendations using machine learning and multi-agent reasoning.

The system combines user activity analysis, K-Means clustering, personalized recommendations, and Multi-Agent Goal Negotiation.

Unlike a traditional fitness dashboard, this project simulates collaboration between multiple AI agents to create realistic and explainable fitness goals for each user.

## Features

### Activity Analysis

The system analyzes:

- Daily steps
- Calories burned
- Very active minutes
- Fairly active minutes
- Lightly active minutes
- Sedentary minutes
- Estimated protein intake

### User Clustering

Users are grouped using K-Means clustering into:

- Highly Active User
- Moderately Active User
- Sedentary User

### Personalized Recommendations

The Recommendation Agent generates customized suggestions based on activity level, sedentary behavior, protein intake, and exercise intensity.

### Multi-Agent Goal Negotiation

The main innovation of this project is the Multi-Agent Goal Negotiation system.

Three agents collaborate:

#### Goal Setter Agent

Proposes a fitness goal based on the user's activity category.

#### Health Guardian Agent

Checks whether the proposed goal is realistic and safe.

#### Planning Agent

Creates a practical action plan for the user.

Example agent conversation:

```text
Goal Setter Agent:
I propose increasing daily steps by 30%.

Health Guardian Agent:
Sedentary time is high, so a 30% increase may be too difficult.

Goal Setter Agent:
I agree. A gradual goal is safer.

Planning Agent:
Aim for the final target and add short walking sessions.

Final Decision:
Target = 10300 steps/day
Risk = Medium
Confidence = 78%
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Streamlit
- Matplotlib

## Machine Learning Model

Algorithm:

```text
K-Means Clustering
```

Input features:

- TotalSteps
- Calories
- VeryActiveMinutes
- FairlyActiveMinutes
- LightlyActiveMinutes
- SedentaryMinutes
- ProteinGrams

## System Workflow

```text
Fitbit Dataset
       ↓
Feature Engineering
       ↓
K-Means Clustering
       ↓
Activity Classification
       ↓
Recommendation Agent
       ↓
Multi-Agent Goal Negotiation
       ↓
Personalized Fitness Plan
```

## Project Structure

```text
project folder
│
├── app.py
├── agent.py
├── analysis.py
├── README.md
└── data
    └── dailyActivity_merged.csv
```

## How to Run

Install required libraries:

```bash
pip install pandas numpy scikit-learn streamlit matplotlib
```

Run the Streamlit app:

```bash
python -m streamlit run app.py
```

For terminal analysis:

```bash
python analysis.py
```

## User Interface

The Streamlit dashboard provides:

- User analysis table
- Individual user analysis
- Personalized recommendations
- Best performing user section
- Multi-agent negotiation panel
- Agent conversation log
- Cluster distribution chart
- Protein and activity comparison chart

## Note About ProteinGrams

ProteinGrams is a synthetic estimated feature generated from activity and calorie patterns. It does not represent real measured protein consumption.

## Future Improvements

Possible future improvements include:

- Real Fitbit API integration
- Weekly progress tracking
- Goal achievement monitoring
- LLM-powered fitness coaching
- Predictive fitness analytics
- Mobile app deployment

## Conclusion

This project demonstrates how Agentic AI can be applied to fitness analytics by combining machine learning with multi-agent decision-making. The system does not only analyze user behavior; it also explains how multiple agents negotiate to generate realistic and personalized fitness goals.
