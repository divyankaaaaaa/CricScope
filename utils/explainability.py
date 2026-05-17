import pandas as pd
import pickle
import shap
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("processed_matches.csv")

# Sample small data
df = df.sample(200, random_state=42)

# Features
X = df[
    [
        'runs_left',
        'balls_left',
        'wickets_left',
        'current_run_rate',
        'required_run_rate'
    ]
]

# Load model
model = pickle.load(
    open("models/best_model.pkl", "rb")
)

print("Model loaded!")

# SHAP explainer
explainer = shap.TreeExplainer(model)

print("Explainer ready!")

# SHAP values
shap_values = explainer.shap_values(X)

# For binary classification
if isinstance(shap_values, list):
    shap_values = shap_values[1]

print("SHAP values created!")

# Dark theme
plt.style.use("dark_background")

# Create plot
plt.figure(figsize=(12,7))

# SHAP summary bar plot
shap.summary_plot(
    shap_values,
    X,
    plot_type="bar",
    max_display=5,
    show=False,
    plot_size=(10,5)
)
plt.tight_layout(pad=2.0)
plt.subplots_adjust(bottom=0.18)

# Save image
plt.savefig(
    "shap_summary.png",
    bbox_inches='tight',
    facecolor="#0E1117"
)

print("SHAP summary plot saved successfully!")