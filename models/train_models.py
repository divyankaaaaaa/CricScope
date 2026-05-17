import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# Load processed dataset
df = pd.read_csv("processed_matches.csv")

# Remove missing values
df = df.dropna()

# Features
X = df[[
    'runs_left',
    'balls_left',
    'wickets_left',
    'current_run_rate',
    'required_run_rate'
]]

y = df['result']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Models
lr = LogisticRegression()

rf = RandomForestClassifier()

xgb = XGBClassifier()

# Train
lr.fit(X_train, y_train)
rf.fit(X_train, y_train)
xgb.fit(X_train, y_train)

# Predictions
lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)
xgb_pred = xgb.predict(X_test)

# Accuracy
print("Logistic Regression Accuracy:",
    accuracy_score(y_test, lr_pred))

print("Random Forest Accuracy:",
    accuracy_score(y_test, rf_pred))

print("XGBoost Accuracy:",
    accuracy_score(y_test, xgb_pred))

# Save best model
pickle.dump(
    xgb,
    open("models/best_model.pkl", "wb")
)

print("Best model saved successfully!")