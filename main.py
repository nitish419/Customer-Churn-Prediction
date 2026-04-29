import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# 1. Setup Folders
os.makedirs("images", exist_ok=True)

print("Loading dataset...")
# 2. Dataset Loading (Public IBM Telco Dataset via GitHub raw link)
url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(url)

print("Preprocessing data...")
# 3. Preprocessing & Cleaning
# Convert TotalCharges to numeric, coercing errors to NaN, then drop NaNs
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)

# Drop Customer ID as it is useless for prediction
df.drop('customerID', axis=1, inplace=True)

# 4. Encoding
# Convert target variable to binary
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# One-hot encode the rest of the categorical variables
df_encoded = pd.get_dummies(df, drop_first=True)

# 5. Split Data
X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training Model...")
# 6. Model Training
rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_model.fit(X_train, y_train)

print("Evaluating Model...")
# 7. Evaluation & Prediction
y_pred = rf_model.predict(X_test)
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))

# 8. Visualization - Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Stayed', 'Churned'], yticklabels=['Stayed', 'Churned'])
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig('images/confusion_matrix.png')
plt.close()
print("Saved confusion_matrix.png")

# 9. Visualization - Feature Importance
plt.figure(figsize=(10, 8))
importances = rf_model.feature_importances_
indices = np.argsort(importances)[-10:] # Top 10 features
plt.barh(range(len(indices)), importances[indices], color='skyblue')
plt.yticks(range(len(indices)), [X.columns[i] for i in indices])
plt.title('Top 10 Feature Importances for Churn')
plt.xlabel('Relative Importance')
plt.savefig('images/feature_importance.png')
plt.close()
print("Saved feature_importance.png")
print("Project Execution Complete!")