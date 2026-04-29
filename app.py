import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# --- 1. PAGE SETUP ---
st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")
st.title("📉 Customer Churn Prediction App")
st.write("Adjust the customer parameters on the left to see the probability of churn.")

# --- 2. DATA & MODEL CACHING ---
# We cache these functions so the app doesn't retrain the model on every click
@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    df = pd.read_csv(url)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(inplace=True)
    return df

@st.cache_resource
def train_model(df):
    # Selecting the top 5 most impactful features for the Web UI
    features = ['tenure', 'MonthlyCharges', 'Contract', 'TechSupport', 'InternetService']
    X = df[features]
    y = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # Encode categorical variables
    X_encoded = pd.get_dummies(X, drop_first=True)
    
    # Train the model
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_encoded, y)
    
    return model, X_encoded.columns

# Load data and train model
with st.spinner("Loading data and training model..."):
    df = load_data()
    model, feature_columns = train_model(df)

# --- 3. SIDEBAR USER INPUTS ---
st.sidebar.header("Customer Profile")

# Create input fields matching our selected features
tenure = st.sidebar.slider("Tenure (Months)", min_value=0, max_value=72, value=12)
monthly_charges = st.sidebar.slider("Monthly Charges ($)", min_value=15.0, max_value=120.0, value=70.0)
contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
tech_support = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])
internet_service = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

# --- 4. PREDICTION LOGIC ---
# Create a dataframe from the user inputs
user_data = pd.DataFrame({
    'tenure': [tenure],
    'MonthlyCharges': [monthly_charges],
    'Contract': [contract],
    'TechSupport': [tech_support],
    'InternetService': [internet_service]
})

# One-hot encode the user input exactly like the training data
user_encoded = pd.get_dummies(user_data)

# Ensure the user data has the exact same columns as the training data (fill missing with 0)
user_encoded = user_encoded.reindex(columns=feature_columns, fill_value=0)

# Make prediction and get probability
prediction = model.predict(user_encoded)[0]
probability = model.predict_proba(user_encoded)[0][1] * 100

# --- 5. UI DISPLAY ---
st.subheader("Prediction Results")

# Display metrics
col1, col2 = st.columns(2)

with col1:
    if prediction == 1:
        st.error(f"⚠️ High Risk of Churn")
    else:
        st.success(f"✅ Customer is likely to stay")

with col2:
    st.metric(label="Churn Probability", value=f"{probability:.2f}%")

st.markdown("---")
st.write("### 💡 Business Context")
st.write("""
- **Month-to-Month contracts** usually drive the highest churn rates.
- **Higher Monthly Charges** without adequate **Tech Support** increase the likelihood of a customer leaving.
- Try adjusting the *Contract Type* to 'Two year' and see how the risk drops!
""")