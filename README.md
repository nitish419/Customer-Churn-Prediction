# 📉 Customer Churn Prediction Model

## 📌 Project Overview
This project predicts customer churn using a Machine Learning Random Forest Classifier. By analyzing customer demographics, account information, and service usage, the model identifies customers at high risk of leaving, allowing businesses to take proactive retention measures. 

## 🏢 Industry Relevance
Customer retention is a critical metric for SaaS, Telecom, and D2C brands. Predicting churn helps businesses reduce Customer Acquisition Costs (CAC) and increase Lifetime Value (LTV).

## 🛠️ Tech Stack
* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-learn (Random Forest)
* **Visualization:** Matplotlib, Seaborn

## 🚀 How to Run the Project
1. Clone the repository: `git clone <your-repo-link>`
2. Create a virtual environment and activate it.
3. Install dependencies: `pip install -r requirements.txt`
4. Run the script: `python main.py`

## 📊 Key Insights
* **Contract Type** is the strongest predictor of churn. Month-to-month customers are highly likely to leave.
* **Tenure** is negatively correlated with churn. The longer a customer stays, the less likely they are to churn.
* **Monthly Charges** also play a significant role; higher charges generally correlate with higher churn risk if perceived value is low.