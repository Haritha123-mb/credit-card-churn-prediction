# Credit Card Churn Prediction

## 1. Overview
An end-to-end machine learning project using **LightGBM** to predict the probability that a bank credit card customer will churn.  
Follows **CI/CD principles** and **modular coding**, with components for data ingestion, transformation, model training, and deployment via a **Flask API**.

---

## 2. Tools & Technologies
- **Python:** Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Optuna, LightGBM, SHAP, Flask  
- **Development:** Jupyter Notebook, Anaconda, VS Code, Git, GitHub  
- **Concepts:** Classification, feature engineering, hyperparameter tuning, Bayesian optimization, model deployment

---

## 3. Business Problem
A bank is experiencing high churn in its credit card services.  
The goal is to predict churn probabilities so the bank can target at-risk customers and improve retention, reducing **Customer Acquisition Cost (CAC)** and increasing **Customer Lifetime Value (CLV)**.

---

## 4. Solution Pipeline
Based on **CRISP-DM**:
1. Define problem  
2. Collect & explore data  
3. Feature engineering & preprocessing  
4. Model comparison & tuning  
5. Final evaluation & interpretation  
6. Deployment via API

---

## 5. Key Insights
- Churn rate ~16%.  
- Churners have lower credit limits, fewer transactions, and lower utilization ratios.  
- High inactivity (1–3 months) and frequent contact with the bank correlate with churn.  
- Customers with doctoral degrees have the highest churn rate.

---

## 6. Modeling
- **Preprocessing:**  
  - Linear models → one-hot encoding + scaling  
  - Tree models → ordinal/target encoding, no scaling  
- **Best Model:** LightGBM (ROC-AUC: 0.991, Recall: 0.892, Precision: 0.895)  
- **Feature Selection:** Recursive Feature Elimination (25 features kept)  
- **Tuning:** Bayesian optimization with class weighting  
- **Interpretability:** SHAP values confirmed EDA patterns

---

## 7. Financial Impact
Estimated **$171,477** gain through targeted retention strategies, factoring in retention costs, churn losses, and fees from retained customers.

---

## 8. Next Steps
- Deploy Flask API to **AWS Elastic Beanstalk** for production use.

---

## 9. Dataset
[Kaggle – Credit Card Customers Dataset](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers)
