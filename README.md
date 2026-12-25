# Customer Churn Prediction & Retention Insights
## Dashboard Preview

![Customer Churn Dashboard](customer-churn-dashboard.png)

## Project Overview
Customer churn is a major challenge for subscription-based businesses. This project uses Machine Learning to predict whether a customer is likely to leave a telecommunications service provider.

It also provides an interactive Streamlit dashboard to explore customer data, analyze churn patterns, compare ML models, and predict customer churn.

## Objectives
- Analyze customer churn patterns using Exploratory Data Analysis (EDA).
- Identify factors that influence customer churn.
- Build and evaluate Machine Learning classification models.
- Compare model performance using evaluation metrics.
- Develop an interactive dashboard for customer churn prediction.

## Technologies Used
- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model Saving:** Joblib
- **Dashboard:** Streamlit
- **Development Environment:** Jupyter Notebook

## Dataset
The project uses the IBM Telco Customer Churn dataset.

- Total records: 7,043
- Features after removing customer ID: 20 (including the target column)
- Target variable: `Churn`
- Classes: Yes (customer churned) and No (customer stayed)

## Project Workflow

1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis
4. Feature Engineering and Encoding
5. Model Training
6. Model Evaluation and Comparison
7. Model Saving
8. Streamlit Dashboard Development

## Key Findings
- Overall customer churn rate is approximately **26.54%**.
- Month-to-month contract customers have a higher churn rate (42.71%).
- Two-year contract customers have a lower churn rate (2.83%).
- Customers who churned had a median tenure of 10 months, compared with 38 months for retained customers.
- Churned customers had higher average monthly charges.

## Machine Learning Models

Two classification algorithms were implemented:

1. Logistic Regression
2. Random Forest Classifier

### Model Performance

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 80.55% | 77.00% |
| Precision (Churn = Yes) | 65.72% | 55.92% |
| Recall (Churn = Yes) | 55.88% | 63.10% |
| F1-Score (Churn = Yes) | 60.40% | 59.30% |

Logistic Regression achieved higher accuracy and F1-score, while Random Forest achieved higher recall for identifying customers likely to churn.

## Project Structure

```text
Customer-Churn-Prediction/
│
├── data/
│   ├── Telco-Customer-Churn.csv
│   ├── cleaned_customer_churn.csv
│   └── model_comparison.csv
│
├── models/
│   ├── logistic_regression.pkl
│   └── random_forest.pkl
│
├── notebooks/
│   ├── 01_Data_Analysis.ipynb
│   └── 02_Model_Building.ipynb
│
├── app.py
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/Hindu-Harshika-Appana/customer-churn-prediction.git
```

### 2. Navigate to the project folder

```bash
cd customer-churn-prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The dashboard will open in your web browser.

## Future Improvements
- Hyperparameter tuning to improve model performance.
- Feature importance analysis.
- Advanced customer segmentation.
- Improved churn prediction using additional ML algorithms.
- Deployment of the application online.

## Author
**Hindu Harshika Appana**

B.Tech – Data Science

GitHub: [Hindu-Harshika-Appana](https://github.com/Hindu-Harshika-Appana)

---

*This project was developed as a hands-on Machine Learning project to understand the complete workflow from data analysis to model deployment.*
