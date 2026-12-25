import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Dashboard title
st.title("📊 Customer Churn Prediction Dashboard")

st.write(
    "An interactive Machine Learning application "
    "to predict customer churn and understand customer behaviour."
)

# Load dataset
df = pd.read_csv("data/cleaned_customer_churn.csv")

# Load trained models
lr_model = joblib.load("models/logistic_regression.pkl")
rf_model = joblib.load("models/random_forest.pkl")

st.success("Dataset and Machine Learning models loaded successfully!")

# Dashboard metrics

st.header("📈 Customer Overview")

total_customers = len(df)

churned_customers = len(
    df[df["Churn"] == "Yes"]
)

churn_rate = (
    churned_customers / total_customers
) * 100

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Customers",
    total_customers
)

col2.metric(
    "Churned Customers",
    churned_customers
)

col3.metric(
    "Churn Rate",
    f"{churn_rate:.2f}%"
)

st.subheader("Customer Churn Distribution")

churn_counts = df["Churn"].value_counts()

st.bar_chart(churn_counts)

# Customer Churn Prediction

st.header("🔮 Predict Customer Churn")

st.write(
    "Enter customer details below to predict whether "
    "the customer is likely to churn."
)

# Select Machine Learning Model

model_choice = st.selectbox(
    "Choose Prediction Model",
    ["Logistic Regression", "Random Forest"]
)

if model_choice == "Logistic Regression":
    model = lr_model
else:
    model = rf_model


# Customer Input Form

with st.form("customer_form"):

    st.subheader("Customer Information")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        senior = st.selectbox(
            "Senior Citizen", [0, 1]
        )

        partner = st.selectbox(
            "Partner", ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents", ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (Months)", 0, 72, 12
        )

        phone = st.selectbox(
            "Phone Service", ["Yes", "No"]
        )

        multiple = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

    with col2:

        backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            max_value=200.0,
            value=70.0
        )

        total = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0
        )

    submit = st.form_submit_button(
        "Predict Customer Churn"
    )


# Prediction

if submit:

    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": device,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    prediction = model.predict(customer)[0]

    probabilities = model.predict_proba(customer)[0]

    churn_index = list(
        model.named_steps["classifier"].classes_
    ).index("Yes")

    churn_probability = probabilities[churn_index] * 100

    st.subheader("Prediction Result")

    if prediction == "Yes":
        st.error("⚠️ This customer is likely to churn!")
    else:
        st.success("✅ This customer is likely to stay!")

    st.metric(
        "Churn Probability",
        f"{churn_probability:.2f}%"
    )

    st.progress(int(round(churn_probability)))

# Business Insights

st.header("📊 Business Insights")

st.subheader("Churn Rate by Contract Type")

contract_churn = (
    df.groupby("Contract")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

st.bar_chart(contract_churn)

st.subheader("Model Performance Comparison")

comparison = pd.read_csv("data/model_comparison.csv")

st.dataframe(
    comparison.style.format({
        "Accuracy": "{:.2%}",
        "Precision": "{:.2%}",
        "Recall": "{:.2%}",
        "F1 Score": "{:.2%}"
    }),
    use_container_width=True
)