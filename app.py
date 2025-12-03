# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import joblib
import os

st.set_page_config(page_title="Ad Click Prediction", layout="centered")

@st.cache_data
def load_data(path="advertising.csv"):
    return pd.read_csv(path)

@st.cache_data
def train_model(df):
    # Keep only simple numeric features + Male
    feature_cols = ['Daily Time Spent on Site', 'Age', 'Area Income', 'Daily Internet Usage', 'Male']
    X = df[feature_cols].copy()
    y = df['Clicked on Ad']

    X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                        test_size=0.2,
                                                        random_state=42,
                                                        stratify=y)

    numeric_cols = ['Daily Time Spent on Site', 'Age', 'Area Income', 'Daily Internet Usage']
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric_cols)
    ], remainder='passthrough')  # 'Male' will pass through

    clf = Pipeline([
        ("pre", preprocessor),
        ("logreg", LogisticRegression(max_iter=1000))
    ])

    clf.fit(X_train, y_train)

    # Evaluate
    preds = clf.predict(X_test)
    proba = clf.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, proba)

    return clf, feature_cols, acc, auc

def predict_ui(clf, feature_cols):
    st.header("Predict whether this user will click the ad")

    # Reasonable ranges from dataset:
    # Daily Time Spent on Site: 32.6 — 91.43
    # Age: 19 — 61
    # Area Income: 13996.5 — 79484.8
    # Daily Internet Usage: 104.78 — 269.96
    # Male: 0 or 1

    time_spent = st.slider("Daily Time Spent on Site (minutes)", 30.0, 100.0, 65.0, step=0.1)
    age = st.slider("Age", 18, 80, 36)
    area_income = st.number_input("Area Income (annual)", min_value=0.0, max_value=200000.0, value=55000.0, step=100.0)
    internet_usage = st.slider("Daily Internet Usage (minutes)", 50.0, 300.0, 180.0, step=0.1)
    male = st.selectbox("Gender", options=[0,1], format_func=lambda x: "Male" if x==1 else "Female")

    input_df = pd.DataFrame([[
        time_spent, age, area_income, internet_usage, male
    ]], columns=feature_cols)

    if st.button("Predict"):
        proba = clf.predict_proba(input_df)[0,1]
        pred = clf.predict(input_df)[0]
        st.metric(label="Click probability", value=f"{proba*100:.2f}%")
        st.info("Prediction: **Clicked**" if pred==1 else "Prediction: **Not Clicked**")

        # Show probability breakdown
        st.subheader("Model probability distribution")
        st.write(pd.DataFrame({
            "Class": ["Not Clicked", "Clicked"],
            "Probability": [100*(1-proba), 100*proba]
        }).round(2))

def main():
    st.title("Advertising Click Prediction")
    st.write("Upload `advertising.csv` to the same folder or place it here and the app will train a model and let you query probabilities.")

    # Load data
    if not os.path.exists("advertising.csv"):
        st.error("advertising.csv not found in the current folder. Please place the CSV here and rerun.")
        st.stop()

    df = load_data("advertising.csv")
    st.sidebar.header("Dataset info")
    st.sidebar.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    if st.sidebar.checkbox("Show raw data (first 10 rows)"):
        st.write(df.head(10))

    # Train model (fast for 1000 rows)
    with st.spinner("Training model..."):
        clf, feature_cols, acc, auc = train_model(df)

    st.sidebar.success("Model trained")
    st.sidebar.write({"Accuracy (test)": f"{acc:.3f}", "ROC AUC (test)": f"{auc:.3f}"})

    # Prediction UI
    predict_ui(clf, feature_cols)

    # Show coefficients (approx feature importance for logistic regression)
    st.subheader("Model coefficients (approx. importance)")
    # Get feature names after scaling/passthrough
    # numeric order then Male
    coef = clf.named_steps['logreg'].coef_[0]
    feat_names = ['Daily Time Spent on Site', 'Age', 'Area Income', 'Daily Internet Usage', 'Male']
    coef_df = pd.DataFrame({"feature": feat_names, "coefficient": coef})
    coef_df['abs_coef'] = coef_df['coefficient'].abs()
    st.table(coef_df.sort_values('abs_coef', ascending=False).drop(columns='abs_coef').round(4))

    st.markdown("---")
    st.write("Tips to improve model: add `Ad Topic Line` text features (TF-IDF), encode `City`/`Country` smartly, try tree models (RandomForest/XGBoost) and tune hyperparameters.")

if __name__ == "__main__":
    main()
