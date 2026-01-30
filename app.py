import pandas as pd
import numpy as np
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(page_title="Wine Quality Prediction", layout="centered")

st.title("🍷 Wine Quality Prediction App")
st.write('Predict the quality of red wine using Machine Learning')

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("C:/Users/Mevish/Downloads/project2/Lab 22 winequality-red.csv")
    return df

df = load_data()

st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# -----------------------------
# Data Preparation
# -----------------------------
X = df.drop("quality", axis=1)
y = df["quality"].apply(lambda x: 1 if x > 5 else 0)  # 0 = Bad, 1 = Good

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Train Model
# -----------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
st.success(f"✅ Model Accuracy: {accuracy * 100:.2f}%")

# -----------------------------
# User Input Section
# -----------------------------
st.subheader("🧪 Enter Wine Chemical Properties")

def user_input():
    """Dynamically create sliders based on dataset columns"""
    input_dict = {}
    for col in X.columns:
        min_val = float(X[col].min())
        max_val = float(X[col].max())
        mean_val = float(X[col].mean())
        step = 0.01 if X[col].dtype != int else 1
        input_dict[col] = st.slider(col.title(), min_val, max_val, mean_val, step=step)

    # Convert to DataFrame with correct column names
    input_df = pd.DataFrame([input_dict])
    return input_df

input_data = user_input()

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔮 Predict Wine Quality"):
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("🍾 Good Quality Wine")
    else:
        st.error("❌ Bad Quality Wine")
