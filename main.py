from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error, r2_score
import pandas as pd
import numpy as np
from math import sqrt
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt

# --- Load and prepare data ---
st.title("Amazon Reviews Sentiment Analysis")


@st.cache_data
def load_data():
    df = pd.read_csv(
        "amazon-data/Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv"
    )
    df["text"] = df["reviews.text"].fillna("") + " " + df["reviews.title"].fillna("")
    return df


amazon = load_data()

# Generate random seeds
split_seed = np.random.randint(0, 10000)
tree_seed = np.random.randint(0, 10000)

# Features and target
X_text = TfidfVectorizer().fit_transform(amazon["text"])
y = amazon["reviews.rating"]

# Split data
indices = amazon.index
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X_text, y, indices, test_size=0.2, random_state=split_seed
)

# Train model
model = DecisionTreeClassifier(random_state=tree_seed)
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluation metrics
mse = np.mean((y_test - predictions) ** 2)
rmse = sqrt(mse)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
accuracy = np.mean(y_test == predictions)

# Build results DataFrame
results = amazon.loc[idx_test, ["reviews.text", "reviews.title"]].copy()
results["actual_rating"] = y_test
results["predicted_rating"] = predictions

# --- Display in Streamlit ---
st.subheader("Sample Predictions")
st.dataframe(results.head(10))

st.subheader("Model Configuration")
st.metric("Train/Test Split Seed", split_seed)
st.metric("Decision Tree Seed", tree_seed)

st.subheader("Performance Metrics")
col1, col2 = st.columns(2)
with col1:
    st.metric("MSE", f"{mse:.3f}")
    st.metric("MAE", f"{mae:.3f}")
with col2:
    st.metric("RMSE", f"{rmse:.3f}")
    st.metric("R² Score", f"{r2:.3f}")

st.metric("Exact Match Accuracy", f"{accuracy:.2%}")

st.subheader("Actual vs Predicted Ratings")
col1, col2 = st.columns(2)
with col1:
    st.metric("Number of Exact Matches", (y_test == predictions).sum())
with col2:
    st.metric("Number of Incorrect Matches", (y_test != predictions).sum())

# --- Visualisation ---
fig3, ax3 = plt.subplots(figsize=(6, 4))
sns.regplot(x=y_test, y=predictions, ax=ax3, scatter_kws={"alpha": 0.4})
ax3.set_xlabel("Actual Rating")
ax3.set_ylabel("Predicted Rating")
ax3.set_title("Actual vs Predicted with Regression Line")
st.pyplot(fig3)
