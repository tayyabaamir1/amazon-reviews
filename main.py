from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
import numpy as np
from math import sqrt
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt

# Load data
amazon = pd.read_csv(
    "amazon-data/Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv"
)

# Prepare features and target
X = amazon[["reviews.text", "reviews.title"]].copy()
y = amazon["reviews.rating"].copy()

# Combine text columns and vectorize
X["text"] = X["reviews.text"].fillna("") + " " + X["reviews.title"].fillna("")
tfidf = TfidfVectorizer()
X_text = tfidf.fit_transform(X["text"])

# Split into train and test sets, keeping track of indices
indices = X.index
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X_text, y, indices, test_size=0.2, random_state=42
)

# Train model
review_model = DecisionTreeClassifier(random_state=0)
review_model.fit(X_train, y_train)

# Predict on test set
predictions = review_model.predict(X_test)
# print('Num of total test datapoints:', len(predictions))

# Create a DataFrame for the test set with actual and predicted ratings
results = amazon.loc[idx_test, ["reviews.text", "reviews.title"]].copy()
results["actual_rating"] = y_test
results["predicted_rating"] = y_test
results["predicted_rating"] = predictions

results["mse"] = abs(results["actual_rating"] - results["predicted_rating"])
results["mse"] = results["mse"] ** 2
mse = sum(results["mse"])
mse = mse / len(results)
print("MSE: ", mse)
print("RMSE: ", sqrt(mse))

results.to_csv("amazon-data/results.csv")
results[results["actual_rating"] != results["predicted_rating"]].to_csv(
    "amazon-data/different.csv"
)
results[results["actual_rating"] == results["predicted_rating"]].to_csv(
    "amazon-data/same.csv"
)
with open("amazon-data/different.csv", "r") as file:
    different = len(file.readlines()) - 1
    # print('Different: ', different)
with open("amazon-data/same.csv", "r") as file:
    same = len(file.readlines()) - 1
    # print('Same: ', same)
print(f"Accuracy: {same / len(results)}")
