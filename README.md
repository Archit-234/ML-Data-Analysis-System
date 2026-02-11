# ML-Data-Analysis-System
# ===============================
# MACHINE LEARNING DATA ANALYSIS SYSTEM
# ===============================

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -------------------------------
# 1. Load Dataset
# -------------------------------
# data = pd.read_csv("data.csv")   # Replace with your dataset

# Creating a sample DataFrame for demonstration since 'data.csv' was not found.
# Please replace this with your actual data loading method (e.g., pd.read_csv("your_data.csv"))
data = pd.DataFrame({
    'feature1': np.random.rand(100),
    'feature2': np.random.randint(0, 100, 100),
    'feature3': np.random.choice(['A', 'B', 'C'], 100),
    'target': np.random.randint(0, 2, 100)
})

print("Dataset Shape:", data.shape)
print(data.head())

# -------------------------------
# 2. Data Cleaning
# -------------------------------
print("\nMissing Values:")
print(data.isnull().sum())

# Fill missing values
data.fillna(data.mean(numeric_only=True), inplace=True)

# Encode categorical columns
encoder = LabelEncoder()
for col in data.select_dtypes(include="object").columns:
    data[col] = encoder.fit_transform(data[col])

# -------------------------------
# 3. Exploratory Data Analysis
# -------------------------------
print("\nData Description:")
print(data.describe())

data.hist(figsize=(10,8))
plt.show()

# -------------------------------
# 4. Feature Selection
# -------------------------------
X = data.iloc[:, :-1]  # Features
y = data.iloc[:, -1]   # Target column

# Feature scaling
scaler = StandardScaler()
X = scaler.fit_transform(X)

# -------------------------------
# 5. Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 6. Model Training
# -------------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# -------------------------------
# 7. Prediction
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# 8. Evaluation
# -------------------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
