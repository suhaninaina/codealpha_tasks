# Iris Flower Classification using CSV file

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("Iris.csv")

# Display first few rows
print("Dataset Preview:\n", df.head())

# Drop unnecessary columns (like Id if it exists)
if 'Id' in df.columns:
    df = df.drop(columns=['Id'])

# Separate features and target
X = df.drop('Species', axis=1)
y = df['Species']

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
