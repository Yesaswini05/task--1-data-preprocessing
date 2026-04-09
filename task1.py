import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Load dataset from URL (no file issues)
df = pd.read_csv("https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv")

print("----- FIRST 5 ROWS -----")
print(df.head())

print("\n----- DATASET INFO -----")
print(df.info())

print("\n----- MISSING VALUES -----")
print(df.isnull().sum())

# -------------------------------
# Handling Missing Values
# -------------------------------
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Drop Cabin column (too many nulls)
df.drop('Cabin', axis=1, inplace=True)

# Drop remaining null values
df.dropna(inplace=True)

print("\n----- AFTER CLEANING -----")
print(df.isnull().sum())

# -------------------------------
# Encoding Categorical Data
# -------------------------------
le = LabelEncoder()

df['Sex'] = le.fit_transform(df['Sex'])
df['Embarked'] = le.fit_transform(df['Embarked'])

print("\n----- AFTER ENCODING -----")
print(df.head())

# -------------------------------
# Feature Scaling
# -------------------------------
scaler = StandardScaler()
df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

print("\n----- AFTER SCALING -----")
print(df.head())

# -------------------------------
# Outlier Detection (Boxplots)
# -------------------------------
plt.figure(figsize=(6, 4))
plt.boxplot(df['Age'])
plt.title("Boxplot of Age")
plt.show()

plt.figure(figsize=(6, 4))
plt.boxplot(df['Fare'])
plt.title("Boxplot of Fare")
plt.show()

# -------------------------------
# Outlier Removal (IQR Method)
# -------------------------------
for col in ['Age', 'Fare']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df = df[(df[col] >= lower) & (df[col] <= upper)]

print("\nFinal Shape after removing outliers:", df.shape)

# -------------------------------
# Save Cleaned Data
# -------------------------------
df.to_csv("cleaned_titanic.csv", index=False)

print("\n✅ Data Preprocessing Completed Successfully!")
print("📁 File saved as: cleaned_titanic.csv")
