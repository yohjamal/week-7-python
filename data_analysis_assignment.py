# ===========================================
# Task 1: Load and Clean Dataset
# ===========================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# --- Load dataset ---pu
try:
    # Load Iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # pandas DataFrame version
    df['species'] = iris.target_names[iris.target]  # Add categorical column
    print("✅ Dataset loaded successfully.\n")
except Exception as e:
    print("❌ Error loading dataset:", e)

# --- Inspect first few rows ---
print("📌 First 5 rows of the dataset:")
print(df.head(), "\n")

# --- Check structure and missing values ---
print("📌 Dataset Info:")
print(df.info(), "\n")

print("📌 Missing values:")
print(df.isnull().sum(), "\n")

# --- Clean dataset (Iris has no missing values, but here’s the code) ---
df = df.dropna()   # or use df.fillna(value) to fill missing data

# ===========================================
# Task 2: Basic Data Analysis
# ===========================================

# --- Compute basic statistics ---
print("📌 Basic Statistics:")
print(df.describe(), "\n")

# --- Grouping example: Average petal length per species ---
grouped = df.groupby("species")["petal length (cm)"].mean()
print("📌 Average Petal Length per Species:")
print(grouped, "\n")

# --- Identify patterns ---
# Quick observation: Setosa petals are much shorter than Versicolor and Virginica

# ===========================================
# Task 3: Data Visualization
# ===========================================

# 1. Line Chart - simulate trend (using index as "time")
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
plt.title("Sepal Length Trend (Iris Dataset)")
plt.xlabel("Index (simulated time)")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart - Average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None, palette="muted")
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram - Distribution of sepal width
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=15, color="green", alpha=0.7, edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot - Sepal Length vs Petal Length
plt.figure(figsize=(8,5))
sns.scatterplot(
    x="sepal length (cm)",
    y="petal length (cm)",
    hue="species",
    data=df,
    palette="Set1"
)
plt.title("Sepal Length vs Petal Length (by Species)")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# ===========================================
# Insights
# ===========================================

"""
Key Findings:
- Setosa species has significantly smaller petal length compared to the other two.
- Sepal width distribution shows most values cluster between 2.5 and 3.5 cm.
- Sepal length tends to increase with petal length (positive correlation).
- Visual grouping in scatter plot shows Setosa is easily separable, 
  while Versicolor and Virginica overlap more.
"""
