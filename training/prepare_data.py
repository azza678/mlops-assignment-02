from pathlib import Path
import pandas as pd
from sklearn.datasets import load_breast_cancer


# Load breast cancer dataset
dataset = load_breast_cancer(as_frame=True)

# Get 30 feature columns
df = dataset.data.copy()

# Add target column
df["target"] = dataset.target

# Save CSV file
output_path = Path("data/raw/breast_cancer.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

# Check dataset
feature_count = df.shape[1] - 1
null_count = df.isnull().sum().sum()

print("Dataset successfully created!")
print("Total Rows:", len(df))
print("Feature Columns:", feature_count)
print("Target Column: target")
print("Null Values:", null_count)

# Verify requirements
assert feature_count == 30, "Feature count must be 30"
assert null_count == 0, "Dataset must not contain null values"

print("All checks passed!")