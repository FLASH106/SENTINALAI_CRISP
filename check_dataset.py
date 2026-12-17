
import pandas as pd
import optparse

# Load dataset
df = pd.read_csv(
    "data/traffic.csv",
    low_memory=False
)


# Display first five records
print("\nFIRST FIVE RECORDS")
print(df.head())

# Dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# Column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Display attack categories
print("\nATTACK CATEGORIES")

label_col = next(
    (c for c in df.columns if c.strip().lower() == "label"),
    None
)

if label_col:
    print(df[label_col].value_counts())
else:
    print("Label column not found!")
