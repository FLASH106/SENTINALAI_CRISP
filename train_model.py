
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("========== CRISP MODEL TRAINING ==========")

# 1. Load dataset
df = pd.read_csv(
    "data/traffic.csv",
    low_memory=False
)

# 2. Clean column names
df.columns = df.columns.str.strip()

# 3. Find target column
label_col = next(
    (c for c in df.columns if c.lower() == "label"),
    None
)

if label_col is None:
    raise ValueError("Label column not found!")

# 4. Clean labels
df[label_col] = df[label_col].astype(str).str.strip()

# 5. Convert labels into binary classes
y = (
    df[label_col].str.upper() != "BENIGN"
).astype(int)

# 6. Remove target and identifier columns
remove_columns = [
    label_col,
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp"
]

X = df.drop(
    columns=remove_columns,
    errors="ignore"
)

# 7. Keep numeric features only
X = X.select_dtypes(include=["number"])

# Replace infinity with missing values
X = X.replace([np.inf, -np.inf], np.nan)

# Remove completely empty columns
X = X.dropna(axis=1, how="all")

# Remove constant columns
X = X.loc[:, X.nunique(dropna=True) > 1]

# 8. Remove unusable rows
valid_rows = X.notna().any(axis=1)

X = X.loc[valid_rows].copy()
y = y.loc[valid_rows].copy()

if X.empty:
    raise ValueError("No usable numeric features found.")

if y.nunique() < 2:
    raise ValueError(
        "Dataset must contain both normal and attack records."
    )

# 9. Limit records per class for laptop performance
max_per_class = 30000

parts = []

for _, group in pd.concat(
    [X, y.rename("_target")],
    axis=1
).groupby("_target"):

    parts.append(
        group.sample(
            n=min(len(group), max_per_class),
            random_state=42
        )
    )

sampled = pd.concat(parts)

y = sampled.pop("_target").astype(int)
X = sampled

print("Dataset shape:", X.shape)
print("Class distribution:")
print(y.value_counts())

# 10. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 11. Create model pipeline
model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
    )
])

# 12. Train
print("\nTraining Random Forest...")

model.fit(X_train, y_train)

# 13. Predict
predictions = model.predict(X_test)

# 14. Evaluate
accuracy = accuracy_score(
    y_test,
    predictions
)

print("\nMODEL ACCURACY:")
print(accuracy)

print("\nCLASSIFICATION REPORT:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["Normal", "Attack"],
        zero_division=0
    )
)

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

# 15. Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    {
        "model": model,
        "features": list(X.columns)
    },
    "models/crisp_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/crisp_model.pkl")
