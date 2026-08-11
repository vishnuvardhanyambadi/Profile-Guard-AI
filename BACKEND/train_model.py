import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# =========================================================
# 1. FILE PATHS
# =========================================================

DATA_PATH = "data/profiles.csv"
MODEL_PATH = "model/model.pkl"


# =========================================================
# 2. LOAD DATASET
# =========================================================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset loaded successfully!")
print(f"Total profiles: {len(df)}")


# =========================================================
# 3. DEFINE FEATURES
# =========================================================

FEATURES = [
    "followers",
    "following",
    "posts",
    "account_age_days",
    "avg_likes",
    "avg_comments",
    "has_profile_picture",
    "has_bio",
    "has_external_link"
]

TARGET = "label"


# Check that all columns exist
missing_columns = [
    column
    for column in FEATURES + [TARGET]
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in profiles.csv: {missing_columns}"
    )


# =========================================================
# 4. PREPARE DATA
# =========================================================

X = df[FEATURES]
y = df[TARGET]


# =========================================================
# 5. TRAIN / TEST SPLIT
# =========================================================

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")


# =========================================================
# 6. CREATE RANDOM FOREST MODEL
# =========================================================

print("\nCreating Random Forest model...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    class_weight="balanced"
)


# =========================================================
# 7. TRAIN MODEL
# =========================================================

print("Training model...")

model.fit(X_train, y_train)

print("Model training completed!")


# =========================================================
# 8. MAKE PREDICTIONS
# =========================================================

predictions = model.predict(X_test)


# =========================================================
# 9. MODEL EVALUATION
# =========================================================

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\n===================================")
print("       MODEL EVALUATION")
print("===================================")

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        target_names=[
            "Genuine",
            "Fake"
        ],
        zero_division=0
    )
)


# =========================================================
# 10. FEATURE IMPORTANCE
# =========================================================

print("\n===================================")
print("       FEATURE IMPORTANCE")
print("===================================")

feature_importance = sorted(
    zip(
        FEATURES,
        model.feature_importances_
    ),
    key=lambda x: x[1],
    reverse=True
)

for feature, importance in feature_importance:

    print(
        f"{feature:25s} : "
        f"{importance:.4f}"
    )


# =========================================================
# 11. CREATE MODEL DIRECTORY
# =========================================================

os.makedirs(
    "model",
    exist_ok=True
)


# =========================================================
# 12. SAVE MODEL
# =========================================================

model_data = {
    "model": model,
    "features": FEATURES
}

joblib.dump(
    model_data,
    MODEL_PATH
)


print("\n===================================")
print("       TRAINING COMPLETE")
print("===================================")

print(
    f"Model saved successfully at:"
)

print(
    f"    {MODEL_PATH}"
)