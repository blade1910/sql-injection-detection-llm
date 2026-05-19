import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from feature_extraction import extract_features

# ---------------- LOAD DATASETS ---------------- #

sql_df = pd.read_csv("data/processed/dataset.csv")

xss_df = pd.read_csv("data/processed/xss_dataset.csv")

# ---------------- STANDARDIZE COLUMN NAMES ---------------- #

# SQL dataset already has query + label

# XSS dataset has Payload column
xss_df = xss_df.rename(columns={
    "Payload": "query"
})

# All XSS rows are attacks
xss_df["label"] = 1

# Keep only needed columns
sql_df = sql_df[["query", "label"]]

xss_df = xss_df[["query", "label"]]

# ---------------- COMBINE DATASETS ---------------- #

df = pd.concat([sql_df, xss_df], ignore_index=True)

print("Total Samples:", len(df))

# ---------------- FEATURES & LABELS ---------------- #

X = df["query"].apply(extract_features).tolist()

y = df["label"]

# ---------------- TRAIN TEST SPLIT ---------------- #

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------- MODELS ---------------- #

models = {

    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Random Forest": RandomForestClassifier(random_state=42),

    "Naive Bayes": GaussianNB(),

    "SVM": SVC()
}

best_model = None
best_name = None
best_acc = 0

# ---------------- TRAIN & EVALUATE ---------------- #

for name, model in models.items():

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)

    print(f"\n=== {name} ===")

    print("Accuracy:", acc)

    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

    print("Classification Report:\n", classification_report(y_test, preds))

    if acc > best_acc:
        best_acc = acc
        best_model = model
        best_name = name

# ---------------- SAVE BEST MODEL ---------------- #

joblib.dump(best_model, "models/model.pkl")

print(f"\nBest Model: {best_name}")

print(f"Best Accuracy: {best_acc}")

print("Model saved to models/model.pkl")