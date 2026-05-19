import os
import joblib
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

feature_names = [
    "query_length",
    "single_quote_count",
    "double_quote_count",
    "special_char_count",
    "sql_keyword_count",
    "comment_symbol_present",
    "or_operator_present",
    "and_operator_present",
    "tautology_present",
    "union_present",
    "dangerous_keyword_present",
    "time_based_attack_present"
]

model = joblib.load("models/model.pkl")
importances = model.feature_importances_

for name, score in zip(feature_names, importances):
    print(f"{name}: {score:.4f}")
plt.figure(figsize=(10, 6))
plt.barh(feature_names, importances)
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Feature Importance - Random Forest")
plt.tight_layout()
plt.savefig("results/feature_importance_random_forest.png")
plt.show()