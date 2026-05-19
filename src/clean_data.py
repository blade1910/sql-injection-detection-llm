import pandas as pd

# Load raw dataset
df = pd.read_csv("data/raw/dataset.csv")

print("Original columns:", df.columns)
print("Original shape:", df.shape)

# Merge broken label columns into one
label_cols = ["Label", "Unnamed: 2", "Unnamed: 3"]

def get_label(row):
    for col in label_cols:
        value = row.get(col)
        if pd.notna(value):
            value = str(value).strip()
            if value in ["0", "1"]:
                return int(value)
    return None

df["final_label"] = df.apply(get_label, axis=1)

# Keep only needed columns
df = df[["Sentence", "final_label"]].copy()

# Rename columns
df.columns = ["query", "label"]

# Drop missing rows
df = df.dropna()

# Clean text
df["query"] = df["query"].astype(str).str.lower().str.strip()

# Keep only binary labels
df = df[df["label"].isin([0, 1])]

# 🔥 IMPORTANT FIX (add this line)
df["label"] = df["label"].astype(int)

print("Cleaned shape:", df.shape)
print(df.head())

# Save processed dataset
df.to_csv("data/processed/dataset.csv", index=False)

print("\nClean dataset saved to data/processed/dataset.csv")