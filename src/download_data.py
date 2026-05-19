import kagglehub

print("Downloading dataset...")

path = kagglehub.dataset_download("syedsaqlainhussain/sql-injection-dataset")

print("Dataset downloaded successfully!")
print("Path:", path)