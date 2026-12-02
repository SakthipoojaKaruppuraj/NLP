
import pandas as pd

# 1. Load the lemmatized dataset
df = pd.read_csv("./data/lemmatized.csv")

# 2. Display dataset information
print("Final Dataset Shape:", df.shape)

print("\nDataset Columns:")
print(df.columns.tolist())

# 3. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 4. Check duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

# 5. Check sentiment distribution
print("\nSentiment Distribution:")
print(df["sentiment"].value_counts())

# 6. Display sample reviews
print("\nSample Reviews:")
print(df.head())

# 7. Save the final cleaned dataset
df.to_csv("./data/cleaned_dataset.csv", index=False)

print("\nFinal Cleaned Dataset Saved Successfully!")
