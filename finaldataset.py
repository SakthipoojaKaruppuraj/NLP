
import pandas as pd

# 1. Load lemmatized dataset
df = pd.read_csv("./data/lemmatized.csv")

# 2. Select required columns
final_df = df[["cleaned_review", "sentiment"]].copy()

# 3. Handle missing values
final_df["cleaned_review"] = final_df["cleaned_review"].fillna("")
final_df["sentiment"] = final_df["sentiment"].fillna("")

# 4. Check dataset information
print("Final Dataset Shape:", final_df.shape)

print("\nDataset Columns:")
print(final_df.columns.tolist())

print("\nMissing Values:")
print(final_df.isnull().sum())

print("\nDuplicate Records:", final_df.duplicated().sum())

print("\nSentiment Distribution:")
print(final_df["sentiment"].value_counts())

# 5. Save final cleaned dataset
final_df.to_csv("./data/cleaned_dataset.csv", index=False)

print("\nFinal Cleaned Dataset Saved Successfully!")
