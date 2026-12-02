
import pandas as pd

# 1. Load the HTML removed dataset
df = pd.read_csv("./data/html_removed.csv")

# 2. Convert reviews to lowercase
df["cleaned_review"] = df["cleaned_review"].str.lower()

# 3. Display the processed review
print("Lowercase Review:")
print(df["cleaned_review"].iloc[0])

# 4. Check for remaining uppercase letters
uppercase_count = df["cleaned_review"].str.contains(
    r"[A-Z]", regex=True
).sum()

print("\nReviews Containing Uppercase Letters:", uppercase_count)

# 5. Save the processed dataset
df.to_csv("./data/lowercase_cleaned.csv", index=False)

print("\nLowercasing Completed!")
print("Dataset Shape:", df.shape)
