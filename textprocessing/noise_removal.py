
import pandas as pd
import re

# 1. Load the lowercase dataset
df = pd.read_csv("./data/lowercase_cleaned.csv")

# 2. Function to remove unwanted characters
def remove_noise(text):
    text = re.sub(r"[^a-zA-Z\s']", " ", str(text))
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# 3. Apply noise removal
df["cleaned_review"] = df["cleaned_review"].apply(remove_noise)

# 4. Display the processed review
print("Noise Removed Review:")
print(df["cleaned_review"].iloc[0])

# 5. Check for remaining unwanted characters
noise_count = df["cleaned_review"].str.contains(
    r"[^a-zA-Z\s']", regex=True
).sum()

print("\nReviews Containing Unwanted Characters:", noise_count)

# 6. Save the processed dataset
df.to_csv("./data/noise_removed.csv", index=False)

print("\nNoise Removal Completed!")
print("Dataset Shape:", df.shape)
print("Columns:", df.columns.tolist())
