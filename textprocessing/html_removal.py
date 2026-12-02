
import pandas as pd
import re

# 1. Load the original dataset
df = pd.read_csv("./data/IMDB Dataset.csv")

# 2. Function to remove HTML tags
def remove_html_tags(text):
    text = re.sub(r"<.*?>", " ", str(text))
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# 3. Create the cleaned dataset
cleaned_df = pd.DataFrame()

cleaned_df["cleaned_review"] = df["review"].apply(remove_html_tags)
cleaned_df["sentiment"] = df["sentiment"]

# 4. Display cleaned review
print("Cleaned Review:")
print(cleaned_df["cleaned_review"].iloc[0])

# 5. Check remaining HTML tags
html_count = cleaned_df["cleaned_review"].str.contains(
    r"<[^>]+>", regex=True
).sum()

print("\nRemaining HTML Tags:", html_count)

# 6. Save only cleaned data
cleaned_df.to_csv("./data/html_removed.csv", index=False)

print("\nHTML Removal Completed!")
print("\nDataset Shape:", cleaned_df.shape)
print("\nColumns:", cleaned_df.columns.tolist())
