
import pandas as pd
import nltk
from nltk import pos_tag
from pathlib import Path

# 1. Load the stopword-removed dataset
df = pd.read_csv("./data/stopwords_removed.csv")

# 2. Initialize output list
pos_tagged_reviews = []

# 3. Perform POS tagging for every review
for review in df["cleaned_review"]:

    # Convert review into tokens
    words = str(review).split()

    # Identify Part of Speech for each word
    tagged_words = pos_tag(words)

    # Store POS-tagged words
    pos_tagged_reviews.append(tagged_words)

# 4. Create a readable representation for inspection
df["cleaned_review"] = [
    " ".join([f"{word}/{tag}" for word, tag in review])
    for review in pos_tagged_reviews
]

# 5. Save POS-tagged dataset
Path("./data").mkdir(exist_ok=True)

df[["cleaned_review", "sentiment"]].to_csv(
    "./data/pos_tagged.csv",
    index=False
)

# 6. Display sample results
print("POS Tagging Completed!")

print("\nFirst Review - POS Tagged:")
print(df["cleaned_review"].iloc[0])

print("\nFirst 20 Word-POS Pairs:")
print(pos_tagged_reviews[0][:20])

print("\nDataset Shape:", df.shape)

print("\nSaved: data/pos_tagged.csv")
