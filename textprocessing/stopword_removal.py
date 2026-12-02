
import pandas as pd
import nltk
from nltk.corpus import stopwords

# 1. Download English stopwords
nltk.download("stopwords")

# 2. Load the tokenized dataset
df = pd.read_csv("./data/tokenized.csv")

# 3. Get English stopwords
stop_words = set(stopwords.words("english"))

# 4. Preserve important negation words
negation_words = {"not", "no", "nor"}
stop_words = stop_words - negation_words

# 5. Remove stopwords from each review
def remove_stopwords(text):
    words = str(text).split()
    filtered_words = [word for word in words if word not in stop_words]
    return " ".join(filtered_words)

df["cleaned_review"] = df["cleaned_review"].apply(remove_stopwords)

# 6. Display processed review
print("Stopword Removed Review:")
print(df["cleaned_review"].iloc[0])

# 7. Save the processed dataset
df.to_csv("./data/stopwords_removed.csv", index=False)

print("\nStopword Removal Completed!")
print("Dataset Shape:", df.shape)
print("Columns:", df.columns.tolist())
