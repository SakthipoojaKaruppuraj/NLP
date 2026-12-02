
import pandas as pd
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

# 1. Load the stopword-removed dataset
df = pd.read_csv("./data/stopwords_removed.csv")

# 2. Initialize lemmatizer
lemmatizer = WordNetLemmatizer()

# 3. Lemmatize each review
def lemmatize_review(text):
    words = str(text).split()
    lemmatized_words = [lemmatizer.lemmatize(word, pos=wordnet.NOUN) for word in words]
    return " ".join(lemmatized_words)

# 4. Apply lemmatization
df["cleaned_review"] = df["cleaned_review"].apply(lemmatize_review)

# 5. Display processed review
print("Lemmatized Review:")
print(df["cleaned_review"].iloc[0])

# 6. Save the processed dataset
df.to_csv("./data/lemmatized.csv", index=False)

print("\nLemmatization Completed!")
print("Dataset Shape:", df.shape)
print("Columns:", df.columns.tolist())
