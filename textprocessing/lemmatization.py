
import pandas as pd
from nltk.stem import WordNetLemmatizer

# 1. Load POS-tagged dataset
df = pd.read_csv("./data/pos_tagged.csv")

# 2. Initialize lemmatizer
lemmatizer = WordNetLemmatizer()


# 3. Map NLTK POS tags to WordNet POS tags
def get_wordnet_pos(tag):

    if tag.startswith("J"):
        return "a"

    elif tag.startswith("V"):
        return "v"

    elif tag.startswith("N"):
        return "n"

    elif tag.startswith("R"):
        return "r"

    else:
        return None


# 4. Perform POS-based lemmatization
def lemmatize_review(review):

    lemmatized_words = []

    for item in str(review).split():

        if "/" not in item:
            continue

        # Separate word and POS tag
        word, tag = item.rsplit("/", 1)

        # Get WordNet POS
        wordnet_pos = get_wordnet_pos(tag)

        # Lemmatize using the correct POS
        if wordnet_pos:
            lemma = lemmatizer.lemmatize(
                word,
                pos=wordnet_pos
            )
        else:
            lemma = word

        lemmatized_words.append(lemma)

    return " ".join(lemmatized_words)


# 5. Apply lemmatization
df["cleaned_review"] = df["cleaned_review"].apply(
    lemmatize_review
)

# 6. Save lemmatized dataset
df[["cleaned_review", "sentiment"]].to_csv(
    "./data/lemmatized.csv",
    index=False
)

print("POS-based Lemmatization Completed!")
print("Dataset Shape:", df.shape)

print("\nFirst Lemmatized Review:")
print(df["cleaned_review"].iloc[0])

print("\nSaved: data/lemmatized.csv")
