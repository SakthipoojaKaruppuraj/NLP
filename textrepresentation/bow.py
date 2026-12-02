
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

# 1. Load the cleaned dataset
df = pd.read_csv("./data/cleaned_dataset.csv")

# 2. Separate reviews and sentiment
reviews = df["cleaned_review"]
sentiment = df["sentiment"]

# 3. Initialize CountVectorizer
vectorizer = CountVectorizer()

# 4. Convert text into numerical features
X = vectorizer.fit_transform(reviews)

# 5. Get vocabulary
vocabulary = vectorizer.get_feature_names_out()

# 6. Display results
print("Total Reviews:", len(reviews))
print("Vocabulary Size:", len(vocabulary))
print("Feature Matrix Shape:", X.shape)

print("\nFirst 20 Vocabulary Words:")
print(vocabulary[:20])

print("\nFirst Review - Bag of Words Representation:")
print(X[0].toarray())

# 7. Save vocabulary
vocabulary_df = pd.DataFrame({"word": vocabulary})
vocabulary_df.to_csv("./data/bow_vocabulary.csv", index=False)

# 8. Save sparse feature matrix
from scipy.sparse import save_npz
save_npz("./data/bow_features.npz", X)

# 9. Save sentiment labels separately
sentiment.to_csv("./data/bow_sentiment.csv", index=False)

print("\nBag of Words Completed!")
print("Feature matrix saved as bow_features.npz")
print("Vocabulary saved as bow_vocabulary.csv")
print("Sentiment labels saved as bow_sentiment.csv")
