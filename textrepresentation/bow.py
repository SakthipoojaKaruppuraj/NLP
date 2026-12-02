
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from scipy.sparse import save_npz
from pathlib import Path

# 1. Load final cleaned dataset
df = pd.read_csv("./data/cleaned_dataset.csv")

# 2. Separate reviews and sentiment
reviews = df["cleaned_review"].fillna("")
sentiment = df["sentiment"]

# 3. Create output directory
output_dir = Path("./data/bow")
output_dir.mkdir(parents=True, exist_ok=True)

# 4. Initialize CountVectorizer
vectorizer = CountVectorizer()

# 5. Convert reviews into Bag of Words vectors
X = vectorizer.fit_transform(reviews)

# 6. Get vocabulary
vocabulary = vectorizer.get_feature_names_out()

# 7. Display words and their frequencies in the first review
first_review_vector = X[0]

first_review_indices = first_review_vector.indices
first_review_counts = first_review_vector.data

print("\nFirst Review - Word Frequencies:")

for index, count in zip(first_review_indices, first_review_counts):
    print(vocabulary[index], ":", count)



# 7. Display results
print("Bag of Words Completed!")

print("\nTotal Reviews:", len(reviews))
print("Vocabulary Size:", len(vocabulary))
print("Feature Matrix Shape:", X.shape)

print("\nFirst 20 Vocabulary Words:")
print(vocabulary[:20])

print("\nFirst Review - Bag of Words:")
print(X[0].toarray())

# 8. Save vocabulary
vocabulary_df = pd.DataFrame({
    "word": vocabulary
})

vocabulary_df.to_csv(
    output_dir / "bow_vocabulary.csv",
    index=False
)

# 9. Save sparse feature matrix
save_npz(
    output_dir / "bow_features.npz",
    X
)

# 10. Save sentiment labels
sentiment.to_csv(
    output_dir / "bow_sentiment.csv",
    index=False
)

print("\nOutput Files Saved Successfully!")
print("Location: data/bow/")
