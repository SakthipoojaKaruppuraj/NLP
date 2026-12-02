
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz
from pathlib import Path

# 1. Load cleaned dataset
df = pd.read_csv("./data/cleaned_dataset.csv")

# 2. Separate reviews and sentiment
reviews = df["cleaned_review"].fillna("")
sentiment = df["sentiment"]

# 3. Create output directory
output_dir = Path("./data/tfidf")
output_dir.mkdir(parents=True, exist_ok=True)

# 4. Initialize TF-IDF Vectorizer
vectorizer = TfidfVectorizer()

# 5. Convert reviews into TF-IDF features
X = vectorizer.fit_transform(reviews)

# 6. Get vocabulary
vocabulary = vectorizer.get_feature_names_out()

# 7. Display results
print("TF-IDF Implementation Completed!")

print("\nTotal Reviews:", len(reviews))
print("Vocabulary Size:", len(vocabulary))
print("Feature Matrix Shape:", X.shape)

print("\nFirst 20 Vocabulary Words:")
print(vocabulary[:20])

# 8. Display first review's TF-IDF scores
first_review_vector = X[0]

first_review_indices = first_review_vector.indices
first_review_scores = first_review_vector.data

print("\nFirst Review - TF-IDF Scores:")

for index, score in zip(first_review_indices, first_review_scores):
    print(vocabulary[index], ":", round(score, 4))

# 9. Save vocabulary
vocabulary_df = pd.DataFrame({
    "word": vocabulary
})

vocabulary_df.to_csv(
    output_dir / "tfidf_vocabulary.csv",
    index=False
)

# 10. Save sparse feature matrix
save_npz(
    output_dir / "tfidf_features.npz",
    X
)

# 11. Save sentiment labels
sentiment.to_csv(
    output_dir / "tfidf_sentiment.csv",
    index=False
)

print("\nOutput Files Saved Successfully!")
print("Location: data/tfidf/")
