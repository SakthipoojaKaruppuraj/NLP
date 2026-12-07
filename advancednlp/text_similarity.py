
import pandas as pd

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "data" / "cleaned_dataset.csv"

TFIDF_PATH = BASE_DIR / "data" / "tfidf" / "tfidf_features.npz"

OUTPUT_DIR = BASE_DIR / "data" / "advanced_nlp"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "text_similarity.csv"


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

print("\nLoading cleaned IMDb dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Total reviews:", len(df))


# --------------------------------------------------
# LOAD EXISTING TF-IDF MATRIX
# --------------------------------------------------

print("\nLoading existing TF-IDF matrix...")

X = load_npz(TFIDF_PATH)

print("TF-IDF matrix loaded successfully!")
print("Matrix shape:", X.shape)


if X.shape[0] != len(df):
    raise ValueError("TF-IDF matrix and dataset row counts do not match!")


# --------------------------------------------------
# SELECT REVIEW
# --------------------------------------------------

print("\nSelect a review to find similar reviews.")

review_id = int(input(
    f"Enter review ID (0 to {len(df) - 1}): "
))

if review_id < 0 or review_id >= len(df):
    raise ValueError("Invalid review ID!")


selected_review = df.iloc[review_id]["cleaned_review"]

print("\nSelected Review:")
print(selected_review)


# --------------------------------------------------
# CALCULATE COSINE SIMILARITY
# --------------------------------------------------

print("\nCalculating cosine similarity...")

selected_vector = X[review_id]

similarity_scores = cosine_similarity(
    selected_vector,
    X
).flatten()

# Exclude the selected review itself
similarity_scores[review_id] = -1

# Find top 5 most similar reviews
top_indices = similarity_scores.argsort()[-5:][::-1]


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

results = []

print("\nTop 5 Similar Reviews:\n")

for rank, index in enumerate(top_indices, start=1):

    similarity_score = similarity_scores[index]

    results.append({
        "selected_review_id": review_id,
        "similar_review_id": index,
        "rank": rank,
        "similarity_score": similarity_score,
        "sentiment": df.iloc[index]["sentiment"],
        "similar_review": df.iloc[index]["cleaned_review"]
    })

    print(f"\nRank: {rank}")
    print(f"Review ID: {index}")
    print(f"Similarity Score: {similarity_score:.4f}")
    print(f"Sentiment: {df.iloc[index]['sentiment']}")
    print("Review:", df.iloc[index]["cleaned_review"][:300])


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

result_df = pd.DataFrame(results)

result_df.to_csv(OUTPUT_PATH, index=False)

print("\nText Similarity Completed Successfully!")
print("\nResults saved at:")
print(OUTPUT_PATH)
