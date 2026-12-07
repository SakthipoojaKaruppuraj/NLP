
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.cluster import KMeans


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "data" / "cleaned_dataset.csv"
EMBEDDINGS_PATH = BASE_DIR / "data" / "bert" / "bert_embeddings.npy"

OUTPUT_DIR = BASE_DIR / "data" / "advanced_nlp"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULT_PATH = OUTPUT_DIR / "clustering.csv"
MODEL_PATH = OUTPUT_DIR / "kmeans_model.pkl"


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

print("\nLoading cleaned IMDb dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Total reviews:", len(df))


# --------------------------------------------------
# LOAD BERT EMBEDDINGS
# --------------------------------------------------

print("\nLoading existing BERT embeddings...")

X = np.load(EMBEDDINGS_PATH)

print("BERT embeddings loaded successfully!")
print("Embedding shape:", X.shape)


if X.shape[0] != len(df):
    raise ValueError("Embedding and dataset row counts do not match!")

if not np.isfinite(X).all():
    raise ValueError("Embeddings contain invalid numerical values!")


# --------------------------------------------------
# INITIALIZE K-MEANS
# --------------------------------------------------

print("\nInitializing K-Means...")

kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10,
    max_iter=300
)

print("K-Means initialized successfully!")


# --------------------------------------------------
# TRAIN K-MEANS
# --------------------------------------------------

print("\nTraining K-Means model...")

cluster_labels = kmeans.fit_predict(X)

print("K-Means training completed!")


# --------------------------------------------------
# CREATE CLUSTER RESULTS
# --------------------------------------------------

print("\nAssigning reviews to clusters...")

result_df = pd.DataFrame({
    "review_id": df.index,
    "sentiment": df["sentiment"],
    "cluster": cluster_labels + 1,
    "cleaned_review": df["cleaned_review"]
})


# --------------------------------------------------
# CLUSTER DISTRIBUTION
# --------------------------------------------------

print("\nCluster Distribution:")

cluster_distribution = (
    result_df["cluster"]
    .value_counts()
    .sort_index()
)

print(cluster_distribution)


# --------------------------------------------------
# REPRESENTATIVE REVIEWS
# --------------------------------------------------

print("\nRepresentative Reviews from Each Cluster:")

for cluster_id in sorted(result_df["cluster"].unique()):

    cluster_reviews = result_df[
        result_df["cluster"] == cluster_id
    ]

    print(f"\nCluster {cluster_id}")
    print("Total reviews:", len(cluster_reviews))

    # Find review closest to cluster centroid
    centroid = kmeans.cluster_centers_[cluster_id - 1]

    cluster_indices = cluster_reviews.index.to_numpy()

    distances = np.linalg.norm(
        X[cluster_indices] - centroid,
        axis=1
    )

    representative_index = cluster_indices[distances.argmin()]

    representative_review = result_df.loc[
        representative_index, "cleaned_review"
    ]

    print("Representative Review:")
    print(representative_review[:500])


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

print("\nSaving clustering results...")

result_df.to_csv(RESULT_PATH, index=False)


# --------------------------------------------------
# SAVE TRAINED MODEL
# --------------------------------------------------

joblib.dump(kmeans, MODEL_PATH)


# --------------------------------------------------
# FINAL OUTPUT
# --------------------------------------------------

print("\nClustering Completed Successfully!")

print("\nSaved Files:")
print(RESULT_PATH)
print(MODEL_PATH)
