
import pandas as pd
import numpy as np
from pathlib import Path
from gensim.models import Word2Vec

# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

data_path = Path("./data/cleaned_dataset.csv")
model_dir = Path("./data/word2vec")
output_dir = Path("./data/word2vec")

# --------------------------------------------------
# 2. Load trained CBOW and Skip-gram models
# --------------------------------------------------

cbow_model = Word2Vec.load(
    str(model_dir / "cbow_model.model")
)

skipgram_model = Word2Vec.load(
    str(model_dir / "skipgram_model.model")
)

print("\n========== MODEL INSPECTION ==========")

for name, model in [
    ("CBOW", cbow_model),
    ("Skip-gram", skipgram_model)
]:
    print(f"\n{name} Model")
    print("Vocabulary Size:", len(model.wv))
    print("Vector Dimensions:", model.vector_size)
    print("Window Size:", model.window)
    print("Minimum Word Count:", model.min_count)
    print("Training Epochs:", model.epochs)

# --------------------------------------------------
# 3. Load cleaned movie review dataset
# --------------------------------------------------

df = pd.read_csv(data_path)

reviews = df["cleaned_review"].fillna("").astype(str)

print("\n========== DATASET INFORMATION ==========")
print("Total Reviews:", len(reviews))

# --------------------------------------------------
# 4. Function to generate review-level embeddings
# --------------------------------------------------

def generate_review_embeddings(reviews, model):

    review_vectors = []

    for review in reviews:

        words = review.split()

        # Get vectors for words present in vocabulary
        word_vectors = [
            model.wv[word]
            for word in words
            if word in model.wv
        ]

        # Average word vectors to represent the review
        if len(word_vectors) > 0:
            review_vector = np.mean(word_vectors, axis=0)
        else:
            review_vector = np.zeros(model.vector_size)

        review_vectors.append(review_vector)

    return np.array(review_vectors, dtype=np.float32)

# --------------------------------------------------
# 5. Generate CBOW review embeddings
# --------------------------------------------------

print("\nGenerating CBOW review embeddings...")

cbow_embeddings = generate_review_embeddings(
    reviews,
    cbow_model
)

np.save(
    output_dir / "cbow_embeddings.npy",
    cbow_embeddings
)

print("CBOW Embeddings Shape:", cbow_embeddings.shape)
print("CBOW Embeddings Saved Successfully!")

# --------------------------------------------------
# 6. Generate Skip-gram review embeddings
# --------------------------------------------------

print("\nGenerating Skip-gram review embeddings...")

skipgram_embeddings = generate_review_embeddings(
    reviews,
    skipgram_model
)

np.save(
    output_dir / "skipgram_embeddings.npy",
    skipgram_embeddings
)

print("Skip-gram Embeddings Shape:", skipgram_embeddings.shape)
print("Skip-gram Embeddings Saved Successfully!")

# --------------------------------------------------
# 7. Final verification
# --------------------------------------------------

print("\n========== FINAL VERIFICATION ==========")

print("CBOW:", cbow_embeddings.shape)
print("Skip-gram:", skipgram_embeddings.shape)

print("\nReview-level Word2Vec Embedding Generation Completed!")
