
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# --------------------------------------------------
# 1. Define paths
# --------------------------------------------------

data_path = Path("./data/cleaned_dataset.csv")
output_dir = Path("./data/splits")
output_dir.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load dataset and sentiment labels
# --------------------------------------------------

df = pd.read_csv(data_path)

y = df["sentiment"].to_numpy()

print("Total Reviews:", len(y))
print("\nSentiment Distribution:")
print(pd.Series(y).value_counts())

# --------------------------------------------------
# 3. Load all embedding representations
# --------------------------------------------------

X_bert = np.load("./data/bert/bert_embeddings.npy")

X_cbow = np.load("./data/word2vec/cbow_embeddings.npy")

X_skipgram = np.load("./data/word2vec/skipgram_embeddings.npy")

# --------------------------------------------------
# 4. Validate embedding and label counts
# --------------------------------------------------

assert len(X_bert) == len(y), "BERT row count mismatch"
assert len(X_cbow) == len(y), "CBOW row count mismatch"
assert len(X_skipgram) == len(y), "Skip-gram row count mismatch"

print("\nAll embedding row counts match the labels.")

# --------------------------------------------------
# 5. Generate common train-test indices
# --------------------------------------------------

indices = np.arange(len(y))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# 6. Split sentiment labels
# --------------------------------------------------

y_train = y[train_indices]
y_test = y[test_indices]

# --------------------------------------------------
# 7. Split BERT embeddings
# --------------------------------------------------

X_bert_train = X_bert[train_indices]
X_bert_test = X_bert[test_indices]

# --------------------------------------------------
# 8. Split CBOW embeddings
# --------------------------------------------------

X_cbow_train = X_cbow[train_indices]
X_cbow_test = X_cbow[test_indices]

# --------------------------------------------------
# 9. Split Skip-gram embeddings
# --------------------------------------------------

X_skipgram_train = X_skipgram[train_indices]
X_skipgram_test = X_skipgram[test_indices]

# --------------------------------------------------
# 10. Save split datasets
# --------------------------------------------------

np.save(output_dir / "y_train.npy", y_train)
np.save(output_dir / "y_test.npy", y_test)

np.save(output_dir / "X_bert_train.npy", X_bert_train)
np.save(output_dir / "X_bert_test.npy", X_bert_test)

np.save(output_dir / "X_cbow_train.npy", X_cbow_train)
np.save(output_dir / "X_cbow_test.npy", X_cbow_test)

np.save(output_dir / "X_skipgram_train.npy", X_skipgram_train)
np.save(output_dir / "X_skipgram_test.npy", X_skipgram_test)

# Save indices for reproducibility
np.save(output_dir / "train_indices.npy", train_indices)
np.save(output_dir / "test_indices.npy", test_indices)

# --------------------------------------------------
# 11. Display final split information
# --------------------------------------------------

print("\n========== TRAIN-TEST SPLIT RESULTS ==========")

print("Training Reviews:", len(y_train))
print("Testing Reviews:", len(y_test))

print("\nBERT:")
print("Train:", X_bert_train.shape)
print("Test:", X_bert_test.shape)

print("\nCBOW:")
print("Train:", X_cbow_train.shape)
print("Test:", X_cbow_test.shape)

print("\nSkip-gram:")
print("Train:", X_skipgram_train.shape)
print("Test:", X_skipgram_test.shape)

print("\nTraining Sentiment Distribution:")
print(pd.Series(y_train).value_counts(normalize=True))

print("\nTesting Sentiment Distribution:")
print(pd.Series(y_test).value_counts(normalize=True))

print("\nTrain-test splitting completed successfully!")
