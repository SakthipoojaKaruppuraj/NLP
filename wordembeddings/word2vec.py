
import pandas as pd
from gensim.models import Word2Vec
from pathlib import Path

# 1. Load cleaned dataset
df = pd.read_csv("./data/cleaned_dataset.csv")

# 2. Extract reviews
reviews = df["cleaned_review"].fillna("")

# 3. Tokenize reviews
sentences = [review.split() for review in reviews]

# 4. Create output directory
output_dir = Path("./data/word2vec")
output_dir.mkdir(parents=True, exist_ok=True)

# 5. Train CBOW model
cbow_model = Word2Vec(
    sentences=sentences,
    vector_size=100,
    window=5,
    min_count=2,
    workers=4,
    sg=0,
    epochs=10
)

# 6. Train Skip-gram model
skipgram_model = Word2Vec(
    sentences=sentences,
    vector_size=100,
    window=5,
    min_count=2,
    workers=4,
    sg=1,
    epochs=10
)

# 7. Display model information
print("Word2Vec Implementation Completed!")

print("\nCBOW Model")
print("Vocabulary Size:", len(cbow_model.wv))
print("Vector Size:", cbow_model.vector_size)

print("\nSkip-gram Model")
print("Vocabulary Size:", len(skipgram_model.wv))
print("Vector Size:", skipgram_model.vector_size)

# 8. Find similar words
word = "excellent"

if word in cbow_model.wv:
    print("\nCBOW - Similar Words to", word)
    print(cbow_model.wv.most_similar(word, topn=5))

if word in skipgram_model.wv:
    print("\nSkip-gram - Similar Words to", word)
    print(skipgram_model.wv.most_similar(word, topn=5))

# 9. Save trained models
cbow_model.save(str(output_dir / "cbow_model.model"))
skipgram_model.save(str(output_dir / "skipgram_model.model"))

print("\nModels Saved Successfully!")
print("Location: data/word2vec/")
