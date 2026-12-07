
import pandas as pd
import joblib

from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "cleaned_dataset.csv"

OUTPUT_DIR = BASE_DIR / "data" / "advanced_nlp"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULT_PATH = OUTPUT_DIR / "topic_modelling.csv"
TOPIC_PATH = OUTPUT_DIR / "topic_keywords.csv"

VECTORIZER_PATH = OUTPUT_DIR / "lda_vectorizer.pkl"
MODEL_PATH = OUTPUT_DIR / "lda_model.pkl"


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

print("\nLoading cleaned IMDb dataset...")

df = pd.read_csv(INPUT_PATH)

if "cleaned_review" not in df.columns:
    raise ValueError("cleaned_review column not found!")

if "sentiment" not in df.columns:
    raise ValueError("sentiment column not found!")

df["cleaned_review"] = df["cleaned_review"].fillna("")

print("Dataset loaded successfully!")
print("Total reviews:", len(df))


# --------------------------------------------------
# TEXT REPRESENTATION USING BOW
# --------------------------------------------------

print("\nConverting reviews into Bag of Words vectors...")

vectorizer = CountVectorizer(
    max_features=20000,
    min_df=10,
    max_df=0.95
)

X = vectorizer.fit_transform(df["cleaned_review"])

print("Bag of Words conversion completed!")
print("Document-Term Matrix shape:", X.shape)


# --------------------------------------------------
# INITIALIZE LDA MODEL
# --------------------------------------------------

print("\nInitializing LDA model...")

lda_model = LatentDirichletAllocation(
    n_components=5,
    max_iter=10,
    learning_method="online",
    batch_size=1024,
    random_state=42,
    n_jobs=-1
)

print("LDA model initialized!")


# --------------------------------------------------
# TRAIN LDA MODEL
# --------------------------------------------------

print("\nTraining LDA model...")

lda_model.fit(X)

print("LDA training completed!")


# --------------------------------------------------
# EXTRACT TOPIC KEYWORDS
# --------------------------------------------------

print("\nExtracting keywords from each topic...")

feature_names = vectorizer.get_feature_names_out()

topic_results = []

for topic_index, topic in enumerate(lda_model.components_):

    top_indices = topic.argsort()[-10:][::-1]

    keywords = [
        feature_names[index]
        for index in top_indices
    ]

    topic_results.append({
        "topic_id": topic_index + 1,
        "topic_keywords": ", ".join(keywords)
    })

    print(f"\nTopic {topic_index + 1}:")
    print(", ".join(keywords))


topic_df = pd.DataFrame(topic_results)

topic_df.to_csv(TOPIC_PATH, index=False)


# --------------------------------------------------
# ASSIGN TOPICS TO REVIEWS
# --------------------------------------------------

print("\nAssigning topics to reviews...")

topic_probabilities = lda_model.transform(X)

dominant_topics = topic_probabilities.argmax(axis=1)

result_df = pd.DataFrame({
    "review_id": df.index,
    "sentiment": df["sentiment"],
    "dominant_topic": dominant_topics + 1
})

for topic_index in range(5):
    result_df[f"topic_{topic_index + 1}_probability"] = (
        topic_probabilities[:, topic_index]
    )

result_df.to_csv(RESULT_PATH, index=False)


# --------------------------------------------------
# SAVE MODEL AND VECTORIZER
# --------------------------------------------------

print("\nSaving LDA model and vectorizer...")

joblib.dump(lda_model, MODEL_PATH)
joblib.dump(vectorizer, VECTORIZER_PATH)


# --------------------------------------------------
# FINAL OUTPUT
# --------------------------------------------------

print("\nTopic Modelling Completed Successfully!")

print("\nTopic Distribution:")
print(result_df["dominant_topic"].value_counts().sort_index())

print("\nSample Results:")
print(result_df.head(10).to_string(index=False))

print("\nSaved Files:")
print(RESULT_PATH)
print(TOPIC_PATH)
print(MODEL_PATH)
print(VECTORIZER_PATH)
