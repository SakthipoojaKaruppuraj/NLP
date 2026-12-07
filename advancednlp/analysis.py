
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# =====================================================
# 1. PATH CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "advanced_nlp"
DATA_DIR.mkdir(parents=True, exist_ok=True)

BERT_DIR = BASE_DIR / "data" / "bert"


def load_csv(filename):
    file_path = DATA_DIR / filename

    if not file_path.exists():
        print(f"\nWARNING: {filename} not found!")
        return None

    return pd.read_csv(file_path)


def load_pickle(filename):
    file_path = DATA_DIR / filename

    if not file_path.exists():
        print(f"\nWARNING: {filename} not found!")
        return None

    return joblib.load(file_path)


# =====================================================
# 2. K-MEANS CLUSTER ANALYSIS
# =====================================================

def analyze_clustering():

    print("\n" + "=" * 60)
    print("          K-MEANS CLUSTER ANALYSIS")
    print("=" * 60)

    df = load_csv("clustering.csv")

    if df is None:
        return

    print("\nTotal reviews:", len(df))

    print("\n--- Cluster Distribution ---")

    cluster_counts = df["cluster"].value_counts().sort_index()

    cluster_distribution = pd.DataFrame({
        "cluster": cluster_counts.index,
        "review_count": cluster_counts.values,
        "percentage": (
            cluster_counts.values / len(df) * 100
        ).round(2)
    })

    print(cluster_distribution.to_string(index=False))

    cluster_distribution.to_csv(
        DATA_DIR / "cluster_distribution.csv",
        index=False
    )

    print("\n--- Cluster-wise Sentiment Count ---")

    sentiment_counts = pd.crosstab(
        df["cluster"],
        df["sentiment"]
    )

    print(sentiment_counts)

    sentiment_counts.to_csv(
        DATA_DIR / "cluster_sentiment_counts.csv"
    )

    print("\n--- Cluster-wise Sentiment Percentage ---")

    sentiment_percentage = pd.crosstab(
        df["cluster"],
        df["sentiment"],
        normalize="index"
    ) * 100

    print(sentiment_percentage.round(2))

    sentiment_percentage.to_csv(
        DATA_DIR / "cluster_sentiment_percentage.csv"
    )

    print("\n--- Sample Reviews from Each Cluster ---")

    sample_reviews = (
        df.groupby("cluster", group_keys=False)
        .head(3)
        [["cluster", "review_id", "sentiment", "cleaned_review"]]
    )

    for cluster in sorted(df["cluster"].unique()):

        print(f"\nCLUSTER {cluster}")

        cluster_reviews = sample_reviews[
            sample_reviews["cluster"] == cluster
        ]

        for _, row in cluster_reviews.iterrows():

            print("\nReview ID:", row["review_id"])
            print("Sentiment:", row["sentiment"])
            print("Review:", str(row["cleaned_review"])[:400])
            print("-" * 50)

    sample_reviews.to_csv(
        DATA_DIR / "cluster_sample_reviews.csv",
        index=False
    )

    print("\nK-Means analysis completed!")


# =====================================================
# 3. LDA TOPIC MODELLING ANALYSIS
# =====================================================

def analyze_topic_modelling():

    print("\n" + "=" * 60)
    print("          LDA TOPIC MODELLING ANALYSIS")
    print("=" * 60)

    df = load_csv("topic_modelling.csv")

    if df is None:
        return

    print("\nTotal reviews:", len(df))

    print("\n--- Dominant Topic Distribution ---")

    topic_counts = (
        df["dominant_topic"]
        .value_counts()
        .sort_index()
    )

    topic_distribution = pd.DataFrame({
        "topic": topic_counts.index,
        "review_count": topic_counts.values,
        "percentage": (
            topic_counts.values / len(df) * 100
        ).round(2)
    })

    print(topic_distribution.to_string(index=False))

    topic_distribution.to_csv(
        DATA_DIR / "topic_distribution.csv",
        index=False
    )

    print("\n--- Average Topic Probabilities ---")

    probability_columns = [
        col for col in df.columns
        if col.startswith("topic_")
        and col.endswith("_probability")
    ]

    if probability_columns:

        average_probabilities = (
            df[probability_columns]
            .mean()
            .to_frame(name="average_probability")
        )

        print(average_probabilities)

        average_probabilities.to_csv(
            DATA_DIR / "average_topic_probabilities.csv"
        )

    print("\n--- Topic Keywords ---")

    keywords_df = load_csv("topic_keywords.csv")

    if keywords_df is not None:
        print(keywords_df.to_string(index=False))

    print("\nLDA analysis completed!")


# =====================================================
# 4. YAKE KEYWORD EXTRACTION ANALYSIS
# =====================================================

def analyze_keyword_extraction():

    print("\n" + "=" * 60)
    print("          YAKE KEYWORD EXTRACTION ANALYSIS")
    print("=" * 60)

    df = load_csv("keyword_extraction.csv")

    if df is None:
        return

    print("\nTotal extracted keywords:", len(df))

    keyword_column = "keyword"
    score_column = "yake_score"

    if keyword_column not in df.columns:
        print("\nKeyword column not found!")
        return

    print("\n--- Top 20 Frequently Extracted Keywords ---")

    keyword_frequency = (
        df[keyword_column]
        .value_counts()
        .head(20)
        .reset_index()
    )

    keyword_frequency.columns = ["keyword", "frequency"]

    print(keyword_frequency.to_string(index=False))

    keyword_frequency.to_csv(
        DATA_DIR / "top_keyword_frequency.csv",
        index=False
    )

    if score_column in df.columns:

        df[score_column] = pd.to_numeric(
            df[score_column],
            errors="coerce"
        )

        print("\n--- YAKE Score Statistics ---")
        print(df[score_column].describe())

        keyword_scores = (
            df.groupby(keyword_column)[score_column]
            .mean()
            .sort_values()
            .head(20)
            .reset_index()
        )

        print("\n--- Lowest Average YAKE Scores ---")
        print(keyword_scores.to_string(index=False))

        keyword_scores.to_csv(
            DATA_DIR / "top_keywords_by_score.csv",
            index=False
        )

    print("\nYAKE analysis completed!")


# =====================================================
# 5. COSINE SIMILARITY ANALYSIS
# =====================================================

def analyze_text_similarity():

    print("\n" + "=" * 60)
    print("          COSINE SIMILARITY ANALYSIS")
    print("=" * 60)

    df = load_csv("text_similarity.csv")

    if df is None:
        return

    print("\nTotal similar reviews retrieved:", len(df))

    print("\n--- Selected Review ---")

    if "selected_review_id" in df.columns:
        print(df["selected_review_id"].iloc[0])

    print("\n--- Similar Reviews ---")

    display_columns = [
        col for col in [
            "rank",
            "similar_review_id",
            "similarity_score",
            "sentiment"
        ]
        if col in df.columns
    ]

    print(df[display_columns].to_string(index=False))

    if "similarity_score" in df.columns:

        print("\n--- Similarity Score Statistics ---")
        print(df["similarity_score"].describe())

    if "similar_review" in df.columns:

        print("\n--- Retrieved Review Texts ---")

        for _, row in df.iterrows():

            print("\nReview ID:", row["similar_review_id"])
            print("Similarity:", row["similarity_score"])
            print("Sentiment:", row["sentiment"])
            print("Review:", str(row["similar_review"])[:400])
            print("-" * 50)

    print("\nText Similarity analysis completed!")


# =====================================================
# 6. K-MEANS MODEL EVALUATION
# =====================================================


def evaluate_clustering():

    from sklearn.metrics import silhouette_score
    import numpy as np
    import pandas as pd
    import os

    print("\n" + "=" * 60)
    print("          K-MEANS MODEL EVALUATION")
    print("=" * 60)

    # Load existing BERT embeddings
    print("\nLoading BERT embeddings...")

    X = np.load("data/bert/bert_embeddings.npy")

    # Load existing cluster labels
    print("Loading cluster labels...")

    df = load_csv("clustering.csv")
    labels = df["cluster"].values

    # Validate data alignment
    if len(X) != len(labels):
        raise ValueError(
            "Mismatch between BERT embeddings and cluster labels!"
        )

    if not np.isfinite(X).all():
        raise ValueError("BERT embeddings contain invalid values!")

    if len(np.unique(labels)) < 2:
        raise ValueError("At least 2 clusters are required!")

    print(f"\nTotal reviews: {len(X)}")
    print(f"Total clusters: {len(np.unique(labels))}")

    # Calculate Silhouette Score
    print("\nCalculating Silhouette Score...")

    score = silhouette_score(
        X,
        labels,
        sample_size=min(5000, len(X)),
        random_state=42
    )

    print(f"\nSilhouette Score: {score:.4f}")

    # Interpret the result
    if score >= 0.7:
        interpretation = "Strong cluster separation"
    elif score >= 0.5:
        interpretation = "Reasonable cluster separation"
    elif score >= 0.25:
        interpretation = "Weak cluster separation"
    elif score >= 0:
        interpretation = "Clusters have significant overlap"
    else:
        interpretation = "Poor clustering structure"

    print(f"Interpretation: {interpretation}")

    # Save evaluation result
    result = pd.DataFrame({
        "metric": ["Silhouette Score"],
        "value": [score],
        "interpretation": [interpretation]
    })

    os.makedirs("data/advanced_nlp", exist_ok=True)

    result.to_csv(
        "data/advanced_nlp/kmeans_evaluation.csv",
        index=False
    )

    print("\nK-Means evaluation completed!")
    print("Evaluation result saved successfully!")


# =====================================================
# 7. LDA TOPIC COHERENCE EVALUATION
# =====================================================

def evaluate_topic_modelling():

    print("\n" + "=" * 60)
    print("          LDA TOPIC COHERENCE EVALUATION")
    print("=" * 60)

    try:
        from gensim.corpora import Dictionary
        from gensim.models import CoherenceModel

    except ImportError:
        print("\nGensim is not installed!")
        print("Run: pip install gensim")
        return

    lda_model = load_pickle("lda_model.pkl")
    vectorizer = load_pickle("lda_vectorizer.pkl")

    if lda_model is None or vectorizer is None:
        return

    cleaned_df = load_csv("../cleaned_dataset.csv")

    if cleaned_df is None:
        return

    print("\nPreparing review texts...")

    texts = (
        cleaned_df["cleaned_review"]
        .fillna("")
        .astype(str)
        .apply(str.split)
        .tolist()
    )

    dictionary = Dictionary(texts)

    feature_names = vectorizer.get_feature_names_out()

    topics = []

    for topic_weights in lda_model.components_:

        top_indices = topic_weights.argsort()[-10:][::-1]

        topic_words = [
            feature_names[index]
            for index in top_indices
        ]

        topics.append(topic_words)

    print("\nCalculating C_V Topic Coherence...")

    coherence_model = CoherenceModel(
        topics=topics,
        texts=texts,
        dictionary=dictionary,
        coherence="c_v",
        processes=1
    )

    overall_score = coherence_model.get_coherence()

    topic_scores = coherence_model.get_coherence_per_topic()

    print("\n--- Overall Topic Coherence ---")
    print(f"C_V Score: {overall_score:.4f}")

    print("\n--- Individual Topic Coherence ---")

    for index, score in enumerate(topic_scores, start=1):
        print(f"Topic {index}: {score:.4f}")

    evaluation = pd.DataFrame({
        "topic": range(1, len(topic_scores) + 1),
        "coherence_score": topic_scores
    })

    evaluation.to_csv(
        DATA_DIR / "lda_topic_coherence.csv",
        index=False
    )

    pd.DataFrame([{
        "metric": "C_V Topic Coherence",
        "overall_score": overall_score
    }]).to_csv(
        DATA_DIR / "lda_coherence_summary.csv",
        index=False
    )

    print("\nLDA evaluation completed!")


# =====================================================
# 8. YAKE KEYWORD QUALITY EVALUATION
# =====================================================

def evaluate_keyword_quality():

    print("\n" + "=" * 60)
    print("          YAKE KEYWORD QUALITY EVALUATION")
    print("=" * 60)

    df = load_csv("keyword_extraction.csv")

    if df is None:
        return

    required_columns = [
        "review_id",
        "sentiment",
        "keyword",
        "yake_score"
    ]

    if not all(col in df.columns for col in required_columns):
        print("\nRequired YAKE columns are missing!")
        return

    print("\nSelecting sample reviews for manual evaluation...")

    unique_ids = df["review_id"].drop_duplicates()

    sample_size = min(20, len(unique_ids))

    sampled_ids = unique_ids.sample(
        n=sample_size,
        random_state=42
    )

    sample_df = df[df["review_id"].isin(sampled_ids)].copy()

    sample_df = sample_df.sort_values(
        ["review_id", "yake_score"]
    )

    print("\nSample review count:", sample_size)

    for review_id in sampled_ids:

        review_keywords = sample_df[
            sample_df["review_id"] == review_id
        ]

        print(f"\nReview ID: {review_id}")
        print("Sentiment:", review_keywords["sentiment"].iloc[0])

        print("Extracted Keywords:")

        for _, row in review_keywords.iterrows():

            print(
                f"  {row['keyword']} "
                f"(YAKE score: {row['yake_score']:.6f})"
            )

    sample_df.to_csv(
        DATA_DIR / "yake_quality_sample.csv",
        index=False
    )

    print("\nSample keywords saved for manual quality inspection.")
    print("Remember: Lower YAKE score indicates higher keyword importance.")

    print("\nYAKE quality evaluation completed!")


# =====================================================
# 9. COSINE SIMILARITY RELEVANCE EVALUATION
# =====================================================

def evaluate_similarity_relevance():

    print("\n" + "=" * 60)
    print("          COSINE SIMILARITY RELEVANCE EVALUATION")
    print("=" * 60)

    df = load_csv("text_similarity.csv")

    if df is None:
        return

    if "similarity_score" not in df.columns:
        print("\nSimilarity score column not found!")
        return

    df["similarity_score"] = pd.to_numeric(
        df["similarity_score"],
        errors="coerce"
    )

    print("\n--- Similarity Score Summary ---")

    print(df["similarity_score"].describe())

    print("\n--- Relevance Inspection ---")

    for _, row in df.iterrows():

        print("\nSelected Review ID:", row["selected_review_id"])
        print("Similar Review ID:", row["similar_review_id"])
        print("Similarity Score:", row["similarity_score"])
        print("Sentiment:", row["sentiment"])

        if "similar_review" in df.columns:
            print("Review:", str(row["similar_review"])[:400])

        print("-" * 50)

    df.to_csv(
        DATA_DIR / "cosine_relevance_sample.csv",
        index=False
    )

    print("\nRetrieved reviews saved for manual relevance inspection.")
    print("Similarity scores alone do not establish semantic relevance.")

    print("\nCosine Similarity evaluation completed!")


# =====================================================
# 10. MAIN FUNCTION
# =====================================================

def main():

    print("\n")
    print("*" * 60)
    print("       ADVANCED NLP - OUTPUT ANALYSIS")
    print("*" * 60)

    # Existing output analysis
    analyze_clustering()
    analyze_topic_modelling()
    analyze_keyword_extraction()
    analyze_text_similarity()

    # New evaluation functions
    print("\n")
    print("*" * 60)
    print("       ADVANCED NLP - MODEL EVALUATION")
    print("*" * 60)

    evaluate_clustering()
    evaluate_topic_modelling()
    evaluate_keyword_quality()
    evaluate_similarity_relevance()

    print("\n" + "*" * 60)
    print("       ANALYSIS AND EVALUATION COMPLETED")
    print("*" * 60)

    print("\nOutput files saved in:")
    print(DATA_DIR)


if __name__ == "__main__":
    main()
