
import os
import re
import json
import nltk
import torch
import torch.nn as nn
import numpy as np
import joblib

from nltk.corpus import stopwords
from nltk import pos_tag
from nltk.stem import WordNetLemmatizer
from transformers import AutoTokenizer, AutoModel


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")

WORD2VEC_DIR = os.path.join(
    BASE_DIR, "data", "word2vec"
)

WORD2VEC_EXPORT_DIR = os.path.join(
    WORD2VEC_DIR, "exported"
)

BERT_MODEL_NAME = "google-bert/bert-base-uncased"

MAX_LENGTH = 512

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

LABELS = {
    0: "NEGATIVE",
    1: "POSITIVE"
}


# ==================================================
# 2. DOWNLOAD / LOAD NLTK RESOURCES
# ==================================================

print("\nPreparing NLP resources...")

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
nltk.download("averaged_perceptron_tagger_eng", quiet=True)

STOP_WORDS = set(stopwords.words("english"))

# Preserve important negation words
NEGATION_WORDS = {"not", "no", "nor"}

STOP_WORDS = STOP_WORDS - NEGATION_WORDS

LEMMATIZER = WordNetLemmatizer()


# ==================================================
# 3. PREPROCESSING FUNCTIONS
# Same sequence as training pipeline
# ==================================================

def remove_html_tags(text):

    text = re.sub(r"<.*?>", " ", str(text))
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def lowercase_text(text):

    return text.lower()


def remove_noise(text):

    text = re.sub(r"[^a-zA-Z\s']", " ", str(text))
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize_text(text):

    return str(text).split()


def remove_stopwords(words):

    return [
        word for word in words
        if word not in STOP_WORDS
    ]


def get_wordnet_pos(tag):

    if tag.startswith("J"):
        return "a"

    elif tag.startswith("V"):
        return "v"

    elif tag.startswith("N"):
        return "n"

    elif tag.startswith("R"):
        return "r"

    else:
        return None


def lemmatize_words(words):

    tagged_words = pos_tag(words)

    lemmatized_words = []

    for word, tag in tagged_words:

        wordnet_pos = get_wordnet_pos(tag)

        if wordnet_pos:

            lemma = LEMMATIZER.lemmatize(
                word,
                pos=wordnet_pos
            )

        else:

            lemma = word

        lemmatized_words.append(lemma)

    return lemmatized_words


def preprocess_review(review):

    # 1. HTML removal
    text = remove_html_tags(review)

    # 2. Lowercasing
    text = lowercase_text(text)

    # 3. Noise removal
    text = remove_noise(text)

    # 4. Tokenization
    words = tokenize_text(text)

    # 5. Stopword removal
    words = remove_stopwords(words)

    # 6. POS tagging + 7. Lemmatization
    words = lemmatize_words(words)

    return " ".join(words)


# ==================================================
# 4. COMMON MLP ARCHITECTURE
# ==================================================

class SentimentMLP(nn.Module):

    def __init__(self, input_size, hidden_sizes, dropout):

        super().__init__()

        layers = []

        previous_size = input_size

        for hidden_size in hidden_sizes:

            layers.append(
                nn.Linear(previous_size, hidden_size)
            )

            layers.append(nn.ReLU())

            layers.append(nn.Dropout(dropout))

            previous_size = hidden_size

        layers.append(
            nn.Linear(previous_size, 2)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):

        return self.network(x)


# ==================================================
# 5. LOAD CLASSIFIER AND SCALER
# ==================================================

def load_classifier(model_folder, input_size):

    folder = os.path.join(
        MODEL_DIR,
        model_folder
    )

    model_path = os.path.join(
        folder,
        "best_model.pth"
    )

    scaler_path = os.path.join(
        folder,
        "best_scaler.pkl"
    )

    config_path = os.path.join(
        folder,
        "best_config.json"
    )

    # Check required files
    for path in [model_path, scaler_path, config_path]:

        if not os.path.isfile(path):

            raise FileNotFoundError(
                f"Required model file not found: {path}"
            )

    with open(config_path, "r") as file:

        config = json.load(file)

    model = SentimentMLP(
        input_size=input_size,
        hidden_sizes=config["hidden_sizes"],
        dropout=config["dropout"]
    ).to(DEVICE)

    state_dict = torch.load(
        model_path,
        map_location=DEVICE
    )

    model.load_state_dict(state_dict)

    model.eval()

    scaler = joblib.load(scaler_path)

    return model, scaler


# ==================================================
# 6. LOAD BERT MODEL
# ==================================================

print("\nLoading BERT...")

bert_tokenizer = AutoTokenizer.from_pretrained(
    BERT_MODEL_NAME
)

bert_model = AutoModel.from_pretrained(
    BERT_MODEL_NAME
).to(DEVICE)

bert_model.eval()

bert_classifier, bert_scaler = load_classifier(
    "bert_mlp_tuning",
    768
)

print("BERT + MLP loaded successfully!")


# ==================================================
# 7. LOAD EXPORTED WORD2VEC VECTORS
# ==================================================

def load_word2vec_vectors(name):

    vectors_path = os.path.join(
        WORD2VEC_EXPORT_DIR,
        f"{name}_vectors.npy"
    )

    vocab_path = os.path.join(
        WORD2VEC_EXPORT_DIR,
        f"{name}_vocab.json"
    )

    if not os.path.isfile(vectors_path):

        raise FileNotFoundError(
            f"Word2Vec vectors not found: {vectors_path}"
        )

    if not os.path.isfile(vocab_path):

        raise FileNotFoundError(
            f"Word2Vec vocabulary not found: {vocab_path}"
        )

    # Load exported word vectors
    vectors = np.load(vectors_path)

    vectors = vectors.astype(
        np.float32,
        copy=False
    )

    # Load vocabulary
    with open(vocab_path, "r") as file:

        vocabulary = json.load(file)

    # Validate vocabulary and vectors
    if vectors.ndim != 2:

        raise ValueError(
            f"{name} vectors must be a 2D array."
        )

    if len(vocabulary) != vectors.shape[0]:

        raise ValueError(
            f"{name} vocabulary size does not match vector count."
        )

    if vectors.shape[1] != 100:

        raise ValueError(
            f"{name} expected 100-dimensional vectors, "
            f"but found {vectors.shape[1]}."
        )

    # Create word-to-index mapping
    word_to_index = {
        word: index
        for index, word in enumerate(vocabulary)
    }

    print(f"{name.upper()} vectors loaded successfully!")

    print("Vocabulary size:", len(vocabulary))

    print("Vector shape:", vectors.shape)

    return vectors, word_to_index


# ---------------- CBOW ----------------

print("\nLoading CBOW vectors...")

cbow_vectors, cbow_word_to_index = load_word2vec_vectors(
    "cbow"
)

cbow_classifier, cbow_scaler = load_classifier(
    "word2vec_cbow_tuning",
    100
)

print("CBOW + MLP loaded successfully!")


# ---------------- SKIP-GRAM ----------------

print("\nLoading Skip-gram vectors...")

skipgram_vectors, skipgram_word_to_index = load_word2vec_vectors(
    "skipgram"
)

skipgram_classifier, skipgram_scaler = load_classifier(
    "word2vec_skipgram_tuning",
    100
)

print("Skip-gram + MLP loaded successfully!")


# ==================================================
# 8. GENERATE BERT EMBEDDING
# ==================================================

def generate_bert_embedding(review):

    inputs = bert_tokenizer(
        review,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = bert_model(**inputs)

        token_embeddings = outputs.last_hidden_state

        attention_mask = inputs["attention_mask"]

        special_tokens_mask = torch.ones_like(
            attention_mask
        )

        for token_id in bert_tokenizer.all_special_ids:

            special_tokens_mask *= (
                inputs["input_ids"] != token_id
            ).long()

        pooling_mask = (
            attention_mask * special_tokens_mask
        )

        pooling_mask = pooling_mask.unsqueeze(-1).float()

        sum_embeddings = torch.sum(
            token_embeddings * pooling_mask,
            dim=1
        )

        token_counts = pooling_mask.sum(
            dim=1
        ).clamp(min=1)

        sentence_embedding = (
            sum_embeddings / token_counts
        )

    return sentence_embedding.cpu().numpy()


# ==================================================
# 9. GENERATE WORD2VEC EMBEDDING
# ==================================================

def generate_word2vec_embedding(
    review,
    vectors,
    word_to_index
):

    words = review.split()

    # Get indices of words present in vocabulary
    word_indices = [
        word_to_index[word]
        for word in words
        if word in word_to_index
    ]

    if not word_indices:

        raise ValueError(
            "No words from this review were found "
            "in the Word2Vec vocabulary."
        )

    # Average the available word vectors
    document_vector = vectors[word_indices].mean(
        axis=0
    )

    return document_vector.reshape(
        1, -1
    ).astype(np.float32)


# ==================================================
# 10. COMMON PREDICTION FUNCTION
# ==================================================

def predict(model, scaler, embedding):

    # Apply the same scaler used during training
    scaled_embedding = scaler.transform(embedding)

    input_tensor = torch.tensor(
        scaled_embedding,
        dtype=torch.float32
    ).to(DEVICE)

    with torch.no_grad():

        output = model(input_tensor)

        probabilities = torch.softmax(
            output,
            dim=1
        )

        prediction = torch.argmax(
            probabilities,
            dim=1
        ).item()

        confidence = (
            probabilities[0][prediction].item() * 100
        )

    return LABELS[prediction], confidence


# ==================================================
# 11. BERT PREDICTION
# ==================================================

def predict_bert(review):

    embedding = generate_bert_embedding(review)

    return predict(
        bert_classifier,
        bert_scaler,
        embedding
    )


# ==================================================
# 12. CBOW PREDICTION
# ==================================================

def predict_cbow(review):

    embedding = generate_word2vec_embedding(
        review,
        cbow_vectors,
        cbow_word_to_index
    )

    return predict(
        cbow_classifier,
        cbow_scaler,
        embedding
    )


# ==================================================
# 13. SKIP-GRAM PREDICTION
# ==================================================

def predict_skipgram(review):

    embedding = generate_word2vec_embedding(
        review,
        skipgram_vectors,
        skipgram_word_to_index
    )

    return predict(
        skipgram_classifier,
        skipgram_scaler,
        embedding
    )


# ==================================================
# 14. TERMINAL APPLICATION
# ==================================================

def main():

    print("\n" + "=" * 50)

    print("           SENTIMENT ANALYSIS")

    print("=" * 50)

    print("Device:", DEVICE)

    print("\nSelect your model:")

    print("1. BERT + MLP")

    print("2. CBOW + MLP")

    print("3. Skip-gram + MLP")

    print("4. Exit")

    while True:

        print("\n" + "-" * 50)

        choice = input(
            "\nEnter your choice (1-4): "
        ).strip()

        if choice == "4":

            print("\nApplication closed. Goodbye!")

            break

        if choice not in ["1", "2", "3"]:

            print(
                "Invalid choice. Select 1, 2, 3 or 4."
            )

            continue

        review = input(
            "\nEnter your review: "
        ).strip()

        if not review:

            print("Please enter a valid review.")

            continue

        try:

            # Apply the same preprocessing pipeline
            cleaned_review = preprocess_review(review)

            if not cleaned_review:

                print(
                    "Review is empty after preprocessing."
                )

                continue

            print("\nPreprocessed review:")

            print(cleaned_review)

            # Select the requested classifier
            if choice == "1":

                model_name = "BERT + MLP"

                sentiment, confidence = predict_bert(
                    cleaned_review
                )

            elif choice == "2":

                model_name = "CBOW + MLP"

                sentiment, confidence = predict_cbow(
                    cleaned_review
                )

            else:

                model_name = "Skip-gram + MLP"

                sentiment, confidence = predict_skipgram(
                    cleaned_review
                )

            # Display prediction
            print("\n" + "=" * 50)

            print("Model:", model_name)

            print("Predicted Sentiment:", sentiment)

            print(
                f"Confidence: {confidence:.2f}%"
            )

            print("=" * 50)

        except Exception as error:

            print("\nPrediction error:", error)


# ==================================================
# 15. APPLICATION ENTRY POINT
# ==================================================

if __name__ == "__main__":

    main()
