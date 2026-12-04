
import os
import json
import torch
import torch.nn as nn
import joblib

from transformers import AutoTokenizer, AutoModel


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(
    BASE_DIR, "models", "bert_mlp_tuning"
)

MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
SCALER_PATH = os.path.join(MODEL_DIR, "best_scaler.pkl")
CONFIG_PATH = os.path.join(MODEL_DIR, "best_config.json")

BERT_MODEL_NAME = "google-bert/bert-base-uncased"
MAX_LENGTH = 512

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ==========================================
# 2. LOAD BERT TOKENIZER AND MODEL
# ==========================================

print("\nLoading BERT model...")

tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)

bert_model = AutoModel.from_pretrained(BERT_MODEL_NAME)

bert_model.to(device)
bert_model.eval()

print("BERT loaded successfully!")


# ==========================================
# 3. LOAD SAVED MLP CONFIGURATION
# ==========================================

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)


# ==========================================
# 4. DEFINE MLP ARCHITECTURE
# ==========================================

class BERTEmbeddingMLP(nn.Module):

    def __init__(self, input_size, hidden_sizes, dropout):
        super().__init__()

        layers = []
        previous_size = input_size

        for hidden_size in hidden_sizes:

            layers.append(nn.Linear(previous_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

            previous_size = hidden_size

        layers.append(nn.Linear(previous_size, 2))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# ==========================================
# 5. LOAD TRAINED MLP MODEL
# ==========================================

mlp_model = BERTEmbeddingMLP(
    input_size=768,
    hidden_sizes=config["hidden_sizes"],
    dropout=config["dropout"]
).to(device)

mlp_model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

mlp_model.eval()

print("Trained MLP model loaded successfully!")


# ==========================================
# 6. LOAD SAVED SCALER
# ==========================================

scaler = joblib.load(SCALER_PATH)

print("Scaler loaded successfully!")


# ==========================================
# 7. GENERATE BERT EMBEDDING
# ==========================================

def generate_embedding(review):

    inputs = tokenizer(
        review,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = bert_model(**inputs)

        token_embeddings = outputs.last_hidden_state

        attention_mask = inputs["attention_mask"]

        special_tokens_mask = torch.ones_like(attention_mask)

        for special_token_id in tokenizer.all_special_ids:

            special_tokens_mask *= (
                inputs["input_ids"] != special_token_id
            ).long()

        pooling_mask = attention_mask * special_tokens_mask

        pooling_mask = pooling_mask.unsqueeze(-1).float()

        sum_embeddings = torch.sum(
            token_embeddings * pooling_mask,
            dim=1
        )

        token_counts = pooling_mask.sum(dim=1).clamp(min=1)

        sentence_embeddings = sum_embeddings / token_counts

    return sentence_embeddings.cpu().numpy()


# ==========================================
# 8. SENTIMENT PREDICTION
# ==========================================

def predict_sentiment(review):

    # Generate 768-dimensional BERT embedding
    embedding = generate_embedding(review)

    # Apply the same scaler used during training
    scaled_embedding = scaler.transform(embedding)

    # Convert to PyTorch tensor
    input_tensor = torch.tensor(
        scaled_embedding,
        dtype=torch.float32
    ).to(device)

    # Predict sentiment
    with torch.no_grad():

        output = mlp_model(input_tensor)

        probabilities = torch.softmax(output, dim=1)

        prediction = torch.argmax(probabilities, dim=1).item()

        confidence = probabilities[0][prediction].item() * 100

    labels = {
        0: "NEGATIVE",
        1: "POSITIVE"
    }

    return labels[prediction], confidence


# ==========================================
# 9. TERMINAL APPLICATION
# ==========================================

def main():

    print("\n" + "=" * 45)
    print("       SENTIMENT ANALYSIS APPLICATION")
    print("=" * 45)

    print("Model: BERT + Tuned MLP")
    print("Device:", device)

    print("\nType 'exit' to close the application.")

    while True:

        print("\n" + "-" * 45)

        review = input("Enter your review: ").strip()

        if review.lower() == "exit":

            print("\nApplication closed. Goodbye!")
            break

        if not review:

            print("Please enter a valid review.")
            continue

        try:

            sentiment, confidence = predict_sentiment(review)

            print("\n" + "=" * 45)
            print("Predicted Sentiment:", sentiment)
            print(f"Confidence: {confidence:.2f}%")
            print("=" * 45)

        except Exception as error:

            print("\nPrediction error:", error)


# ==========================================
# 10. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
