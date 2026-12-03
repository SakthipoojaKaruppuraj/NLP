
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from pathlib import Path
from tqdm import tqdm

# 1. Load cleaned dataset
df = pd.read_csv("./data/cleaned_dataset.csv")

# 2. Extract reviews
reviews = df["cleaned_review"].fillna("").astype(str).tolist()

# 3. Load pretrained BERT tokenizer
model_name = "google-bert/bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

# 4. Load pretrained BERT model
model = AutoModel.from_pretrained(model_name)

# 5. Set device
# Set device
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Using device:", device)

model.to(device)
model.eval()

# 6. Create output directory
output_dir = Path("./data/bert")
output_dir.mkdir(parents=True, exist_ok=True)

# 7. Generate embeddings for all reviews
all_embeddings = []

batch_size = 16

for i in tqdm(range(0, len(reviews), batch_size)):

    batch_reviews = reviews[i:i + batch_size]

    # Tokenize reviews
    inputs = tokenizer(
        batch_reviews,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    # Generate BERT embeddings
    with torch.no_grad():
        outputs = model(**inputs)

    # Extract token embeddings
    token_embeddings = outputs.last_hidden_state

    # Mean pooling (exclude padding and special tokens)
    attention_mask = inputs["attention_mask"]

    special_tokens_mask = torch.ones_like(attention_mask)

    for special_token_id in tokenizer.all_special_ids:
        special_tokens_mask *= (
            inputs["input_ids"] != special_token_id
        ).long()

    pooling_mask = attention_mask * special_tokens_mask

    pooling_mask = pooling_mask.unsqueeze(-1).float()

    sum_embeddings = torch.sum(
        token_embeddings * pooling_mask, dim=1
    )

    token_counts = pooling_mask.sum(dim=1).clamp(min=1)

    sentence_embeddings = sum_embeddings / token_counts

    # Move embeddings to CPU
    all_embeddings.extend(
        sentence_embeddings.cpu().numpy()
    )

# 8. Convert embeddings into NumPy array
bert_embeddings = np.array(all_embeddings, dtype=np.float32)

# 9. Save embeddings
np.save(
    output_dir / "bert_embeddings.npy",
    bert_embeddings
)

# 10. Display results
print("\nBERT Embedding Generation Completed!")

print("\nTotal Reviews:", len(reviews))

print("Embedding Shape:", bert_embeddings.shape)

print("Vector Dimensions:", bert_embeddings.shape[1])

print("\nEmbeddings Saved Successfully!")

print("Location: data/bert/bert_embeddings.npy")
