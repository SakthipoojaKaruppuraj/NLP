
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

# 1. Load cleaned dataset
df = pd.read_csv("./data/cleaned_dataset.csv")

# 2. Extract reviews
reviews = df["cleaned_review"].fillna("")

# 3. Load pretrained BERT tokenizer
model_name = "google-bert/bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

# 4. Load pretrained BERT model
model = AutoModel.from_pretrained(model_name)

# 5. Select one review
review = reviews.iloc[0]

# 6. Tokenize the review
inputs = tokenizer(
    review,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=512
)

# 7. Generate BERT embeddings
with torch.no_grad():
    outputs = model(**inputs)

# 8. Extract last hidden state
embeddings = outputs.last_hidden_state

# 9. Display results
print("BERT Embedding Implementation Completed!")

print("\nOriginal Review:")
print(review[:300])

print("\nTokenized Words:")
print(tokenizer.convert_ids_to_tokens(inputs["input_ids"][0]))

print("\nEmbedding Shape:")
print(embeddings.shape)

# 10. Extract first actual word vector (excluding special tokens)
first_word_vector = embeddings[0, 1, :]

print("\nFirst Word Vector:")
print(first_word_vector)

print("\nVector Dimensions:")
print(first_word_vector.shape)
