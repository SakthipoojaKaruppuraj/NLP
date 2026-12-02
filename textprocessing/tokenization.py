
import pandas as pd

# 1. Load the noise removed dataset
df = pd.read_csv("./data/noise_removed.csv")

# 2. Tokenize each review
df["cleaned_review"] = df["cleaned_review"].apply(
    lambda text: str(text).split()
)

# 3. Display tokenized review
print("Tokenized Review:")
print(df["cleaned_review"].iloc[0])

# 4. Display number of tokens
print("\nNumber of Tokens:")
print(len(df["cleaned_review"].iloc[0]))

# 5. Convert tokens back into a string
df["cleaned_review"] = df["cleaned_review"].apply(
    lambda tokens: " ".join(tokens)
)

# 6. Save the processed dataset
df.to_csv("./data/tokenized.csv", index=False)

print("\nTokenization Completed!")
print("Dataset Shape:", df.shape)
print("Columns:", df.columns.tolist())
