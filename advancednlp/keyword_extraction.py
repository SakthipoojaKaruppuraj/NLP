
import pandas as pd
import yake

from pathlib import Path

# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "cleaned_dataset.csv"

OUTPUT_DIR = BASE_DIR / "data" / "advanced_nlp"
OUTPUT_PATH = OUTPUT_DIR / "keyword_extraction.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\nLoading cleaned IMDb dataset...")

df = pd.read_csv(INPUT_PATH)

if "cleaned_review" not in df.columns:
    raise ValueError("cleaned_review column not found!")

if "sentiment" not in df.columns:
    raise ValueError("sentiment column not found!")

print("Dataset loaded successfully!")
print("Total reviews:", len(df))


# --------------------------------------------------
# 3. INITIALIZE YAKE
# --------------------------------------------------

print("\nInitializing YAKE Keyword Extractor...")

extractor = yake.KeywordExtractor(
    lan="en",
    n=3,
    dedupLim=0.9,
    top=10
)

print("YAKE initialized successfully!")


# --------------------------------------------------
# 4. KEYWORD EXTRACTION
# --------------------------------------------------

results = []

print("\nExtracting keywords from reviews...\n")

for index, row in df.iterrows():

    review = row["cleaned_review"]
    sentiment = row["sentiment"]

    if pd.isna(review) or not str(review).strip():
        continue

    keywords = extractor.extract_keywords(str(review))

    for keyword, score in keywords:

        results.append({
            "review_id": index,
            "sentiment": sentiment,
            "keyword": keyword,
            "yake_score": score
        })

    if (index + 1) % 1000 == 0:
        print(f"Processed {index + 1}/{len(df)} reviews")


# --------------------------------------------------
# 5. CREATE OUTPUT DATASET
# --------------------------------------------------

keyword_df = pd.DataFrame(results)

keyword_df.to_csv(OUTPUT_PATH, index=False)

print("\nKeyword extraction completed!")

print("Total extracted keywords:", len(keyword_df))

print("\nSample extracted keywords:")
print(keyword_df.head(20).to_string(index=False))

print("\nOutput saved at:")
print(OUTPUT_PATH)
