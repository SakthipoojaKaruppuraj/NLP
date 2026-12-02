
import pandas as pd
import os

# ==========================================
# 1. LOAD DATASET
# ==========================================

DATA_PATH = "data/IMDB Dataset.csv"

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")

print("Dataset Shape:", df.shape)
print("Number of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])

# ==========================================
# 2. COLUMN INFORMATION
# ==========================================

print("\n========== COLUMN INFORMATION ==========")

print(df.info())

print("\nColumn Names:")
print(df.columns.tolist())

# ==========================================
# 3. MISSING VALUES
# ==========================================

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())

print("\nMissing Value Percentage:")
print((df.isnull().mean() * 100).round(2))

# ==========================================
# 4. DUPLICATE RECORDS
# ==========================================

print("\n========== DUPLICATE ANALYSIS ==========")

print("Duplicate Rows:", df.duplicated().sum())

# ==========================================
# 5. UNIQUE VALUES
# ==========================================

print("\n========== UNIQUE VALUES ==========")

for col in df.columns:
    print(f"{col}: {df[col].nunique()} unique values")

# ==========================================
# 6. DATA TYPE ANALYSIS
# ==========================================

print("\n========== DATA TYPES ==========")

print(df.dtypes)

# ==========================================
# 7. TEXT COLUMN ANALYSIS
# ==========================================

print("\n========== TEXT COLUMN ANALYSIS ==========")

text_columns = df.select_dtypes(
    include=["object", "string"]
).columns.tolist()

print("Possible Text Columns:", text_columns)

for col in text_columns:

    print(f"\nColumn: {col}")

    print("Sample Values:")
    print(df[col].dropna().head(5).to_string(index=False))

    text_lengths = df[col].dropna().astype(str).str.len()

    print("Average Text Length:", round(text_lengths.mean(), 2))
    print("Minimum Text Length:", text_lengths.min())
    print("Maximum Text Length:", text_lengths.max())

# ==========================================
# 8. TARGET / LABEL ANALYSIS
# ==========================================

print("\n========== TARGET ANALYSIS ==========")

for col in df.columns:

    if df[col].nunique() <= 20:

        print(f"\nPossible Categorical Column: {col}")

        print(df[col].value_counts(dropna=False))

        print("\nPercentage Distribution:")
        print(
            (df[col].value_counts(normalize=True, dropna=False) * 100)
            .round(2)
        )

# ==========================================
# 9. DATASET SAMPLE
# ==========================================

print("\n========== DATASET SAMPLE ==========")

print(df.head(10).to_string())

# ==========================================
# 10. SUMMARY
# ==========================================

print("\n========== FINAL SUMMARY ==========")

print("Total Records:", len(df))
print("Total Columns:", len(df.columns))
print("Possible Text Columns:", text_columns)
print("Total Missing Values:", df.isnull().sum().sum())
print("Total Duplicate Rows:", df.duplicated().sum())

print("\nData Analysis Completed!")
