# IMDB Movie Review Sentiment Analysis (NLP)

An end-to-end Natural Language Processing and sentiment classification project on the 50,000-review IMDB dataset (`positive` / `negative`). It covers exploratory data analysis, step-by-step text preprocessing, sparse vectorization (Bag of Words & TF-IDF), dense embeddings (Word2Vec CBOW, Word2Vec Skip-gram, and BERT), PyTorch MLP training & hyperparameter tuning, and an interactive CLI prediction app.

---

## Project Structure

```text
NLP/
├── data/
│   ├── IMDB Dataset.csv                # Original 50,000 IMDB reviews (25k positive, 25k negative)
│   ├── html_removed.csv                # Stage 1 preprocessing output
│   ├── lowercase_cleaned.csv           # Stage 2 preprocessing output
│   ├── noise_removed.csv               # Stage 3 preprocessing output
│   ├── tokenized.csv                   # Stage 4 preprocessing output
│   ├── stopwords_removed.csv           # Stage 5 preprocessing output
│   ├── pos_tagged.csv                  # Stage 6 preprocessing output
│   ├── lemmatized.csv                  # Stage 7 preprocessing output
│   ├── cleaned_dataset.csv             # Final cleaned dataset (used by downstream stages)
│   ├── bow/                            # Bag-of-Words sparse matrix, vocabulary & labels
│   ├── tfidf/                          # TF-IDF sparse matrix, vocabulary & labels
│   ├── word2vec/
│   │   ├── cbow_model.model            # Trained Gensim CBOW Word2Vec model
│   │   ├── skipgram_model.model        # Trained Gensim Skip-gram Word2Vec model
│   │   ├── cbow_embeddings.npy         # (50000, 100) averaged CBOW review vectors
│   │   ├── skipgram_embeddings.npy     # (50000, 100) averaged Skip-gram review vectors
│   │   └── exported/                   # Exported word vectors & vocab JSONs for inference
│   ├── bert/
│   │   └── bert_embeddings.npy         # (50000, 768) mean-pooled BERT review embeddings
│   └── splits/                         # Stratified 80/20 train-test splits & indices
├── textprocessing/                     # Modular step-by-step preprocessing scripts
│   ├── html_removal.py
│   ├── lowercasing.py
│   ├── noise_removal.py
│   ├── tokenization.py
│   ├── stopword_removal.py
│   ├── pos_tagging.py
│   └── lemmatization.py
├── textrepresentation/                 # Sparse count/frequency representations
│   ├── bow.py
│   └── tfidf.py
├── wordembeddings/                     # Dense embedding training & extraction
│   ├── word2vec.py
│   ├── review_word2vec.py
│   └── bert.py
├── modeltraining/                      # Data splitting, MLP training & tuning
│   ├── datasplit.py
│   ├── word2vec_mlp.py
│   ├── word2vec_mlp_tuning.py
│   ├── bert_embedding_mlp.py
│   └── bert_mlp_tuning.py
├── models/                             # Saved PyTorch checkpoints, scalers & metrics
│   ├── bert_embedding_mlp/
│   ├── bert_mlp_tuning/
│   ├── word2vec_cbow/
│   ├── word2vec_cbow_tuning/
│   ├── word2vec_skipgram/
│   ├── word2vec_skipgram_tuning/
│   ├── word2vec_tuned_comparison.csv
│   └── bert_finetuned/                 # Empty placeholder directory
├── dataanalysis.py                     # Exploratory dataset profiling script
├── finaldataset.py                     # Validates & saves data/cleaned_dataset.csv
├── sentiment.py                        # Interactive terminal sentiment classifier
├── main.py                             # Empty entry-point placeholder
└── .gitignore
```

---

## Setup & Dependencies

Python 3.12 is used with virtual environments (`.venv` / `.venv_w2v` are ignored in `.gitignore`). Install the required packages across the pipeline:

```zsh
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scipy scikit-learn nltk gensim torch transformers joblib tqdm
```

> **macOS SSL Note:** If `nltk.download(...)` fails with `CERTIFICATE_VERIFY_FAILED`, run the certificate installer bundled with Python 3.12:
> ```zsh
> "/Applications/Python 3.12/Install Certificates.command"
> ```

---

## Pipeline Walkthrough

Run all scripts from the repository root (`NLP/`).

### 0. Exploratory Data Analysis
- **`dataanalysis.py`**: Prints dataset shape, column types, missing values, duplicates, text length stats, and class distributions. *(Update `DATA_PATH` in `dataanalysis.py` from `"data/your_dataset.csv"` to `"data/IMDB Dataset.csv"` or `"data/cleaned_dataset.csv"` before running.)*

### 1. Text Preprocessing (`textprocessing/` → `finaldataset.py`)
Each script reads the previous stage's CSV from `data/` and writes the next stage:

1. `python3 textprocessing/html_removal.py` — Removes `<.*?>` HTML tags and normalizes whitespace (`data/IMDB Dataset.csv` → `data/html_removed.csv`).
2. `python3 textprocessing/lowercasing.py` — Converts reviews to lowercase (`data/lowercase_cleaned.csv`).
3. `python3 textprocessing/noise_removal.py` — Keeps only `[a-zA-Z\s']` and collapses extra whitespace (`data/noise_removed.csv`).
4. `python3 textprocessing/tokenization.py` — Tokenizes on whitespace and rejoins tokens (`data/tokenized.csv`).
5. `python3 textprocessing/stopword_removal.py` — Removes NLTK English stopwords while **preserving negation words** (`"not"`, `"no"`, `"nor"`) (`data/stopwords_removed.csv`).
6. `python3 textprocessing/pos_tagging.py` — Runs NLTK `pos_tag` on each review and stores `word/TAG` pairs (`data/pos_tagged.csv`).
7. `python3 textprocessing/lemmatization.py` — Maps NLTK POS tags (`J` → `a`, `V` → `v`, `N` → `n`, `R` → `r`) and lemmatizes with `WordNetLemmatizer` (`data/lemmatized.csv`).
8. `python3 finaldataset.py` — Verifies missing values/duplicates and outputs `data/cleaned_dataset.csv`.

### 2. Sparse Text Representations (`textrepresentation/`)
- **`python3 textrepresentation/bow.py`**: Builds a `(50000, 89671)` `CountVectorizer` CSR matrix → `data/bow/` (`bow_features.npz`, `bow_vocabulary.csv`, `bow_sentiment.csv`).
- **`python3 textrepresentation/tfidf.py`**: Builds a `(50000, 89671)` `TfidfVectorizer` CSR matrix → `data/tfidf/` (`tfidf_features.npz`, `tfidf_vocabulary.csv`, `tfidf_sentiment.csv`).

### 3. Dense Embeddings (`wordembeddings/`)
- **`python3 wordembeddings/word2vec.py`**: Trains two Gensim `Word2Vec` models (`vector_size=100`, `window=5`, `min_count=2`, `epochs=10`, `workers=4`) on `data/cleaned_dataset.csv`:
  - CBOW (`sg=0`) → `data/word2vec/cbow_model.model`
  - Skip-gram (`sg=1`) → `data/word2vec/skipgram_model.model`
- **`python3 wordembeddings/review_word2vec.py`**: Averages word vectors per review into `(50000, 100)` `float32` matrices → `data/word2vec/cbow_embeddings.npy` and `data/word2vec/skipgram_embeddings.npy`.
- **`python3 wordembeddings/bert.py`**: Extracts 768-dimensional embeddings from `google-bert/bert-base-uncased` (`batch_size=16`, `max_length=512`, mean pooling excluding padding & special tokens; supports MPS/CUDA/CPU) → `data/bert/bert_embeddings.npy`.

### 4. Data Splitting, Model Training & Tuning (`modeltraining/`)
1. **`python3 modeltraining/datasplit.py`**: Performs a stratified 80/20 split (`random_state=42`: `40,000` train / `10,000` test) using shared indices across BERT, CBOW, and Skip-gram embeddings → `data/splits/`.
2. **Baseline MLP Training** (PyTorch MLP with `StandardScaler`, 90/10 train/val split, ReLU, Dropout, CrossEntropyLoss, early stopping):
   - `python3 modeltraining/bert_embedding_mlp.py` → `models/bert_embedding_mlp/`
   - `python3 modeltraining/word2vec_mlp.py` → `models/word2vec_cbow/`, `models/word2vec_skipgram/`
3. **Hyperparameter Tuning** (compares 6 MLP configurations varying `hidden_sizes` `[256, 128]` / `[512, 256]`, `dropout` `0.2`–`0.4`, `lr` `0.001` / `0.0005`, `batch_size` `64` / `128`):
   - `python3 modeltraining/bert_mlp_tuning.py` → `models/bert_mlp_tuning/`
   - `python3 modeltraining/word2vec_mlp_tuning.py` → `models/word2vec_cbow_tuning/`, `models/word2vec_skipgram_tuning/`, `models/word2vec_tuned_comparison.csv`

---

## Model Evaluation Results (10,000 Test Reviews)

| Embedding + Classifier | Best Tuned Hyperparameters | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **BERT + MLP (Baseline)** | `[256, 128]`, dropout `0.3`, lr `0.001`, batch `128` | 0.8468 | 0.8443 | 0.8504 | 0.8473 |
| **BERT + MLP (Tuned)** | `[256, 128]`, dropout `0.3`, lr `0.001`, batch `64` | 0.8500 | 0.8487 | 0.8518 | 0.8503 |
| **Word2Vec CBOW + MLP (Baseline)** | `[256, 128]`, dropout `0.3`, lr `0.001`, batch `64` | 0.8749 | 0.8724 | 0.8782 | 0.8753 |
| **Word2Vec CBOW + MLP (Tuned)** | `[256, 128]`, dropout `0.3`, lr `0.0005`, batch `64` | 0.8752 | 0.8710 | 0.8808 | 0.8759 |
| **Word2Vec Skip-gram + MLP (Baseline)** | `[256, 128]`, dropout `0.3`, lr `0.001`, batch `64` | 0.8858 | 0.8708 | 0.9060 | 0.8881 |
| **Word2Vec Skip-gram + MLP (Tuned)** | `[256, 128]`, dropout `0.4`, lr `0.001`, batch `64` | **0.8898** | **0.8900** | **0.8896** | **0.8898** |

---

## Running Interactive Sentiment Prediction

Run `sentiment.py` to classify custom movie reviews in the terminal using any of the three tuned models (`bert_mlp_tuning`, `word2vec_cbow_tuning`, or `word2vec_skipgram_tuning`):

```zsh
python3 sentiment.py
```

`sentiment.py` automatically applies the full preprocessing pipeline (HTML removal, lowercasing, noise removal, tokenization, stopword removal keeping `not`/`no`/`nor`, and POS-tagged WordNet lemmatization) before generating embeddings and returning `POSITIVE` / `NEGATIVE` with confidence percentage.

*(Requires the exported Word2Vec vectors/vocabularies in `data/word2vec/exported/` and the tuned checkpoints/scalers in `models/*_tuning/`.)*
