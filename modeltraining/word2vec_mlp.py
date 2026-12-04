
import os
import json
import copy
import random
import numpy as np
import torch
import torch.nn as nn
import joblib

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

RANDOM_STATE = 42
MAX_EPOCHS = 20
PATIENCE = 4

BATCH_SIZE = 64
LEARNING_RATE = 0.001
HIDDEN_SIZES = [256, 128]
DROPOUT = 0.3

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPLIT_DIR = os.path.join(BASE_DIR, "data", "splits")
MODEL_BASE_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_BASE_DIR, exist_ok=True)

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", device)


# ==========================================
# 2. LOAD LABELS
# ==========================================

y_train = np.load(
    os.path.join(SPLIT_DIR, "y_train.npy"),
    allow_pickle=True
)

y_test = np.load(
    os.path.join(SPLIT_DIR, "y_test.npy"),
    allow_pickle=True
)

label_mapping = {
    "negative": 0,
    "positive": 1
}

y_train = np.array([
    label_mapping[str(label).lower()] for label in y_train
])

y_test = np.array([
    label_mapping[str(label).lower()] for label in y_test
])

print("\nLabels loaded successfully")
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)


# ==========================================
# 3. DEFINE MLP ARCHITECTURE
# ==========================================

class Word2VecMLP(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, HIDDEN_SIZES[0]),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(HIDDEN_SIZES[0], HIDDEN_SIZES[1]),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(HIDDEN_SIZES[1], 2)
        )

    def forward(self, x):
        return self.network(x)


# ==========================================
# 4. EVALUATION FUNCTION
# ==========================================

def evaluate(model, loader, criterion):

    model.eval()

    predictions = []
    actuals = []
    total_loss = 0

    with torch.no_grad():

        for inputs, labels in loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predicted = torch.argmax(outputs, dim=1)

            predictions.extend(predicted.cpu().numpy())
            actuals.extend(labels.cpu().numpy())

    accuracy = accuracy_score(actuals, predictions)

    precision = precision_score(
        actuals, predictions, zero_division=0
    )

    recall = recall_score(
        actuals, predictions, zero_division=0
    )

    f1 = f1_score(
        actuals, predictions, zero_division=0
    )

    return (
        total_loss / len(loader),
        accuracy,
        precision,
        recall,
        f1,
        actuals,
        predictions
    )


# ==========================================
# 5. TRAIN EACH WORD2VEC MODEL
# ==========================================

def train_word2vec_model(model_name, train_file, test_file):

    print("\n" + "=" * 60)
    print("STARTING:", model_name)
    print("=" * 60)

    # Load embeddings

    X_train = np.load(
        os.path.join(SPLIT_DIR, train_file)
    )

    X_test = np.load(
        os.path.join(SPLIT_DIR, test_file)
    )

    print("\nEmbeddings loaded")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)

    if X_train.ndim != 2 or X_test.ndim != 2:
        raise ValueError("Embeddings must be 2-dimensional.")

    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError("Train and test embedding dimensions do not match.")

    if len(X_train) != len(y_train):
        raise ValueError("Training embeddings and labels have different lengths.")

    if len(X_test) != len(y_test):
        raise ValueError("Testing embeddings and labels have different lengths.")

    if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
        raise ValueError("Embeddings contain NaN or infinite values.")

    # Train / validation split

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.10,
        random_state=RANDOM_STATE,
        stratify=y_train
    )

    print("\nData split:")
    print("Training:", X_tr.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    # Feature scaling

    scaler = StandardScaler()

    X_tr = scaler.fit_transform(X_tr)
    X_val = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Convert to tensors

    X_tr = torch.tensor(X_tr, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)

    y_tr_tensor = torch.tensor(y_tr, dtype=torch.long)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(X_tr, y_tr_tensor),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val_tensor),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        TensorDataset(X_test_tensor, y_test_tensor),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Build model

    model = Word2VecMLP(
        input_size=X_tr.shape[1]
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Output directory

    model_dir = os.path.join(
        MODEL_BASE_DIR,
        model_name.lower()
    )

    os.makedirs(model_dir, exist_ok=True)

    # Save scaler

    joblib.dump(
        scaler,
        os.path.join(model_dir, "scaler.pkl")
    )

    # Training

    best_val_f1 = -1
    patience_counter = 0
    best_model_state = None
    history = []

    print("\nStarting training...\n")

    for epoch in range(MAX_EPOCHS):

        model.train()

        total_train_loss = 0

        for inputs, labels in train_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            total_train_loss += loss.item()

        train_loss = total_train_loss / len(train_loader)

        (
            val_loss,
            val_accuracy,
            val_precision,
            val_recall,
            val_f1,
            _,
            _
        ) = evaluate(model, val_loader, criterion)

        print(f"\nEpoch {epoch + 1}/{MAX_EPOCHS}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.4f}")
        print(f"Validation Precision: {val_precision:.4f}")
        print(f"Validation Recall: {val_recall:.4f}")
        print(f"Validation F1: {val_f1:.4f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_precision": val_precision,
            "val_recall": val_recall,
            "val_f1": val_f1
        })

        # Save best model using validation F1

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1
            patience_counter = 0

            best_model_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            print("Best model updated!")

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

    # Load best model

    model.load_state_dict(best_model_state)

    torch.save(
        model.state_dict(),
        os.path.join(model_dir, "best_model.pth")
    )

    # Final test evaluation

    (
        test_loss,
        test_accuracy,
        test_precision,
        test_recall,
        test_f1,
        actuals,
        predictions
    ) = evaluate(model, test_loader, criterion)

    print("\n========== FINAL TEST RESULTS ==========")

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Accuracy: {test_accuracy:.4f}")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall: {test_recall:.4f}")
    print(f"F1 Score: {test_f1:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            actuals,
            predictions,
            labels=[0, 1],
            target_names=["Negative", "Positive"],
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(actuals, predictions))

    # Save configuration

    config = {
        "model_name": model_name,
        "input_size": int(X_train.shape[1]),
        "hidden_sizes": HIDDEN_SIZES,
        "dropout": DROPOUT,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "best_validation_f1": float(best_val_f1)
    }

    with open(
        os.path.join(model_dir, "best_config.json"),
        "w"
    ) as file:

        json.dump(config, file, indent=4)

    # Save metrics

    metrics = {
        "test_loss": float(test_loss),
        "accuracy": float(test_accuracy),
        "precision": float(test_precision),
        "recall": float(test_recall),
        "f1_score": float(test_f1),
        "best_validation_f1": float(best_val_f1)
    }

    with open(
        os.path.join(model_dir, "test_metrics.json"),
        "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    # Save training history

    with open(
        os.path.join(model_dir, "training_history.json"),
        "w"
    ) as file:

        json.dump(history, file, indent=4)

    print("\nModel saved in:", model_dir)

    return metrics


# ==========================================
# 6. RUN CBOW AND SKIP-GRAM
# ==========================================

if __name__ == "__main__":

    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)

    if device.type == "mps":
        torch.mps.manual_seed(RANDOM_STATE)

    cbow_metrics = train_word2vec_model(
        model_name="word2vec_cbow",
        train_file="X_cbow_train.npy",
        test_file="X_cbow_test.npy"
    )

    skipgram_metrics = train_word2vec_model(
        model_name="word2vec_skipgram",
        train_file="X_skipgram_train.npy",
        test_file="X_skipgram_test.npy"
    )

    # Final comparison

    print("\n" + "=" * 60)
    print("WORD2VEC MODEL COMPARISON")
    print("=" * 60)

    print("\nCBOW:")
    print("Accuracy:", round(cbow_metrics["accuracy"], 4))
    print("F1 Score:", round(cbow_metrics["f1_score"], 4))

    print("\nSkip-gram:")
    print("Accuracy:", round(skipgram_metrics["accuracy"], 4))
    print("F1 Score:", round(skipgram_metrics["f1_score"], 4))

    print("\nWord2Vec training completed!")
