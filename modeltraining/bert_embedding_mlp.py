
import os
import json
import numpy as np
import torch
import torch.nn as nn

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
import joblib


# ---------------------------------
# 1. CONFIGURATION
# ---------------------------------

BATCH_SIZE = 128
EPOCHS = 20
LEARNING_RATE = 0.001
PATIENCE = 4
RANDOM_STATE = 42

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPLIT_DIR = os.path.join(BASE_DIR, "data", "splits")
MODEL_DIR = os.path.join(BASE_DIR, "models", "bert_embedding_mlp")

os.makedirs(MODEL_DIR, exist_ok=True)

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)


# ---------------------------------
# 2. LOAD EXISTING BERT EMBEDDINGS
# ---------------------------------

X_train = np.load(
    os.path.join(SPLIT_DIR, "X_bert_train.npy")
)

X_test = np.load(
    os.path.join(SPLIT_DIR, "X_bert_test.npy")
)

y_train = np.load(
    os.path.join(SPLIT_DIR, "y_train.npy"),
    allow_pickle=True
)

y_test = np.load(
    os.path.join(SPLIT_DIR, "y_test.npy"),
    allow_pickle=True
)

print("\nData loaded successfully")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


# ---------------------------------
# 3. CONVERT LABELS INTO NUMBERS
# ---------------------------------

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


# ---------------------------------
# 4. TRAIN / VALIDATION SPLIT
# ---------------------------------

X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.10,
    random_state=RANDOM_STATE,
    stratify=y_train
)

print("\nAfter validation split:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# ---------------------------------
# 5. FEATURE SCALING
# ---------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

joblib.dump(
    scaler,
    os.path.join(MODEL_DIR, "scaler.pkl")
)


# ---------------------------------
# 6. CONVERT TO PYTORCH TENSORS
# ---------------------------------

X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_val = torch.tensor(y_val, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ---------------------------------
# 7. BUILD NEURAL NETWORK
# ---------------------------------

class BERTEmbeddingMLP(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.network(x)


model = BERTEmbeddingMLP(
    input_size=X_train.shape[1]
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nNeural Network:")
print(model)


# ---------------------------------
# 8. TRAINING FUNCTION
# ---------------------------------

def train_one_epoch():

    model.train()

    total_loss = 0

    for inputs, labels in train_loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


# ---------------------------------
# 9. EVALUATION FUNCTION
# ---------------------------------

def evaluate(loader):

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


# ---------------------------------
# 10. MODEL TRAINING
# ---------------------------------

best_val_f1 = 0
patience_counter = 0
history = []

print("\nStarting Neural Network Training...\n")

for epoch in range(EPOCHS):

    train_loss = train_one_epoch()

    (
        val_loss,
        val_accuracy,
        val_precision,
        val_recall,
        val_f1,
        _,
        _
    ) = evaluate(val_loader)

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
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

        torch.save(
            model.state_dict(),
            os.path.join(MODEL_DIR, "best_model.pth")
        )

        print("Best model saved!")

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered.")
        break


# ---------------------------------
# 11. LOAD BEST MODEL
# ---------------------------------

model.load_state_dict(
    torch.load(
        os.path.join(MODEL_DIR, "best_model.pth"),
        map_location=device
    )
)

# ---------------------------------
# 12. FINAL TEST EVALUATION
# ---------------------------------

(
    test_loss,
    test_accuracy,
    test_precision,
    test_recall,
    test_f1,
    actuals,
    predictions
) = evaluate(test_loader)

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
        target_names=["Negative", "Positive"]
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(actuals, predictions))


# ---------------------------------
# 13. SAVE RESULTS
# ---------------------------------

results = {
    "test_loss": float(test_loss),
    "accuracy": float(test_accuracy),
    "precision": float(test_precision),
    "recall": float(test_recall),
    "f1_score": float(test_f1),
    "best_validation_f1": float(best_val_f1)
}

with open(
    os.path.join(MODEL_DIR, "test_metrics.json"),
    "w"
) as file:

    json.dump(results, file, indent=4)

with open(
    os.path.join(MODEL_DIR, "training_history.json"),
    "w"
) as file:

    json.dump(history, file, indent=4)

print("\nTraining completed!")
print("Model and evaluation results saved in:", MODEL_DIR)
