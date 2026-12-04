
import os
import json
import copy
import csv
import random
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

RANDOM_STATE = 42
PATIENCE = 3
MAX_EPOCHS = 15

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPLIT_DIR = os.path.join(BASE_DIR, "data", "splits")
OUTPUT_DIR = os.path.join(BASE_DIR, "models", "bert_mlp_tuning")

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)


# ---------------------------------
# 2. HYPERPARAMETER COMBINATIONS
# ---------------------------------

experiments = [
    {
        "name": "Experiment_1",
        "hidden_sizes": [256, 128],
        "dropout": 0.3,
        "learning_rate": 0.001,
        "batch_size": 128
    },
    {
        "name": "Experiment_2",
        "hidden_sizes": [256, 128],
        "dropout": 0.2,
        "learning_rate": 0.001,
        "batch_size": 128
    },
    {
        "name": "Experiment_3",
        "hidden_sizes": [256, 128],
        "dropout": 0.4,
        "learning_rate": 0.001,
        "batch_size": 128
    },
    {
        "name": "Experiment_4",
        "hidden_sizes": [256, 128],
        "dropout": 0.3,
        "learning_rate": 0.0005,
        "batch_size": 128
    },
    {
        "name": "Experiment_5",
        "hidden_sizes": [512, 256],
        "dropout": 0.3,
        "learning_rate": 0.001,
        "batch_size": 128
    },
    {
        "name": "Experiment_6",
        "hidden_sizes": [256, 128],
        "dropout": 0.3,
        "learning_rate": 0.001,
        "batch_size": 64
    }
]


# ---------------------------------
# 3. LOAD EXISTING BERT EMBEDDINGS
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

print("\nData loaded successfully")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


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

print("\nTraining:", X_train.shape)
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
    os.path.join(OUTPUT_DIR, "best_scaler.pkl")
)


# ---------------------------------
# 6. CONVERT TO TENSORS
# ---------------------------------

X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_val = torch.tensor(y_val, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)


# ---------------------------------
# 7. NEURAL NETWORK MODEL
# ---------------------------------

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


# ---------------------------------
# 8. EVALUATION FUNCTION
# ---------------------------------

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

    avg_loss = total_loss / len(loader)

    return avg_loss, accuracy, precision, recall, f1, actuals, predictions


# ---------------------------------
# 9. RUN HYPERPARAMETER EXPERIMENTS
# ---------------------------------

results = []

overall_best_f1 = -1
overall_best_state = None
overall_best_config = None

input_size = X_train.shape[1]

for config in experiments:

    print("\n" + "=" * 55)
    print("Running:", config["name"])
    print("Configuration:", config)
    print("=" * 55)

    # Reproducibility
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)

    if device.type == "mps":
        torch.mps.manual_seed(RANDOM_STATE)

    # Create model
    model = BERTEmbeddingMLP(
        input_size=input_size,
        hidden_sizes=config["hidden_sizes"],
        dropout=config["dropout"]
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"]
    )

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=config["batch_size"],
        shuffle=True
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=config["batch_size"],
        shuffle=False
    )

    best_config_f1 = -1
    best_config_state = None
    patience_counter = 0

    # Training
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

        print(
            f"Epoch {epoch + 1}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f} | "
            f"Val F1: {val_f1:.4f}"
        )

        # Save best epoch for this configuration
        if val_f1 > best_config_f1:

            best_config_f1 = val_f1

            best_config_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("Early stopping for", config["name"])
            break

    # Store experiment result
    results.append({
        "experiment": config["name"],
        "hidden_sizes": str(config["hidden_sizes"]),
        "dropout": config["dropout"],
        "learning_rate": config["learning_rate"],
        "batch_size": config["batch_size"],
        "best_validation_f1": best_config_f1
    })

    print(
        f"\n{config['name']} Best Validation F1: "
        f"{best_config_f1:.4f}"
    )

    # Compare with overall best configuration
    if best_config_f1 > overall_best_f1:

        overall_best_f1 = best_config_f1
        overall_best_state = copy.deepcopy(best_config_state)
        overall_best_config = config.copy()

        print("New overall best configuration!")


# ---------------------------------
# 10. SAVE EXPERIMENT RESULTS
# ---------------------------------

results_path = os.path.join(
    OUTPUT_DIR,
    "tuning_results.csv"
)

with open(results_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


# ---------------------------------
# 11. SAVE BEST MODEL
# ---------------------------------

best_model = BERTEmbeddingMLP(
    input_size=input_size,
    hidden_sizes=overall_best_config["hidden_sizes"],
    dropout=overall_best_config["dropout"]
).to(device)

best_model.load_state_dict(overall_best_state)

torch.save(
    best_model.state_dict(),
    os.path.join(OUTPUT_DIR, "best_model.pth")
)

with open(
    os.path.join(OUTPUT_DIR, "best_config.json"),
    "w"
) as file:

    json.dump(
        {
            **overall_best_config,
            "best_validation_f1": overall_best_f1
        },
        file,
        indent=4
    )


# ---------------------------------
# 12. FINAL TEST EVALUATION
# ---------------------------------

test_loader = DataLoader(
    TensorDataset(X_test, y_test),
    batch_size=128,
    shuffle=False
)

criterion = nn.CrossEntropyLoss()

(
    test_loss,
    test_accuracy,
    test_precision,
    test_recall,
    test_f1,
    actuals,
    predictions
) = evaluate(best_model, test_loader, criterion)

print("\n" + "=" * 55)
print("BEST HYPERPARAMETER CONFIGURATION")
print("=" * 55)

print(json.dumps(overall_best_config, indent=4))
print(f"Best Validation F1: {overall_best_f1:.4f}")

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
# 13. SAVE FINAL METRICS
# ---------------------------------

final_metrics = {
    "test_loss": float(test_loss),
    "accuracy": float(test_accuracy),
    "precision": float(test_precision),
    "recall": float(test_recall),
    "f1_score": float(test_f1),
    "best_validation_f1": float(overall_best_f1)
}

with open(
    os.path.join(OUTPUT_DIR, "final_test_metrics.json"),
    "w"
) as file:

    json.dump(final_metrics, file, indent=4)


print("\nHyperparameter tuning completed!")
print("Results saved in:", OUTPUT_DIR)
