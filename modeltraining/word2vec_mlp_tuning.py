
import os
import json
import random
import numpy as np
import pandas as pd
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
    confusion_matrix,
    classification_report
)

# -----------------------------
# 1. CONFIGURATION
# -----------------------------

RANDOM_STATE = 42
MAX_EPOCHS = 15
PATIENCE = 3

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPLIT_DIR = os.path.join(BASE_DIR, "data", "splits")
MODEL_DIR = os.path.join(BASE_DIR, "models")

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", DEVICE)

# Six configurations to compare
CONFIGS = [
    {"hidden_sizes": [256, 128], "dropout": 0.3, "lr": 0.001, "batch_size": 64},
    {"hidden_sizes": [256, 128], "dropout": 0.2, "lr": 0.001, "batch_size": 64},
    {"hidden_sizes": [256, 128], "dropout": 0.4, "lr": 0.001, "batch_size": 64},
    {"hidden_sizes": [512, 256], "dropout": 0.3, "lr": 0.001, "batch_size": 64},
    {"hidden_sizes": [256, 128], "dropout": 0.3, "lr": 0.0005, "batch_size": 64},
    {"hidden_sizes": [256, 128], "dropout": 0.3, "lr": 0.001, "batch_size": 128},
]


# -----------------------------
# 2. REPRODUCIBILITY
# -----------------------------

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# -----------------------------
# 3. MODEL
# -----------------------------

class SentimentMLP(nn.Module):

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


# -----------------------------
# 4. LOAD DATA
# -----------------------------

def load_data(model_type):

    X_train = np.load(
        os.path.join(SPLIT_DIR, f"X_{model_type}_train.npy")
    )

    X_test = np.load(
        os.path.join(SPLIT_DIR, f"X_{model_type}_test.npy")
    )

    y_train = np.load(
        os.path.join(SPLIT_DIR, "y_train.npy"),
        allow_pickle=True
    )

    y_test = np.load(
        os.path.join(SPLIT_DIR, "y_test.npy"),
        allow_pickle=True
    )

    label_map = {"negative": 0, "positive": 1}

    y_train = np.array([label_map[str(y).lower()] for y in y_train])
    y_test = np.array([label_map[str(y).lower()] for y in y_test])

    return X_train, X_test, y_train, y_test


# -----------------------------
# 5. TRAIN ONE CONFIGURATION
# -----------------------------

def train_model(model, train_loader, optimizer, criterion):

    model.train()
    total_loss = 0

    for batch_X, batch_y in train_loader:

        batch_X = batch_X.to(DEVICE)
        batch_y = batch_y.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


# -----------------------------
# 6. PREDICTION
# -----------------------------

def predict(model, X):

    model.eval()
    predictions = []

    with torch.no_grad():

        X_tensor = torch.tensor(
            X, dtype=torch.float32
        ).to(DEVICE)

        outputs = model(X_tensor)
        predicted = torch.argmax(outputs, dim=1)

        predictions = predicted.cpu().numpy()

    return predictions


# -----------------------------
# 7. TUNE ONE MODEL
# -----------------------------

def tune_model(model_type):

    print("\n" + "=" * 55)
    print(f"STARTING {model_type.upper()} HYPERPARAMETER TUNING")
    print("=" * 55)

    X_train, X_test, y_train, y_test = load_data(model_type)

    # Split training data into training and validation
    X_subtrain, X_val, y_subtrain, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.10,
        random_state=RANDOM_STATE,
        stratify=y_train
    )

    best_val_f1 = -1
    best_config = None
    best_epoch = None
    tuning_results = []

    # Try all configurations
    for config_number, config in enumerate(CONFIGS, start=1):

        print(f"\nConfiguration {config_number}/{len(CONFIGS)}")
        print(config)

        set_seed(RANDOM_STATE)

        # Scale using subtraining data only
        scaler = StandardScaler()

        X_subtrain_scaled = scaler.fit_transform(X_subtrain)
        X_val_scaled = scaler.transform(X_val)

        train_dataset = TensorDataset(
            torch.tensor(X_subtrain_scaled, dtype=torch.float32),
            torch.tensor(y_subtrain, dtype=torch.long)
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=config["batch_size"],
            shuffle=True
        )

        model = SentimentMLP(
            input_size=X_train.shape[1],
            hidden_sizes=config["hidden_sizes"],
            dropout=config["dropout"]
        ).to(DEVICE)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config["lr"]
        )

        criterion = nn.CrossEntropyLoss()

        config_best_f1 = -1
        config_best_epoch = 0
        patience_counter = 0

        for epoch in range(1, MAX_EPOCHS + 1):

            train_loss = train_model(
                model, train_loader, optimizer, criterion
            )

            val_predictions = predict(model, X_val_scaled)

            val_f1 = f1_score(
                y_val,
                val_predictions,
                zero_division=0
            )

            print(
                f"Epoch {epoch:02d} | "
                f"Loss: {train_loss:.4f} | "
                f"Validation F1: {val_f1:.4f}"
            )

            if val_f1 > config_best_f1:

                config_best_f1 = val_f1
                config_best_epoch = epoch
                patience_counter = 0

            else:
                patience_counter += 1

            if patience_counter >= PATIENCE:
                print("Early stopping.")
                break

        tuning_results.append({
            "configuration": config_number,
            "hidden_sizes": str(config["hidden_sizes"]),
            "dropout": config["dropout"],
            "learning_rate": config["lr"],
            "batch_size": config["batch_size"],
            "best_epoch": config_best_epoch,
            "validation_f1": config_best_f1
        })

        print(f"Best validation F1: {config_best_f1:.4f}")

        if config_best_f1 > best_val_f1:

            best_val_f1 = config_best_f1
            best_config = config.copy()
            best_epoch = config_best_epoch

    # -----------------------------
    # 8. SAVE TUNING RESULTS
    # -----------------------------

    output_dir = os.path.join(
        MODEL_DIR,
        f"word2vec_{model_type}_tuning"
    )

    os.makedirs(output_dir, exist_ok=True)

    results_df = pd.DataFrame(tuning_results)

    results_df.to_csv(
        os.path.join(output_dir, "tuning_results.csv"),
        index=False
    )

    print("\nBest configuration:")
    print(best_config)
    print("Best validation F1:", round(best_val_f1, 4))
    print("Best epoch:", best_epoch)

    # -----------------------------
    # 9. RETRAIN ON FULL TRAINING DATA
    # -----------------------------

    print("\nRetraining best configuration on full training data...")

    set_seed(RANDOM_STATE)

    final_scaler = StandardScaler()

    X_train_scaled = final_scaler.fit_transform(X_train)
    X_test_scaled = final_scaler.transform(X_test)

    final_dataset = TensorDataset(
        torch.tensor(X_train_scaled, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )

    final_loader = DataLoader(
        final_dataset,
        batch_size=best_config["batch_size"],
        shuffle=True
    )

    final_model = SentimentMLP(
        input_size=X_train.shape[1],
        hidden_sizes=best_config["hidden_sizes"],
        dropout=best_config["dropout"]
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        final_model.parameters(),
        lr=best_config["lr"]
    )

    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, best_epoch + 1):

        loss = train_model(
            final_model,
            final_loader,
            optimizer,
            criterion
        )

        print(
            f"Final training epoch {epoch}/{best_epoch} | "
            f"Loss: {loss:.4f}"
        )

    # -----------------------------
    # 10. FINAL TEST EVALUATION
    # -----------------------------

    test_predictions = predict(final_model, X_test_scaled)

    accuracy = accuracy_score(y_test, test_predictions)
    precision = precision_score(y_test, test_predictions, zero_division=0)
    recall = recall_score(y_test, test_predictions, zero_division=0)
    f1 = f1_score(y_test, test_predictions, zero_division=0)

    metrics = {
        "model": model_type,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "best_validation_f1": best_val_f1,
        "best_epoch": best_epoch,
        "confusion_matrix": confusion_matrix(
            y_test, test_predictions
        ).tolist(),
        "classification_report": classification_report(
            y_test,
            test_predictions,
            target_names=["Negative", "Positive"],
            output_dict=True
        )
    }

    torch.save(
        final_model.state_dict(),
        os.path.join(output_dir, "best_model.pth")
    )

    import joblib

    joblib.dump(
        final_scaler,
        os.path.join(output_dir, "best_scaler.pkl")
    )

    with open(
        os.path.join(output_dir, "best_config.json"), "w"
    ) as file:
        json.dump(best_config, file, indent=4)

    with open(
        os.path.join(output_dir, "final_test_metrics.json"), "w"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nFINAL TEST RESULTS")
    print("------------------")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        test_predictions,
        target_names=["Negative", "Positive"]
    ))

    print(f"\nSaved results in: {output_dir}")

    return metrics


# -----------------------------
# 11. RUN CBOW AND SKIP-GRAM
# -----------------------------

if __name__ == "__main__":

    cbow_metrics = tune_model("cbow")
    skipgram_metrics = tune_model("skipgram")

    comparison = pd.DataFrame([
        cbow_metrics,
        skipgram_metrics
    ])

    comparison = comparison[
        ["model", "accuracy", "precision", "recall", "f1_score"]
    ]

    comparison.to_csv(
        os.path.join(MODEL_DIR, "word2vec_tuned_comparison.csv"),
        index=False
    )

    print("\n" + "=" * 55)
    print("CBOW vs SKIP-GRAM — TUNED MODEL COMPARISON")
    print("=" * 55)

    print(comparison.to_string(index=False))
