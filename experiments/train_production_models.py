"""Train the inference models used by the TRAP-FL web application.

This is intentionally separate from ``runner.py``: runner.py compares several
federated-learning strategies on small random subsets, whereas this command
trains the actual live and manual-prediction models using every training row.
"""

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from data_processing.dataset import ensure_data_exists, preprocess_data
from models.base_model import get_model


BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(X_train, y_train, input_dim, epochs, batch_size, device):
    model = get_model(input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    criterion = nn.BCELoss()
    dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).view(-1, 1),
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(labels)
        print(f"Epoch {epoch}/{epochs} - loss: {running_loss / len(dataset):.5f}")

    return model.cpu()


def evaluate(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        probabilities = model(torch.tensor(X_test, dtype=torch.float32)).numpy().ravel()
    predicted = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_test, predicted)), 6),
        "precision": round(float(precision_score(y_test, predicted, zero_division=0)), 6),
        "recall": round(float(recall_score(y_test, predicted, zero_division=0)), 6),
        "f1": round(float(f1_score(y_test, predicted, zero_division=0)), 6),
    }


def main():
    parser = argparse.ArgumentParser(description="Train full and manual TRAP-FL inference models.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    set_seed(args.seed)
    os.makedirs(MODEL_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_path, test_path = ensure_data_exists()
    dataset_name = os.path.basename(train_path)
    print(f"Training on {device} with dataset {dataset_name}...")
    full_data, manual_data = preprocess_data(train_path, test_path)
    X_train, y_train, X_test, y_test = full_data
    X_train_8, y_train_8, X_test_8, y_test_8 = manual_data

    print(f"Training live IDS/IPS model on {len(y_train)} rows with {X_train.shape[1]} features...")
    full_model = train_model(X_train, y_train, X_train.shape[1], args.epochs, args.batch_size, device)
    full_metrics = evaluate(full_model, X_test, y_test)
    torch.save(full_model.state_dict(), os.path.join(MODEL_DIR, "trap_fl_model.pth"))

    print(f"Training manual-input model on {len(y_train_8)} rows with {X_train_8.shape[1]} features...")
    manual_model = train_model(X_train_8, y_train_8, X_train_8.shape[1], args.epochs, args.batch_size, device)
    manual_metrics = evaluate(manual_model, X_test_8, y_test_8)
    torch.save(manual_model.state_dict(), os.path.join(MODEL_DIR, "manual_model.pth"))

    metadata = {
        "dataset": dataset_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "input_features": int(X_train.shape[1]),
        "manual_features": int(X_train_8.shape[1]),
        "threshold": 0.5,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "device": str(device),
        "live_model_metrics": full_metrics,
        "manual_model_metrics": manual_metrics,
    }
    metadata_path = os.path.join(MODEL_DIR, "production_model_metrics.json")
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("Saved trained models and metrics:")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
