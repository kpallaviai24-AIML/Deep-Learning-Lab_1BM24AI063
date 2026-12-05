
# ============================================================
# PROGRAM 6
# Experiment 1: Synthetic Memory Task
# Comparing SimpleRNN, LSTM and GRU
# ============================================================

import os
import time
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


# ============================================================
# 1. REPRODUCIBILITY AND CONFIGURATION
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")

OUTPUT_DIR = "SELF_LEARNING_LAB_PROGRAM_6/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

HIDDEN_SIZE = 64
LEARNING_RATE = 0.003
EPOCHS = 20
BATCH_SIZE = 64

print("=" * 60)
print("PROGRAM 6 - SYNTHETIC MEMORY TASK")
print("=" * 60)

print("Device:", DEVICE)
print("Hidden Size:", HIDDEN_SIZE)
print("Learning Rate:", LEARNING_RATE)
print("Epochs:", EPOCHS)


# ============================================================
# 2. GENERATE SYNTHETIC MEMORY DATASET
# ============================================================

def generate_memory_data(number_of_samples, sequence_length):
    """
    Generates a synthetic memory dataset.

    First time step:
        Contains a binary bit encoded as -1 or +1.

    Remaining time steps:
        Contain zeros.

    Target:
        The original binary bit (0 or 1).
    """

    bits = np.random.randint(
        0,
        2,
        size=(number_of_samples, 1)
    ).astype(np.float32)

    X = np.zeros(
        (number_of_samples, sequence_length, 1),
        dtype=np.float32
    )

    # Encode 0 as -1 and 1 as +1
    X[:, 0, 0] = bits[:, 0] * 2 - 1

    y = bits[:, 0].astype(np.int64)

    return torch.tensor(X), torch.tensor(y)


# ============================================================
# 3. DEFINE RECURRENT NEURAL NETWORK MODELS
# ============================================================

class MemoryModel(nn.Module):

    def __init__(self, model_type, hidden_size=HIDDEN_SIZE):

        super().__init__()

        self.model_type = model_type

        if model_type == "SimpleRNN":

            self.rnn = nn.RNN(
                input_size=1,
                hidden_size=hidden_size,
                batch_first=True,
                nonlinearity="tanh"
            )

        elif model_type == "LSTM":

            self.rnn = nn.LSTM(
                input_size=1,
                hidden_size=hidden_size,
                batch_first=True
            )

        elif model_type == "GRU":

            self.rnn = nn.GRU(
                input_size=1,
                hidden_size=hidden_size,
                batch_first=True
            )

        else:

            raise ValueError(
                "Unknown model type: " + model_type
            )

        self.fc = nn.Linear(hidden_size, 2)

    def forward(self, x):

        output = self.rnn(x)

        if self.model_type == "LSTM":

            # LSTM returns:
            # output, (hidden_state, cell_state)

            hidden_state = output[1][0]

        else:

            # SimpleRNN and GRU return:
            # output, hidden_state

            hidden_state = output[1]

        # Select the last recurrent layer
        hidden = hidden_state[-1]

        prediction = self.fc(hidden)

        return prediction


# ============================================================
# 4. COUNT TRAINABLE PARAMETERS
# ============================================================

def count_parameters(model):

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


# ============================================================
# 5. TRAIN THE MODEL
# ============================================================

def train_model(model, train_loader, epochs=EPOCHS):

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    start_time = time.perf_counter()

    for epoch in range(epochs):

        model.train()

        total_loss = 0.0

        for inputs, targets in train_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            # Clear previous gradients
            optimizer.zero_grad()

            # Forward propagation
            outputs = model(inputs)

            # Calculate classification loss
            loss = criterion(outputs, targets)

            # Backpropagation through time
            loss.backward()

            # Update model parameters
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"| Loss: {average_loss:.6f}"
        )

    training_time = time.perf_counter() - start_time

    return training_time


# ============================================================
# 6. EVALUATE MODEL ACCURACY
# ============================================================

def evaluate_model(model, test_loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for inputs, targets in test_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            outputs = model(inputs)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct += (
                predictions == targets
            ).sum().item()

            total += targets.size(0)

    accuracy = 100.0 * correct / total

    return accuracy


# ============================================================
# 7. RUN SYNTHETIC MEMORY EXPERIMENT
# ============================================================

def run_memory_experiment():

    model_types = [
        "SimpleRNN",
        "LSTM",
        "GRU"
    ]

    sequence_lengths = [
        10,
        30,
        60
    ]

    results = []

    for sequence_length in sequence_lengths:

        print("\n" + "=" * 60)
        print("SEQUENCE LENGTH:", sequence_length)
        print("=" * 60)

        # Generate training data
        X_train, y_train = generate_memory_data(
            3000,
            sequence_length
        )

        # Generate testing data
        X_test, y_test = generate_memory_data(
            1000,
            sequence_length
        )

        train_dataset = TensorDataset(
            X_train,
            y_train
        )

        test_dataset = TensorDataset(
            X_test,
            y_test
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=128,
            shuffle=False
        )

        for model_type in model_types:

            print("\nTraining Model:", model_type)

            # Reset model initialization seed
            torch.manual_seed(SEED)

            model = MemoryModel(
                model_type,
                hidden_size=HIDDEN_SIZE
            ).to(DEVICE)

            parameter_count = count_parameters(model)

            # Train model
            training_time = train_model(
                model,
                train_loader,
                epochs=EPOCHS
            )

            # Evaluate model
            accuracy = evaluate_model(
                model,
                test_loader
            )

            print("\nModel:", model_type)

            print(
                "Accuracy:",
                round(accuracy, 2),
                "%"
            )

            print(
                "Training Time:",
                round(training_time, 2),
                "seconds"
            )

            print(
                "Trainable Parameters:",
                parameter_count
            )

            results.append({

                "Sequence_Length": sequence_length,

                "Model": model_type,

                "Accuracy": accuracy,

                "Training_Time": training_time,

                "Parameters": parameter_count

            })

    # ========================================================
    # 8. SAVE EXPERIMENT RESULTS
    # ========================================================

    results_df = pd.DataFrame(results)

    csv_path = os.path.join(
        OUTPUT_DIR,
        "synthetic_memory_results.csv"
    )

    results_df.to_csv(
        csv_path,
        index=False
    )

    print("\n" + "=" * 60)
    print("FINAL SYNTHETIC MEMORY TASK RESULTS")
    print("=" * 60)

    print(
        results_df.to_string(index=False)
    )

    # ========================================================
    # 9. PLOT ACCURACY COMPARISON
    # ========================================================

    plt.figure(figsize=(10, 6))

    for model_type in model_types:

        model_data = results_df[
            results_df["Model"] == model_type
        ]

        plt.plot(
            model_data["Sequence_Length"],
            model_data["Accuracy"],
            marker="o",
            linewidth=2,
            label=model_type
        )

    plt.xlabel(
        "Sequence Length",
        fontsize=12
    )

    plt.ylabel(
        "Accuracy (%)",
        fontsize=12
    )

    plt.title(
        "Synthetic Memory Task - Model Accuracy",
        fontsize=14
    )

    plt.xticks(sequence_lengths)

    plt.ylim(0, 105)

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "synthetic_memory_accuracy.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ========================================================
    # 10. PLOT TRAINING TIME COMPARISON
    # ========================================================

    plt.figure(figsize=(10, 6))

    for model_type in model_types:

        model_data = results_df[
            results_df["Model"] == model_type
        ]

        plt.plot(
            model_data["Sequence_Length"],
            model_data["Training_Time"],
            marker="o",
            linewidth=2,
            label=model_type
        )

    plt.xlabel(
        "Sequence Length",
        fontsize=12
    )

    plt.ylabel(
        "Training Time (seconds)",
        fontsize=12
    )

    plt.title(
        "Synthetic Memory Task - Training Time Comparison",
        fontsize=14
    )

    plt.xticks(sequence_lengths)

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "memory_delay_comparison.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ========================================================
    # 11. EXPERIMENT SUMMARY
    # ========================================================

    print("\n" + "=" * 60)
    print("EXPERIMENT 1 COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    print("Results CSV:", csv_path)

    print(
        "Accuracy Graph: synthetic_memory_accuracy.png"
    )

    print(
        "Training Time Graph: memory_delay_comparison.png"
    )


# ============================================================
# 12. MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    run_memory_experiment()
