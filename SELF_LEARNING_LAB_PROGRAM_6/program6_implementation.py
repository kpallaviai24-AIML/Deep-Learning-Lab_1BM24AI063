
# ============================================================
# PROGRAM 6
# SimpleRNN, LSTM and GRU
# Synthetic Memory, Gradient Analysis and IMDb Sentiment
# ============================================================

import os
import re
import time
import random
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.nn.utils.rnn import (
    pad_sequence,
    pack_padded_sequence
)
from torch.utils.data import TensorDataset, DataLoader, Dataset

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# ============================================================
# 1. CONFIGURATION AND REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "aclImdb"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HIDDEN_SIZE = 64
LEARNING_RATE = 0.003
MEMORY_EPOCHS = 20
BATCH_SIZE = 64

# IMDb settings
MAX_VOCAB_SIZE = 20000
MAX_SEQUENCE_LENGTH = 200
SENTIMENT_EPOCHS = 3
SENTIMENT_BATCH_SIZE = 64

# Set to None to use all available IMDb training/testing reviews.
# Smaller subsets are faster on a CPU.
MAX_TRAIN_REVIEWS = 6000
MAX_TEST_REVIEWS = 2000

print("=" * 65)
print("PROGRAM 6: RECURRENT NEURAL NETWORK EXPERIMENTS")
print("=" * 65)
print("Device:", DEVICE)
print("Output folder:", OUTPUT_DIR)


# ============================================================
# 2. COMMON UTILITY FUNCTIONS
# ============================================================

def count_parameters(model):
    """Count all trainable model parameters."""
    return sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )


def save_dataframe(data, filename):
    """Save a DataFrame inside the output folder."""
    path = OUTPUT_DIR / filename
    pd.DataFrame(data).to_csv(path, index=False)
    print("Saved:", path)


# ============================================================
# EXPERIMENT 1: SYNTHETIC MEMORY TASK
# ============================================================

def generate_memory_data(number_of_samples, sequence_length):
    """
    First time step contains a binary bit encoded as -1 or +1.
    All later time steps contain zero.
    Target is the original binary bit.
    """

    bits = np.random.randint(
        0, 2, size=(number_of_samples, 1)
    ).astype(np.float32)

    X = np.zeros(
        (number_of_samples, sequence_length, 1),
        dtype=np.float32
    )

    X[:, 0, 0] = bits[:, 0] * 2 - 1
    y = bits[:, 0].astype(np.int64)

    return torch.tensor(X), torch.tensor(y)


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
            raise ValueError("Unknown model type: " + model_type)

        self.fc = nn.Linear(hidden_size, 2)

    def forward(self, x):
        output = self.rnn(x)

        if self.model_type == "LSTM":
            hidden_state = output[1][0]
        else:
            hidden_state = output[1]

        hidden = hidden_state[-1]
        return self.fc(hidden)


def train_memory_model(model, loader, epochs=MEMORY_EPOCHS):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )

    start = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for inputs, targets in loader:
            optimizer.zero_grad()

            predictions = model(inputs)
            loss = criterion(predictions, targets)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"| Loss: {total_loss / len(loader):.5f}"
        )

    return time.perf_counter() - start


def evaluate_memory_model(model, loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in loader:
            predictions = model(inputs).argmax(dim=1)
            correct += (predictions == targets).sum().item()
            total += targets.size(0)

    return 100 * correct / total


def run_memory_experiment():
    print("\n" + "=" * 65)
    print("EXPERIMENT 1: SYNTHETIC MEMORY TASK")
    print("=" * 65)

    model_types = ["SimpleRNN", "LSTM", "GRU"]
    sequence_lengths = [10, 30, 60]
    results = []

    for sequence_length in sequence_lengths:
        print("\nSequence length:", sequence_length)

        X_train, y_train = generate_memory_data(
            3000, sequence_length
        )
        X_test, y_test = generate_memory_data(
            1000, sequence_length
        )

        train_loader = DataLoader(
            TensorDataset(X_train, y_train),
            batch_size=BATCH_SIZE,
            shuffle=True
        )

        test_loader = DataLoader(
            TensorDataset(X_test, y_test),
            batch_size=128
        )

        for model_type in model_types:
            print("\nTraining:", model_type)
            torch.manual_seed(SEED)

            model = MemoryModel(model_type)
            parameters = count_parameters(model)

            training_time = train_memory_model(
                model, train_loader
            )

            accuracy = evaluate_memory_model(
                model, test_loader
            )

            print("Accuracy:", round(accuracy, 2), "%")
            print("Training time:", round(training_time, 2), "seconds")
            print("Parameters:", parameters)

            results.append({
                "Experiment": "Synthetic Memory",
                "Sequence_Length": sequence_length,
                "Model": model_type,
                "Accuracy": accuracy,
                "Training_Time": training_time,
                "Parameters": parameters
            })

    df = pd.DataFrame(results)
    df.to_csv(
        OUTPUT_DIR / "synthetic_memory_results.csv",
        index=False
    )

    # Accuracy graph
    plt.figure(figsize=(9, 5))

    for model_type in model_types:
        part = df[df["Model"] == model_type]
        plt.plot(
            part["Sequence_Length"],
            part["Accuracy"],
            marker="o",
            label=model_type
        )

    plt.xlabel("Sequence Length")
    plt.ylabel("Accuracy (%)")
    plt.title("Synthetic Memory - Accuracy Comparison")
    plt.xticks(sequence_lengths)
    plt.ylim(0, 105)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "synthetic_memory_accuracy.png",
        dpi=300
    )
    plt.close()

    # Training time graph
    plt.figure(figsize=(9, 5))

    for model_type in model_types:
        part = df[df["Model"] == model_type]
        plt.plot(
            part["Sequence_Length"],
            part["Training_Time"],
            marker="o",
            label=model_type
        )

    plt.xlabel("Sequence Length")
    plt.ylabel("Training Time (seconds)")
    plt.title("Synthetic Memory - Training Time Comparison")
    plt.xticks(sequence_lengths)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "memory_delay_comparison.png",
        dpi=300
    )
    plt.close()

    print("\nExperiment 1 completed.")
    return results


# ============================================================
# EXPERIMENT 2: VANISHING AND EXPLODING GRADIENTS
# ============================================================

def run_gradient_experiment():
    print("\n" + "=" * 65)
    print("EXPERIMENT 2: GRADIENT ANALYSIS")
    print("=" * 65)

    # A simplified recurrent relationship:
    # h(t) = weight * h(t-1)
    #
    # Gradient magnitude across time is proportional to:
    # |weight| ** number_of_steps
    #
    # Weight below 1 demonstrates vanishing gradients.
    # Weight above 1 demonstrates exploding gradients.

    steps = np.arange(0, 31)

    vanishing_weight = 0.5
    exploding_weight = 1.5

    vanishing_gradients = vanishing_weight ** steps
    exploding_gradients = exploding_weight ** steps

    # Vanishing gradient graph
    plt.figure(figsize=(9, 5))
    plt.plot(
        steps,
        vanishing_gradients,
        marker="o",
        label="Weight = 0.5"
    )
    plt.xlabel("Number of Recurrent Steps")
    plt.ylabel("Gradient Magnitude")
    plt.title("Vanishing Gradient Demonstration")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "gradient_vanishing.png",
        dpi=300
    )
    plt.close()

    # Exploding gradient graph
    plt.figure(figsize=(9, 5))
    plt.plot(
        steps,
        exploding_gradients,
        marker="o",
        label="Weight = 1.5"
    )
    plt.xlabel("Number of Recurrent Steps")
    plt.ylabel("Gradient Magnitude")
    plt.title("Exploding Gradient Demonstration")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "gradient_exploding.png",
        dpi=300
    )
    plt.close()

    # Gradient clipping demonstration
    torch.manual_seed(SEED)

    model = nn.Linear(10, 1)
    inputs = torch.randn(32, 10)
    targets = torch.randn(32, 1)

    criterion = nn.MSELoss()
    predictions = model(inputs)

    # Large multiplier intentionally creates large gradients
    loss = criterion(predictions, targets) * 1000

    model.zero_grad()
    loss.backward()

    gradient_norm_before = torch.sqrt(
        sum(
            torch.sum(parameter.grad ** 2)
            for parameter in model.parameters()
            if parameter.grad is not None
        )
    ).item()

    # Clip gradients to a maximum norm of 1.0
    nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    gradient_norm_after = torch.sqrt(
        sum(
            torch.sum(parameter.grad ** 2)
            for parameter in model.parameters()
            if parameter.grad is not None
        )
    ).item()

    print("Gradient norm before clipping:", gradient_norm_before)
    print("Gradient norm after clipping:", gradient_norm_after)

    plt.figure(figsize=(7, 5))
    plt.bar(
        ["Before Clipping", "After Clipping"],
        [gradient_norm_before, gradient_norm_after]
    )
    plt.ylabel("Gradient Norm")
    plt.title("Effect of Gradient Clipping")
    plt.grid(axis="y")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "gradient_clipping.png",
        dpi=300
    )
    plt.close()

    print("Experiment 2 completed.")


# ============================================================
# EXPERIMENT 3: IMDb SENTIMENT DATASET
# ============================================================

def read_imdb_reviews(split):
    """
    Reads positive and negative IMDb reviews.

    Expected structure:
    data/aclImdb/train/pos
    data/aclImdb/train/neg
    data/aclImdb/test/pos
    data/aclImdb/test/neg
    """

    reviews = []
    labels = []

    for label_name, label_value in [("neg", 0), ("pos", 1)]:
        folder = DATA_DIR / split / label_name

        if not folder.exists():
            raise FileNotFoundError(
                f"Cannot find IMDb folder: {folder}"
            )

        files = sorted(folder.glob("*.txt"))

        for file_path in files:
            text = file_path.read_text(
                encoding="utf-8",
                errors="ignore"
            )
            reviews.append(text)
            labels.append(label_value)

    return reviews, labels


def tokenize(text):
    """Convert review text into lowercase word tokens."""
    return re.findall(r"[a-z]+", text.lower())


def build_vocabulary(texts):
    counter = Counter()

    for text in texts:
        counter.update(tokenize(text))

    # 0 = padding, 1 = unknown word
    vocabulary = {
        "<PAD>": 0,
        "<UNK>": 1
    }

    for word, _ in counter.most_common(
        MAX_VOCAB_SIZE - 2
    ):
        vocabulary[word] = len(vocabulary)

    return vocabulary


def encode_review(text, vocabulary):
    tokens = tokenize(text)

    ids = [
        vocabulary.get(word, 1)
        for word in tokens[:MAX_SEQUENCE_LENGTH]
    ]

    # Do not allow empty sequences
    if len(ids) == 0:
        ids = [1]

    return torch.tensor(ids, dtype=torch.long)


class IMDbDataset(Dataset):

    def __init__(self, texts, labels, vocabulary):
        self.sequences = [
            encode_review(text, vocabulary)
            for text in texts
        ]
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.sequences[index], self.labels[index]


def imdb_collate_fn(batch):
    """
    Pads reviews to the longest review in the batch.
    Returns original lengths for masking with packed sequences.
    """

    sequences, labels = zip(*batch)

    lengths = torch.tensor(
        [len(sequence) for sequence in sequences],
        dtype=torch.long
    )

    padded = pad_sequence(
        sequences,
        batch_first=True,
        padding_value=0
    )

    labels = torch.tensor(labels, dtype=torch.long)

    return padded, lengths, labels


# ============================================================
# 4. DEFINE SENTIMENT MODELS
# ============================================================

class SentimentModel(nn.Module):

    def __init__(
        self,
        model_type,
        vocab_size,
        embedding_dim=64,
        hidden_size=64
    ):
        super().__init__()

        self.model_type = model_type

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        if model_type == "SimpleRNN":
            self.rnn = nn.RNN(
                embedding_dim,
                hidden_size,
                batch_first=True
            )
            output_size = hidden_size

        elif model_type == "LSTM":
            self.rnn = nn.LSTM(
                embedding_dim,
                hidden_size,
                batch_first=True
            )
            output_size = hidden_size

        elif model_type == "GRU":
            self.rnn = nn.GRU(
                embedding_dim,
                hidden_size,
                batch_first=True
            )
            output_size = hidden_size

        elif model_type == "StackedLSTM":
            self.rnn = nn.LSTM(
                embedding_dim,
                hidden_size,
                num_layers=2,
                batch_first=True,
                dropout=0.2
            )
            output_size = hidden_size

        elif model_type == "BidirectionalLSTM":
            self.rnn = nn.LSTM(
                embedding_dim,
                hidden_size,
                batch_first=True,
                bidirectional=True
            )
            output_size = hidden_size * 2

        else:
            raise ValueError("Unknown model type")

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(output_size, 2)

    def forward(self, padded, lengths):

        embedded = self.embedding(padded)

        # PACKING MASKS PADDED TOKENS.
        # The recurrent network processes only valid sequence steps.
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        output, hidden = self.rnn(packed)

        if self.model_type in [
            "LSTM",
            "StackedLSTM",
            "BidirectionalLSTM"
        ]:
            hidden_state = hidden[0]
        else:
            hidden_state = hidden

        if self.model_type == "BidirectionalLSTM":
            # Last layer's forward and backward states
            final_hidden = torch.cat(
                [hidden_state[-2], hidden_state[-1]],
                dim=1
            )
        else:
            final_hidden = hidden_state[-1]

        final_hidden = self.dropout(final_hidden)

        return self.fc(final_hidden)


# ============================================================
# 5. SENTIMENT TRAINING AND EVALUATION
# ============================================================

def train_sentiment_model(model, loader):
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    training_losses = []
    validation_losses = []

    start = time.perf_counter()

    for epoch in range(SENTIMENT_EPOCHS):
        model.train()
        total_loss = 0

        for padded, lengths, labels in loader:
            optimizer.zero_grad()

            predictions = model(padded, lengths)
            loss = criterion(predictions, labels)

            loss.backward()

            # Prevent excessively large gradients during training
            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()
            total_loss += loss.item()

        average_loss = total_loss / len(loader)
        training_losses.append(average_loss)

        print(
            f"Epoch {epoch + 1}/{SENTIMENT_EPOCHS} "
            f"| Training Loss: {average_loss:.4f}"
        )

    training_time = time.perf_counter() - start

    return training_time, training_losses


def evaluate_sentiment_model(model, loader):
    model.eval()

    criterion = nn.CrossEntropyLoss()

    correct = 0
    total = 0
    total_loss = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for padded, lengths, labels in loader:
            predictions = model(padded, lengths)

            loss = criterion(predictions, labels)
            total_loss += loss.item()

            predicted_labels = predictions.argmax(dim=1)

            correct += (
                predicted_labels == labels
            ).sum().item()

            total += labels.size(0)

            all_predictions.extend(
                predicted_labels.cpu().numpy()
            )

            all_labels.extend(labels.cpu().numpy())

    accuracy = 100 * correct / total
    average_loss = total_loss / len(loader)

    return (
        accuracy,
        average_loss,
        all_predictions,
        all_labels
    )


# ============================================================
# 6. RUN IMDb SENTIMENT EXPERIMENT
# ============================================================

def run_sentiment_experiment():
    print("\n" + "=" * 65)
    print("EXPERIMENT 3: IMDb SENTIMENT CLASSIFICATION")
    print("=" * 65)

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            "IMDb dataset not found. Expected: " + str(DATA_DIR)
        )

    train_texts, train_labels = read_imdb_reviews("train")
    test_texts, test_labels = read_imdb_reviews("test")

    # Optional subset for CPU training
    if MAX_TRAIN_REVIEWS is not None:
        train_texts, _, train_labels, _ = train_test_split(
            train_texts,
            train_labels,
            train_size=MAX_TRAIN_REVIEWS,
            random_state=SEED,
            stratify=train_labels
        )

    if MAX_TEST_REVIEWS is not None:
        test_texts, _, test_labels, _ = train_test_split(
            test_texts,
            test_labels,
            train_size=MAX_TEST_REVIEWS,
            random_state=SEED,
            stratify=test_labels
        )

    # Split training data into training and validation sets
    (
        train_texts,
        validation_texts,
        train_labels,
        validation_labels
    ) = train_test_split(
        train_texts,
        train_labels,
        test_size=0.2,
        random_state=SEED,
        stratify=train_labels
    )

    # Build vocabulary using training text only
    vocabulary = build_vocabulary(train_texts)

    print("Vocabulary size:", len(vocabulary))
    print("Training reviews:", len(train_texts))
    print("Validation reviews:", len(validation_texts))
    print("Testing reviews:", len(test_texts))

    train_dataset = IMDbDataset(
        train_texts, train_labels, vocabulary
    )

    validation_dataset = IMDbDataset(
        validation_texts, validation_labels, vocabulary
    )

    test_dataset = IMDbDataset(
        test_texts, test_labels, vocabulary
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=SENTIMENT_BATCH_SIZE,
        shuffle=True,
        collate_fn=imdb_collate_fn
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=SENTIMENT_BATCH_SIZE,
        shuffle=False,
        collate_fn=imdb_collate_fn
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=SENTIMENT_BATCH_SIZE,
        shuffle=False,
        collate_fn=imdb_collate_fn
    )

    model_types = [
        "SimpleRNN",
        "LSTM",
        "GRU",
        "StackedLSTM",
        "BidirectionalLSTM"
    ]

    results = []
    loss_records = []
    final_predictions = None
    final_labels = None

    for model_type in model_types:
        print("\n" + "-" * 55)
        print("Training sentiment model:", model_type)

        torch.manual_seed(SEED)

        model = SentimentModel(
            model_type,
            vocab_size=len(vocabulary)
        )

        parameters = count_parameters(model)

        training_time, training_losses = train_sentiment_model(
            model, train_loader
        )

        validation_accuracy, validation_loss, _, _ = (
            evaluate_sentiment_model(
                model, validation_loader
            )
        )

        test_accuracy, test_loss, predictions, labels = (
            evaluate_sentiment_model(
                model, test_loader
            )
        )

        print("Validation accuracy:", round(validation_accuracy, 2), "%")
        print("Test accuracy:", round(test_accuracy, 2), "%")
        print("Test loss:", round(test_loss, 4))
        print("Training time:", round(training_time, 2), "seconds")
        print("Parameters:", parameters)

        results.append({
            "Experiment": "IMDb Sentiment",
            "Sequence_Length": MAX_SEQUENCE_LENGTH,
            "Model": model_type,
            "Accuracy": test_accuracy,
            "Validation_Accuracy": validation_accuracy,
            "Loss": test_loss,
            "Training_Time": training_time,
            "Parameters": parameters
        })

        for epoch_number, loss_value in enumerate(
            training_losses, start=1
        ):
            loss_records.append({
                "Model": model_type,
                "Epoch": epoch_number,
                "Training_Loss": loss_value
            })

        # Use the bidirectional model for the confusion matrix
        if model_type == "BidirectionalLSTM":
            final_predictions = predictions
            final_labels = labels

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        OUTPUT_DIR / "sentiment_results.csv",
        index=False
    )

    # Accuracy graph
    plt.figure(figsize=(10, 5))
    plt.bar(
        results_df["Model"],
        results_df["Accuracy"]
    )
    plt.ylabel("Test Accuracy (%)")
    plt.xlabel("Model")
    plt.title("IMDb Sentiment - Model Accuracy")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "sentiment_accuracy.png",
        dpi=300
    )
    plt.close()

    # Training loss graph
    loss_df = pd.DataFrame(loss_records)

    plt.figure(figsize=(9, 5))
    for model_type in model_types:
        part = loss_df[loss_df["Model"] == model_type]
        plt.plot(
            part["Epoch"],
            part["Training_Loss"],
            marker="o",
            label=model_type
        )

    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title("IMDb Sentiment - Training Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "sentiment_loss.png",
        dpi=300
    )
    plt.close()

    # Model comparison graph
    plt.figure(figsize=(10, 5))
    plt.bar(
        results_df["Model"],
        results_df["Accuracy"]
    )
    plt.ylabel("Accuracy (%)")
    plt.title("Sentiment Model Comparison")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "model_comparison.png",
        dpi=300
    )
    plt.close()

    # Parameter comparison graph
    plt.figure(figsize=(10, 5))
    plt.bar(
        results_df["Model"],
        results_df["Parameters"]
    )
    plt.ylabel("Trainable Parameters")
    plt.title("Model Parameter Comparison")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "parameter_comparison.png",
        dpi=300
    )
    plt.close()

    # Training time comparison graph
    plt.figure(figsize=(10, 5))
    plt.bar(
        results_df["Model"],
        results_df["Training_Time"]
    )
    plt.ylabel("Training Time (seconds)")
    plt.title("Model Training Time Comparison")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "training_time_comparison.png",
        dpi=300
    )
    plt.close()

    # Confusion matrix for Bidirectional LSTM
    cm = confusion_matrix(
        final_labels,
        final_predictions
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Negative", "Positive"]
    )

    display.plot()
    plt.title("IMDb Sentiment - Bidirectional LSTM")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=300
    )
    plt.close()

    print("\nExperiment 3 completed.")
    return results


# ============================================================
# 7. MAIN PROGRAM
# ============================================================

def main():

    all_results = []

    # Experiment 1
    memory_results = run_memory_experiment()
    all_results.extend(memory_results)

    # Experiment 2
    run_gradient_experiment()

    # Experiment 3
    sentiment_results = run_sentiment_experiment()
    all_results.extend(sentiment_results)

    # Save combined results
    combined_df = pd.DataFrame(all_results)

    combined_df.to_csv(
        OUTPUT_DIR / "results.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("PROGRAM 6 COMPLETED")
    print("=" * 65)

    print("\nCombined results:")
    print(combined_df.to_string(index=False))

    print("\nAll output files saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
